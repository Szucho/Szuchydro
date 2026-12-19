#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <Kokkos_Core.hpp>

#include "core/hydro_config.hpp"
#include "mesh/mesh.hpp"
#include "io/hydro_io.hpp"
#include "solver/potential.hpp"


/*
 Lagrangian particle with two-way drag, ported from github.com/Szucho/Sedimentation (particle.hpp/.cpp).
 cgs units (k_B, m_p, sigma_SB): the gas temperature is T = mu m_p p/(rho k_B).

 Coupling (CIC across refinement levels, exact adjoints, no ghost cells):
   the gas state at the particle is the CIC average of its leaf cells (mass-weighted velocity, pressure as
   the hydro uses it, dual energy included), the back-reaction goes through the same stencil.
 Time stepping, split once per step around everything else:
   half kick (gas at t_n) + deposit, drift, [cooling, RKL2, hydro, sources], half kick (gas at t_n+1) + deposit.
 Implicit two-way kick (backward Euler for the particle and the gas the stencil reaches, M_eff):
   w' = (v - u + g h)/(1 + h beta K(|w'|)), beta = 1/m + 1/M_eff; |w'| from a monotone root solve.
 Drag law (particle_drag auto):
   a < 9 lambda/4: Epstein with the subsonic/supersonic interpolation of Kwok (1975),
   else the continuum C_D(Re) of Weidenschilling (1977, MNRAS 180, 57): 24/Re, 24 Re^-0.6, 0.44;
   lambda = 1/(sqrt(2) n pi d^2), mu_visc = rho v_th lambda/2 (continuous at the switch in the linear limit).
 Energy (conserved apart from radiation):
   the particle gets particle_heat_fraction of the drag work h K |w'|^2 of a kick, the gas thermal energy the
   rest of the kinetic energy the kick removed, D = -(dKE_particle + dKE_gas) (D also holds the kick's numerical
   damping and the redistribution of momentum among stencil cells moving at different speeds)
   heat exchange h_ex A (T_gas - T_p) with the free-molecular coefficient (Kennard) and
   the continuum Nusselt number (Ranz & Marshall 1952) joined by Sherman's (1963) interpolation,
   implicit on both sides (the stencil's gas has the heat capacity C = M_eff c_v, as for the momentum)
   and deposited through the stencil; radiation eps sigma A (T_p^4 - T_gas^4) leaves.
   The literature I used for chondrule heating in shocks: Hood & Horanyi (1991), Desch & Connolly (2002).

 TODO: REVISIT DRAG LAW
       ID SOLUTION BETTER ALTERNATIVE??

 An issue I found in the earlier versions was that if 2 particles were in the same cells the energy showed unnatural behaviour
 Hence the drag work addition
*/


namespace particle_const {
  inline constexpr Real PI = 3.141592653589793;
  inline constexpr Real k_B = 1.380649e-16;     //Boltzmann constant
  inline constexpr Real m_p = 1.672622e-24;     //proton mass
  inline constexpr Real sigma_SB = 5.670374e-5; //Stefan-Boltzmann
}

struct Particle { //id, positions, velocities, mass, radus, temperature, active (means particle exists) and max temperature
  int id = 0; //every particle has an id so they can be followed in postprocessing
  Real x = 0.0, y = 0.0, vx = 0.0, vy = 0.0;
  Real mass = 0.0, radius = 0.0, T = 0.0;
  bool active = true;
  Real T_max = 0.0;
};

//cumulative energy flows, for the budget (erg)
struct ParticleLedger {
  double dissipated = 0.0; //kinetic energy the kicks removed (drag work + kick damping + stencil redistribution)
  double drag_work = 0.0;  //h K |w'|^2 of the kicks, the physical drag power: the particle's heat is f of it
  double heat_to_gas = 0.0;
  double radiated = 0.0;
};

struct ParticleParams {
  bool on = false;
  std::vector<Particle> init; //sorted by id: the kick order
  std::vector<int> hst_ids;   //particle.hst lines for these ids (empty: all) TODO: REVISIT write-out for better alternative?
  Real mu = 2.3;
  Real diameter = 2.89e-8;
  int drag = 0; //0 auto, 1 epstein, 2 none
  Real c_heat = 8e6;
  Real eps_rad = 0.8;
  Real T_melt = 1800.0;
  Real accommodation = 1.0;
  Real heat_fraction = 0.5;
  Real depth = 0.0; //<= 0: depth of each cell = its dx2
  Real cfl = 0.5;
  bool refine = true;
  int hst_interval = 1;
};

//reads the particle* keys (only with "particles 1")
//one particle from particle_x ... (id 0), or particle_file with one particle per line: id x y vx vy mass radius T (# comments)
ParticleParams ReadParticleParams(const SimParams& par);

struct GasAtParticle {
  Real rho = 0.0, u = 0.0, v = 0.0, p = 0.0;
};

inline constexpr int CIC_MAX_CELLS = 64;
struct CICStencil {
  int n = 0;
  int b[CIC_MAX_CELLS], i[CIC_MAX_CELLS], j[CIC_MAX_CELLS];
  Real w[CIC_MAX_CELLS];
  Real vol[CIC_MAX_CELLS];
};

//gas properties the drag and the heat exchange need
struct GasKinetics {
  Real rho, p, T, vth, lambda, mu_visc, R; //R = k_B/(mu m_p)
};

KOKKOS_INLINE_FUNCTION
GasKinetics gas_kinetics(const GasAtParticle& g, Real mu, Real diameter){
  using namespace particle_const;
  GasKinetics k;
  k.rho = g.rho;
  k.p = g.p;
  k.T = mu*m_p*g.p/(g.rho*k_B);
  k.vth = Kokkos::sqrt(8.0*g.p/(PI*g.rho));
  const Real n = g.rho/(mu*m_p);
  k.lambda = 1.0/(Kokkos::sqrt(2.0)*n*PI*diameter*diameter);
  k.mu_visc = 0.5*g.rho*k.vth*k.lambda;
  k.R = k_B/(mu*m_p);
  return k;
}

//drag force magnitude F(s) at relative speed s, and dF/ds; F = K(s) s
struct DragLaw {
  int mode; //0 Epstein-Kwok, 1 continuum C_D(Re), 2 none
  Real a, rho, p, mu_visc;

  KOKKOS_INLINE_FUNCTION
  void eval(Real s, Real& F, Real& dF) const {
    using particle_const::PI;
    if(mode == 2){ F = 0.0; dF = 0.0; return; }
    if(mode == 0){
      const Real c2 = 128.0/(9.0*PI)*rho*p;
      const Real q = Kokkos::sqrt(rho*rho*s*s + c2);
      F = PI*a*a*s*q;
      dF = PI*a*a*(q + (q > 0.0 ? rho*rho*s*s/q : 0.0));
      return;
    }
    const Real Re = 2.0*a*rho*s/mu_visc;
    if(Re <= 1.0){
      F = 6.0*PI*mu_visc*a*s;
      dF = 6.0*PI*mu_visc*a;
    }else if(Re <= 800.0){
      F = 12.0*Kokkos::pow(Re, -0.6)*PI*a*a*rho*s*s;
      dF = 1.4*F/s;
    }else{
      F = 0.22*PI*a*a*rho*s*s;
      dF = 2.0*F/s;
    }
  }
};

KOKKOS_INLINE_FUNCTION
DragLaw drag_law(int drag_param, Real radius, const GasKinetics& k){
  int mode = 2;
  if(drag_param == 1) mode = 0;
  else if(drag_param == 0) mode = (radius < 2.25*k.lambda) ? 0 : 1;
  return DragLaw{mode, radius, k.rho, k.p, k.mu_visc};
}

//relative speed s after the implicit kick: s + h beta F(s) = W, increasing in s, root in [0, W];
//Newton kept inside a shrinking bracket (bisection when a step leaves it)
KOKKOS_INLINE_FUNCTION
Real implicit_drag_speed(const DragLaw& law, Real W, Real hbeta){
  if(!(W > 0.0)) return 0.0;
  Real lo = 0.0, hi = W, s = W;
  for(int it = 0; it < 200; ++it){
    Real F, dF;
    law.eval(s, F, dF);
    const Real g = s + hbeta*F - W;
    if(g > 0.0) hi = s; else lo = s;
    if(g == 0.0) return s;
    Real s_new = s - g/(1.0 + hbeta*dF);
    if(!(s_new > lo && s_new < hi)) s_new = 0.5*(lo + hi);
    if(Kokkos::fabs(s_new - s) <= 1e-15*s_new || hi - lo <= 1e-15*hi){ s = s_new; break; }
    s = s_new;
  }
  return s;
}

//heat exchange coefficient (erg/s/cm^2/K) at relative speed s
KOKKOS_INLINE_FUNCTION
Real heat_exchange_coeff(const GasKinetics& k, Real radius, Real s, Real gamma, Real accommodation){
  const Real cv = k.R/(gamma - 1.0);
  const Real h_fm = accommodation*k.rho*k.vth*(gamma + 1.0)*cv/8.0;
  const Real cond = 0.25*(9.0*gamma - 5.0)*k.mu_visc*cv;
  const Real Pr = 4.0*gamma/(9.0*gamma - 5.0);
  const Real Re = 2.0*radius*k.rho*s/k.mu_visc;
  const Real Nu = 2.0 + 0.6*Kokkos::sqrt(Re)*Kokkos::cbrt(Pr);
  const Real h_c = Nu*cond/(2.0*radius);
  return (h_fm > 0.0 && h_c > 0.0) ? h_fm*h_c/(h_fm + h_c) : 0.0;
}

//backward-Euler temperature over h: T' - T = dT_heat + h a_c (T_ex - T') - h a_r (T'^4 - T_rad^4);
//increasing and convex for T' > 0, Newton from above converges monotonically
KOKKOS_INLINE_FUNCTION
Real implicit_temperature(Real T, Real T_ex, Real T_rad, Real dT_heat, Real a_c, Real a_r, Real h){
  const Real Tg4 = T_rad*T_rad*T_rad*T_rad;
  Real Tn = T + dT_heat + h*(a_c*T_ex + a_r*Tg4);
  for(int it = 0; it < 200; ++it){
    const Real Tn4 = Tn*Tn*Tn*Tn;
    const Real f = Tn - T - dT_heat + h*a_c*(Tn - T_ex) + h*a_r*(Tn4 - Tg4);
    const Real df = 1.0 + h*a_c + 4.0*h*a_r*Tn*Tn*Tn;
    const Real d = f/df;
    Tn -= d;
    if(d <= 1e-15*Tn) break;
  }
  return Tn;
}


/*
 Particles on the host
 the gas is read and written through 1-thread device kernels.
 Several particles kick one after another in ascending id: each sees the gas the ones before it pushed,
 so every implicit kick stays exact and stable however many share cells (deterministic, also on the GPU).
 The loop over particles is the place for a simultaneous variant 
 (all kicks against one gas state, deposits summed with atomics) if populations ever need it.
*/
class ParticleSystem{
public:
  ParticleSystem(const ParticleParams& pp, Real gamma, bool dual, Real dual_eta1, bool dual_select_energy);

  bool on() const { return pp_.on; }
  bool active() const;
  const std::vector<Particle>& particles() const { return p_; }
  const std::vector<ParticleLedger>& ledgers() const { return led_; }

  //half kicks with the gas now, deposits, in id order; the first one also drifts the particles over dt
  void first_half(Mesh& mesh, Real dt, const PotentialFn& phi);
  void second_half(Mesh& mesh, Real dt, const PotentialFn& phi);

  //largest dt with |v| dt <= cfl dx in every particle's block (inf if none is active)
  Real time_step(const Mesh& mesh) const;

  //refinement override: the block holds a particle (margin 2 cells + travel until the next regrid)
  bool in_block(const MeshBlock& block, Real dt, int amr_interval) const;

  //particles.bin (all particles per snapshot), particle.hst (the particle_hst_ids, every
  //particle_hst_interval steps) and particles_budget.hst (gas totals and summed particle energies)
  void open_output(const std::string& outdir);
  void write_frame(Real t);
  void record(Mesh& mesh, Real t, int step, bool force = false);
  void report(std::ostream& os) const;

  //one implicit half kick of particle k, length dt/2, with its deposit and the temperature step
  //(public: nvcc does not allow device lambdas in private member functions)
  void half_kick(Mesh& mesh, Real dt, const PotentialFn& phi, int k);

  //gas at (x, y) through the CIC stencil (mass, mass-weighted velocity, pressure as the hydro uses it),
  //1/M_eff of the stencil's gas and the stencil with its deposit volumes; false outside the mesh
  bool gas_at(Mesh& mesh, Real x, Real y, GasAtParticle& gas, Real& inv_gas_mass, CICStencil& S);

private:
  ParticleParams pp_;
  Real gamma_;
  bool dual_;
  Real eta1_;
  bool sel_e_;
  std::vector<Particle> p_;
  std::vector<ParticleLedger> led_;
  std::vector<bool> hst_on_;
  std::ofstream bin_, hst_, bud_;
  Kokkos::View<Real[8], MemorySpace> scratch_{"particle_scratch"};
  Kokkos::View<Real[8], MemorySpace>::host_mirror_type scratch_h_ = Kokkos::create_mirror_view(scratch_);

  bool stencil(const Mesh& mesh, Real x, Real y, CICStencil& S) const;
  void gravity(const Mesh& mesh, const PotentialFn& phi, const Particle& p, Real& gx, Real& gy) const;
};

//the leaf block containing (x, y), -1 if none
int find_particle_block(const Mesh& mesh, Real x, Real y);
//CIC stencil spread over the leaf cells covering it (any level); false if no block contains (x, y)
bool build_cic_stencil(const Mesh& mesh, Real x, Real y, CICStencil& S);
