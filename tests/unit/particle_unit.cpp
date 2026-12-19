#include <cmath>
#include <cstdio>
#include <string>
#include <Kokkos_Core.hpp>
#include "particles/particles.hpp"


/*
 Unit checks of the particle module (run by tests/run_tests.py as "particle_unit"):
 drag-law limits and continuity, the implicit root solve, the heat-exchange limits, the implicit temperature,
 and the CIC stencil across refinement levels. One line per check: CHECK <name> <value> <limit> <PASS|FAIL>.
*/


static int n_fail = 0;

static void check(const std::string& name, double value, double limit, bool less = true){
  const bool ok = less ? (std::fabs(value) < limit) : (value > limit);
  if(!ok) ++n_fail;
  std::printf("CHECK %s %.6e %s%.3e %s\n", name.c_str(), value, less ? "<" : ">", limit, ok ? "PASS" : "FAIL");
}

static double rel(double a, double b){ return std::fabs(a/b - 1.0); }

//cgs gas: T = 150 K, mu = 2.3
static GasAtParticle gas_cgs(double rho){
  const double cs2 = particle_const::k_B*150.0/(2.3*particle_const::m_p);
  return GasAtParticle{rho, 0.0, 0.0, rho*cs2};
}

static void drag_checks(){
  using particle_const::PI;
  const double d = 2.89e-8;
  {
    const GasKinetics k = gas_kinetics(gas_cgs(1e-9), 2.3, d);
    check("gas_temperature_150K", rel(k.T, 150.0), 1e-12);
    const double a = 0.01;
    const DragLaw law = drag_law(0, a, k);
    check("auto_picks_epstein", law.mode, 0.5);
    double F, dF;
    law.eval(1e-3, F, dF);
    check("epstein_linear_limit", rel(F/1e-3, 4.0*PI/3.0*k.rho*a*a*k.vth), 1e-9);
    const double c = std::sqrt(k.p/k.rho), s = 1e3*c;
    law.eval(s, F, dF);
    check("epstein_supersonic_limit", rel(F, PI*a*a*k.rho*s*s), 1e-5);
    law.eval(c, F, dF);
    check("kwok_interpolation", rel(F/c, 4.0*PI/3.0*k.rho*a*a*k.vth*std::sqrt(1.0 + 9.0*PI/128.0)), 1e-12);
    double F2, dF2;
    law.eval(c*(1.0 + 1e-6), F2, dF2);
    check("epstein_derivative", rel((F2 - F)/(1e-6*c), dF), 1e-5);
    const DragLaw none = drag_law(2, a, k);
    none.eval(c, F, dF);
    check("drag_none_zero", F, 1e-300);
  }
  {
    //rho = 1e-6: lambda ~ 1e-3 cm, a = 0.01 cm is continuum
    const GasKinetics k = gas_kinetics(gas_cgs(1e-6), 2.3, d);
    const double a = 0.01;
    const DragLaw law = drag_law(0, a, k);
    check("auto_picks_continuum", 1 - law.mode, 0.5);
    const DragLaw ep = drag_law(1, a, k);
    check("epstein_forced", ep.mode, 0.5);
    double F, dF;
    const double s1 = 0.5*k.mu_visc/(2.0*a*k.rho); //Re = 0.5
    law.eval(s1, F, dF);
    check("stokes_6_pi_mu_a", rel(F, 6.0*PI*k.mu_visc*a*s1), 1e-13);
    const double s100 = 100.0*k.mu_visc/(2.0*a*k.rho);
    law.eval(s100, F, dF);
    check("intermediate_cd", rel(F, 0.5*24.0*std::pow(100.0, -0.6)*PI*a*a*k.rho*s100*s100), 1e-13);
    const double s1e4 = 1e4*k.mu_visc/(2.0*a*k.rho);
    law.eval(s1e4, F, dF);
    check("newton_cd_0.44", rel(F, 0.5*0.44*PI*a*a*k.rho*s1e4*s1e4), 1e-13);
    double Fl, Fr, dd;
    const double sR1 = k.mu_visc/(2.0*a*k.rho);
    law.eval(sR1*(1.0 - 1e-12), Fl, dd);
    law.eval(sR1*(1.0 + 1e-12), Fr, dd);
    check("continuous_at_Re_1", rel(Fl, Fr), 1e-10);
    const double sR800 = 800.0*k.mu_visc/(2.0*a*k.rho);
    law.eval(sR800*(1.0 - 1e-12), Fl, dd);
    law.eval(sR800*(1.0 + 1e-12), Fr, dd);
    check("jump_at_Re_800_upward_below_2pct", rel(Fr, Fl), 2e-2);
    check("jump_at_Re_800_is_upward", Fr - Fl, 0.0, false);
  }
  {
    //Epstein (linear) and Stokes agree at a = 9 lambda/4
    const GasKinetics k = gas_kinetics(gas_cgs(1e-9), 2.3, d);
    const double a = 2.25*k.lambda;
    const DragLaw lo = drag_law(0, a*(1.0 - 1e-12), k), hi = drag_law(0, a*(1.0 + 1e-12), k);
    check("switch_sides", lo.mode*10 + hi.mode - 1, 0.5);
    double Fl, Fh, dd;
    lo.eval(1e-6, Fl, dd);
    hi.eval(1e-6, Fh, dd);
    check("continuous_at_9_lambda_over_4", rel(Fl, Fh), 1e-9);
  }
}

static void root_checks(){
  const double d = 2.89e-8;
  const double rhos[3] = {1e-9, 1e-6, 1e-3};
  const double hbetas[4] = {1e-10, 1e-3, 1.0, 1e10};
  double worst = 0.0, outside = 0.0;
  for(double rho : rhos){
    const GasKinetics k = gas_kinetics(gas_cgs(rho), 2.3, d);
    for(int mode = 0; mode < 2; ++mode){
      for(double hb : hbetas){
        for(double W : {1e-3, 1.0, 1e3, 1e5, 1e7}){
          const DragLaw law = drag_law(mode == 0 ? 1 : 0, 0.05, k);
          const double s = implicit_drag_speed(law, W, hb);
          double F, dF;
          law.eval(s, F, dF);
          const double r = std::fabs(s + hb*F - W)/W;
          //a root on the upward jump at Re = 800 leaves a residual of at most the jump
          const double Re = 2.0*0.05*rho*s/k.mu_visc;
          if(!(law.mode == 1 && std::fabs(Re/800.0 - 1.0) < 1e-9)) worst = std::fmax(worst, r);
          if(s < 0.0 || s > W) outside += 1.0;
        }
      }
    }
  }
  check("root_residual_relative", worst, 1e-12);
  check("root_inside_0_W", outside, 0.5);
}

static void heat_checks(){
  const double d = 2.89e-8, gamma = 1.4;
  {
    //rarefied: free-molecular limit (Kennard)
    const GasKinetics k = gas_kinetics(gas_cgs(1e-15), 2.3, d);
    const double h = heat_exchange_coeff(k, 0.01, 0.0, gamma, 1.0);
    const double R = particle_const::k_B/(2.3*particle_const::m_p);
    const double h_fm = k.rho*k.vth/4.0*(gamma + 1.0)/(2.0*(gamma - 1.0))*R;
    check("heat_free_molecular_limit", rel(h, h_fm), 1e-6);
    check("heat_accommodation_scales", rel(heat_exchange_coeff(k, 0.01, 0.0, gamma, 0.5), 0.5*h), 1e-6);
  }
  {
    //dense: continuum, Nu = 2 at rest: h = k_gas/a (Eucken conductivity)
    const GasKinetics k = gas_kinetics(gas_cgs(1e-1), 2.3, d);
    const double a = 1.0;
    const double cond = 0.25*(9.0*gamma - 5.0)*k.mu_visc*k.R/(gamma - 1.0);
    check("heat_continuum_limit_Nu2", rel(heat_exchange_coeff(k, a, 0.0, gamma, 1.0), cond/a), 1e-6);
    const double s = 100.0*k.mu_visc/(2.0*a*k.rho);
    const double Nu = 2.0 + 0.6*10.0*std::cbrt(4.0*gamma/(9.0*gamma - 5.0));
    check("heat_ranz_marshall_Re100", rel(heat_exchange_coeff(k, a, s, gamma, 1.0), Nu*cond/(2.0*a)), 1e-6);
  }
  {
    const double T = 300.0, Tg = 150.0, Q = 2.0, a_c = 0.3, a_r = 1e-9, h = 0.7;
    const double Tn = implicit_temperature(T, Tg, Tg, Q, a_c, a_r, h);
    const double f = Tn - T - Q + h*a_c*(Tn - Tg) + h*a_r*(std::pow(Tn, 4) - std::pow(Tg, 4));
    check("implicit_temperature_residual", f/T, 1e-13);
    const double Ts = implicit_temperature(Tg, Tg, Tg, 0.0, a_c, a_r, 1e6);
    const double Tx = implicit_temperature(T, 200.0, Tg, Q, a_c, a_r, h);
    const double fx = Tx - T - Q + h*a_c*(Tx - 200.0) + h*a_r*(std::pow(Tx, 4) - std::pow(Tg, 4));
    check("implicit_temperature_split_residual", fx/T, 1e-13);
    check("temperature_equilibrium_fixed_point", rel(Ts, Tg), 1e-14);
  }
}

//mesh 64 x 64 cells of 16 x 16 blocks on [0,1]^2, x-periodic, refined (level 1) in [0.5, 1] x [0, 0.5]
static void cic_checks(){
  MeshInputs in;
  in.domain = RegionSize{0.0, 1.0, 0.0, 1.0, 64, 64};
  in.nx1_block = 16;
  in.nx2_block = 16;
  in.nghost = 2;
  in.max_blocks = 64;
  in.periodic_x1 = true;
  in.refine_regions.push_back(RefinementRegion{0.5, 1.0, 0.0, 0.5, 1});
  Mesh mesh(in);
  mesh.BuildTree();
  mesh.CreateMeshBlocks();
  mesh.SetupNeighbors();

  //rho linear in y (periodic in x), p linear in x and y, gas at rest
  const double gamma = 1.4;
  auto rho_f = [](double x, double y){ (void)x; return 1.0 + 0.5*y; };
  auto p_f = [](double x, double y){ return 1.0 + 0.3*x + 0.2*y; };
  View4D data = mesh.get_data_view();
  auto h = Kokkos::create_mirror_view(data);
  for(const auto& b : mesh.blocks()){
    for(int i = b->is; i <= b->ie; ++i){
      for(int j = b->js; j <= b->je; ++j){
        const double x = b->block_size.x1min + (i - b->is + 0.5)*b->dx1();
        const double y = b->block_size.x2min + (j - b->js + 0.5)*b->dx2();
        h(b->slot_id, i, j, IDN) = rho_f(x, y);
        h(b->slot_id, i, j, IM1) = 0.0;
        h(b->slot_id, i, j, IM2) = 0.0;
        h(b->slot_id, i, j, IEN) = p_f(x, y)/(gamma - 1.0);
      }
    }
  }
  Kokkos::deep_copy(data, h);

  ParticleParams pp;
  pp.on = true;
  pp.depth = 1.0;
  ParticleSystem ps(pp, gamma, false, 0.0, false);
  const double dxc = 1.0/64.0;
  struct Pt { const char* name; double x, y; bool exact; };
  const Pt pts[] = {
    {"cic_same_level", 0.21, 0.73, true},
    {"cic_coarse_next_to_finer", 0.5 - 0.3*dxc, 0.27, true},
    {"cic_fine_next_to_coarser", 0.5 + 0.1*dxc, 0.31, false},
    {"cic_fine_below_coarser", 0.77, 0.5 - 0.1*dxc, false},
    {"cic_periodic_wrap", 0.2*dxc, 0.83, true},
  };
  for(const Pt& q : pts){
    GasAtParticle g;
    double inv_m;
    CICStencil S;
    if(!ps.gas_at(mesh, q.x, q.y, g, inv_m, S)){ check(std::string(q.name) + "_found", 1.0, 0.5); continue; }
    double wsum = 0.0, ghost = 0.0;
    for(int k = 0; k < S.n; ++k){
      wsum += S.w[k];
      for(const auto& b : mesh.blocks()){
        if(b->slot_id != S.b[k]) continue;
        if(S.i[k] < b->is || S.i[k] > b->ie || S.j[k] < b->js || S.j[k] > b->je) ghost += 1.0;
      }
    }
    check(std::string(q.name) + "_weights_sum_1", wsum - 1.0, 1e-14);
    check(std::string(q.name) + "_no_ghost_cells", ghost, 0.5);
    const double er = rel(g.rho, rho_f(q.x, q.y));
    //x-periodic wrap: p is linear in x across the seam only inside the box, so check rho there
    const double ep = q.x < dxc ? 0.0 : rel(g.p, p_f(q.x, q.y));
    if(q.exact){
      check(std::string(q.name) + "_rho_exact", er, 1e-13);
      check(std::string(q.name) + "_p_exact", ep, 1e-13);
    }else{
      //a fine stencil cell inside a coarser leaf takes that leaf's value: error at most |grad| dx_coarse/2
      check(std::string(q.name) + "_rho_first_order", er, 0.5*0.5*dxc);
      check(std::string(q.name) + "_p_first_order", ep, 0.5*0.5*dxc);
    }
  }
}

int main(int argc, char* argv[]){
  Kokkos::initialize(argc, argv);
  {
    drag_checks();
    root_checks();
    heat_checks();
    cic_checks();
  }
  Kokkos::finalize();
  std::printf("%s: %d failed\n", n_fail ? "FAILED" : "OK", n_fail);
  return n_fail ? 1 : 0;
}
