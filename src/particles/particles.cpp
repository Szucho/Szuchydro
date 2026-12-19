#include "particles/particles.hpp"
#include "solver/dual_energy.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>


ParticleParams ReadParticleParams(const SimParams& par){
  const ParamStore& s = par.store;
  ParticleParams pp;
  pp.on = s.get_int("particles", 0) == 1;
  if(!pp.on) return pp;
  auto need = [&](const std::string& key){
    if(!s.has(key)) throw std::runtime_error("Parameter error: particles 1 needs '" + key + "'");
    return s.get_real(key);
  };
  pp.init.x = need("particle_x");
  pp.init.y = need("particle_y");
  pp.init.vx = s.get_real("particle_vx", 0.0);
  pp.init.vy = s.get_real("particle_vy", 0.0);
  pp.init.mass = need("particle_mass");
  pp.init.radius = need("particle_radius");
  pp.init.T = need("particle_T");
  pp.init.T_max = pp.init.T;
  pp.mu = s.get_real("particle_mu", 2.3);
  pp.diameter = s.get_real("particle_gas_diameter", 2.89e-8);
  const std::string drag = s.get("particle_drag", "auto");
  if(drag == "auto") pp.drag = 0;
  else if(drag == "epstein") pp.drag = 1;
  else if(drag == "none") pp.drag = 2;
  else throw std::runtime_error("Parameter error: particle_drag must be auto, epstein or none");
  pp.c_heat = s.get_real("particle_c_heat", 8e6);
  pp.eps_rad = s.get_real("particle_eps_rad", 0.8);
  pp.T_melt = s.get_real("particle_T_melt", 1800.0);
  pp.accommodation = s.get_real("particle_accommodation", 1.0);
  pp.heat_fraction = s.get_real("particle_heat_fraction", 0.5);
  const std::string depth = s.get("particle_depth", "cell");
  if(depth != "cell"){
    std::size_t pos = 0;
    try{ pp.depth = std::stod(depth, &pos); }catch(const std::exception&){ pos = 0; }
    if(pos != depth.size() || !(pp.depth > 0.0))
      throw std::runtime_error("Parameter error: particle_depth must be cell or a positive length");
  }
  pp.cfl = s.get_real("particle_cfl", 0.5);
  pp.refine = s.get_int("particle_refine", 1) == 1;
  pp.hst_interval = s.get_int("particle_hst_interval", 1);

  const bool inside = pp.init.x >= par.xmin && pp.init.x <= par.xmax &&
                      pp.init.y >= par.ymin && pp.init.y <= par.ymax;
  if(!inside) throw std::runtime_error("Parameter error: the particle starts outside the domain");
  if(!(pp.init.mass > 0.0) || !(pp.init.radius > 0.0) || !(pp.init.T > 0.0))
    throw std::runtime_error("Parameter error: particle_mass, particle_radius and particle_T must be > 0");
  if(!(pp.mu > 0.0) || !(pp.diameter > 0.0) || !(pp.c_heat > 0.0))
    throw std::runtime_error("Parameter error: particle_mu, particle_gas_diameter, particle_c_heat must be > 0");
  if(pp.eps_rad < 0.0 || pp.eps_rad > 1.0 || pp.accommodation < 0.0 || pp.accommodation > 1.0 ||
     pp.heat_fraction < 0.0 || pp.heat_fraction > 1.0)
    throw std::runtime_error("Parameter error: particle_eps_rad, particle_accommodation and "
                             "particle_heat_fraction must be in [0, 1]");
  if(!(pp.cfl > 0.0) || pp.cfl > 1.0) throw std::runtime_error("Parameter error: particle_cfl must be in (0, 1]");
  if(pp.hst_interval < 1) throw std::runtime_error("Parameter error: particle_hst_interval must be >= 1");
  return pp;
}


//leaf blocks don't overlap: half-open intervals, the domain's upper edge included
int find_particle_block(const Mesh& mesh, Real x, Real y){
  const RegionSize& dom = mesh.inputs().domain;
  for(const auto& bptr : mesh.blocks()){
    const RegionSize& s = bptr->block_size;
    const bool in_x = x >= s.x1min && (x < s.x1max || (x == s.x1max && s.x1max == dom.x1max));
    const bool in_y = y >= s.x2min && (y < s.x2max || (y == s.x2max && s.x2max == dom.x2max));
    if(in_x && in_y) return bptr->slot_id;
  }
  return -1;
}

static void add_stencil_cell(CICStencil& S, int b, int i, int j, Real w){
  for(int k = 0; k < S.n; ++k){
    if(S.b[k] == b && S.i[k] == i && S.j[k] == j){ S.w[k] += w; return; }
  }
  if(S.n == CIC_MAX_CELLS) throw std::runtime_error("build_cic_stencil: more than CIC_MAX_CELLS cells");
  S.b[S.n] = b; S.i[S.n] = i; S.j[S.n] = j; S.w[S.n] = w; S.vol[S.n] = 0.0;
  ++S.n;
}

//1D overlap of cell I of a level-Lh grid with the cells of a block axis
//(first global cell B, n cells, level Lb),
//in exact integer global indices, calls f(local cell, covered fraction of cell I)
template<typename F>
static void overlap_1d(std::int64_t I, int Lh, std::int64_t B, int n, int Lb, F&& f){
  const int M = std::max(Lh, Lb);
  const int sh = M - Lh, sb = M - Lb;
  const std::int64_t lo = I << sh, hi = (I + 1) << sh;
  const std::int64_t c0 = std::max<std::int64_t>(B, lo >> sb);
  const std::int64_t c1 = std::min<std::int64_t>(B + n - 1, (hi - 1) >> sb);
  for(std::int64_t c = c0; c <= c1; ++c){
    const std::int64_t ov = std::min(hi, (c + 1) << sb) - std::max(lo, c << sb);
    if(ov > 0) f((int)(c - B), (Real)ov/(Real)(std::int64_t(1) << sh));
  }
}

bool build_cic_stencil(const Mesh& mesh, Real x, Real y, CICStencil& S){
  S.n = 0;
  const int home = find_particle_block(mesh, x, y);
  if(home < 0) return false;
  const MeshInputs& in = mesh.inputs();
  const MeshBlock* hb = nullptr;
  for(const auto& bptr : mesh.blocks()) if(bptr->slot_id == home) hb = bptr.get();
  const int nx1 = in.nx1_block, nx2 = in.nx2_block;
  const int Lh = hb->loc.level;

  const Real x_g = (x - hb->block_size.x1min)/hb->dx1() - 0.5;
  const Real y_g = (y - hb->block_size.x2min)/hb->dx2() - 0.5;
  const int i0 = (int)std::floor(x_g);
  const int j0 = (int)std::floor(y_g);
  const Real p = x_g - i0;
  const Real q = y_g - j0;

  const std::int64_t N1 = (std::int64_t)mesh.nx1_blocks_root()*nx1 << Lh;
  const std::int64_t N2 = (std::int64_t)mesh.nx2_blocks_root()*nx2 << Lh;

  for(int di = 0; di < 2; ++di){
    for(int dj = 0; dj < 2; ++dj){
      const Real Wc = (di ? p : 1.0 - p)*(dj ? q : 1.0 - q);
      if(Wc <= 0.0) continue;
      std::int64_t I = hb->loc.lx1*nx1 + i0 + di;
      std::int64_t J = hb->loc.lx2*nx2 + j0 + dj;
      //outside the domain: periodic image, or folded back onto the boundary cell
      if(I < 0) I = in.periodic_x1 ? I + N1 : 0;
      if(I >= N1) I = in.periodic_x1 ? I - N1 : N1 - 1;
      if(J < 0) J = in.periodic_x2 ? J + N2 : 0;
      if(J >= N2) J = in.periodic_x2 ? J - N2 : N2 - 1;
      for(const auto& bptr : mesh.blocks()){
        const int Lb = bptr->loc.level;
        overlap_1d(I, Lh, bptr->loc.lx1*nx1, nx1, Lb, [&](int ii, Real fx){
          overlap_1d(J, Lh, bptr->loc.lx2*nx2, nx2, Lb, [&](int jj, Real fy){
            add_stencil_cell(S, bptr->slot_id, ii + bptr->nghost, jj + bptr->nghost, Wc*fx*fy);
          });
        });
      }
    }
  }
  Real wsum = 0.0;
  for(int k = 0; k < S.n; ++k) wsum += S.w[k];
  if(S.n == 0 || std::fabs(wsum - 1.0) > 1e-12)
    throw std::runtime_error("build_cic_stencil: stencil not covered by the mesh");
  return true;
}


ParticleSystem::ParticleSystem(const ParticleParams& pp, Real gamma, bool dual, Real dual_eta1, bool dual_select_energy)
  : pp_(pp), gamma_(gamma), dual_(dual), eta1_(dual_eta1), sel_e_(dual_select_energy), p_(pp.init){}

bool ParticleSystem::stencil(const Mesh& mesh, Real x, Real y, CICStencil& S) const {
  if(!build_cic_stencil(mesh, x, y, S)) return false;
  for(int k = 0; k < S.n; ++k){
    for(const auto& bptr : mesh.blocks()){
      if(bptr->slot_id != S.b[k]) continue;
      S.vol[k] = bptr->dx1()*bptr->dx2()*(pp_.depth > 0.0 ? pp_.depth : bptr->dx2());
    }
  }
  return true;
}

void ParticleSystem::gravity(const Mesh& mesh, const PotentialFn& phi, Real& gx, Real& gy) const {
  gx = 0.0;
  gy = 0.0;
  if(!phi) return;
  const int b = find_particle_block(mesh, p_.x, p_.y);
  Real dx = mesh.inputs().domain.x1max - mesh.inputs().domain.x1min, dy = dx;
  for(const auto& bptr : mesh.blocks()) if(bptr->slot_id == b){ dx = bptr->dx1(); dy = bptr->dx2(); }
  const Real ex = 1e-3*dx, ey = 1e-3*dy;
  gx = -(phi(p_.x + ex, p_.y) - phi(p_.x - ex, p_.y))/(2.0*ex);
  gy = -(phi(p_.x, p_.y + ey) - phi(p_.x, p_.y - ey))/(2.0*ey);
}

bool ParticleSystem::gas_at(Mesh& mesh, Real x, Real y, GasAtParticle& gas, Real& inv_gas_mass, CICStencil& S){
  if(!stencil(mesh, x, y, S)) return false;
  View4D data = mesh.get_data_view();
  auto sc = scratch_;
  const Real gm1 = gamma_ - 1.0, gamma = gamma_, eta1 = eta1_;
  const bool use_k = dual_ && eta1_ > 0.0, sel_e = sel_e_;
  const CICStencil St = S;
  Kokkos::parallel_for("ParticleGas", Kokkos::RangePolicy<ExecutionSpace>(0, 1), KOKKOS_LAMBDA(int){
    Real rho = 0.0, mx = 0.0, my = 0.0, pr = 0.0, w2v = 0.0;
    for(int k = 0; k < St.n; ++k){
      const int b = St.b[k], i = St.i[k], j = St.j[k];
      const Real r = data(b, i, j, IDN), u1 = data(b, i, j, IM1), u2 = data(b, i, j, IM2);
      const Real E = use_k ? dual_energy_used(data, b, i, j, gamma, eta1, sel_e) : data(b, i, j, IEN);
      rho += St.w[k]*r;
      mx += St.w[k]*u1;
      my += St.w[k]*u2;
      pr += St.w[k]*gm1*(E - 0.5*(u1*u1 + u2*u2)/r);
      w2v += St.w[k]*St.w[k]/St.vol[k];
    }
    sc(0) = rho;
    sc(1) = mx/rho;
    sc(2) = my/rho;
    sc(3) = Kokkos::fmax(pr, 0.0);
    sc(4) = w2v/rho;
  });
  Kokkos::deep_copy(scratch_h_, scratch_);
  gas = GasAtParticle{scratch_h_(0), scratch_h_(1), scratch_h_(2), scratch_h_(3)};
  inv_gas_mass = scratch_h_(4);
  return true;
}

void ParticleSystem::half_kick(Mesh& mesh, Real dt, const PotentialFn& phi){
  using namespace particle_const;
  CICStencil S;
  GasAtParticle gas;
  Real inv_gas_mass;
  if(!gas_at(mesh, p_.x, p_.y, gas, inv_gas_mass, S)){ p_.active = false; return; }
  View4D data = mesh.get_data_view();
  auto sc = scratch_;

  Real gx, gy;
  gravity(mesh, phi, gx, gy);
  const Real h = 0.5*dt;
  const GasKinetics kin = gas_kinetics(gas, pp_.mu, pp_.diameter);
  const DragLaw law = drag_law(pp_.drag, p_.radius, kin);

  //implicit two-way kick: only the length of w' needs the root solve
  const Real vgx = p_.vx + gx*h, vgy = p_.vy + gy*h;
  const Real w0x = vgx - gas.u, w0y = vgy - gas.v;
  const Real W = std::sqrt(w0x*w0x + w0y*w0y);
  const Real beta = 1.0/p_.mass + inv_gas_mass;
  const Real s = implicit_drag_speed(law, W, h*beta);
  Real F = 0.0, dF = 0.0;
  if(s > 0.0) law.eval(s, F, dF);
  const Real K = s > 0.0 ? F/s : 0.0;
  const Real factor = W > 0.0 ? s/W : 1.0;
  const Real dvx = -h*K/p_.mass*w0x*factor;
  const Real dvy = -h*K/p_.mass*w0y*factor;
  p_.vx = vgx + dvx;
  p_.vy = vgy + dvy;
  const Real dke_p = 0.5*p_.mass*((p_.vx*p_.vx + p_.vy*p_.vy) - (vgx*vgx + vgy*vgy));

  //back-reaction: momentum -m dv, exact kinetic energy per cell; returns the gas' kinetic energy change
  const Real Jx = -p_.mass*dvx, Jy = -p_.mass*dvy;
  Kokkos::parallel_for("ParticleMomentum", Kokkos::RangePolicy<ExecutionSpace>(0, 1), KOKKOS_LAMBDA(int){
    Real dke = 0.0;
    for(int k = 0; k < S.n; ++k){
      const int b = S.b[k], i = S.i[k], j = S.j[k];
      const Real r = data(b, i, j, IDN), m1 = data(b, i, j, IM1), m2 = data(b, i, j, IM2);
      const Real n1 = m1 + S.w[k]*Jx/S.vol[k];
      const Real n2 = m2 + S.w[k]*Jy/S.vol[k];
      const Real de = 0.5*((n1*n1 + n2*n2) - (m1*m1 + m2*m2))/r;
      data(b, i, j, IM1) = n1;
      data(b, i, j, IM2) = n2;
      data(b, i, j, IEN) += de;
      dke += de*S.vol[k];
    }
    sc(5) = dke;
  });
  Kokkos::deep_copy(scratch_h_, scratch_);
  const Real dissipated = -(dke_p + scratch_h_(5));

  //temperature: share of the dissipation, exchange with the gas, radiation (backward Euler)
  //the gas side implicit too: C (T_g' - T_g) = (1 - f) D - h hA (T_g' - T'), C = M_eff c_v, eliminated:
  //exchange coefficient hA C/(C + h hA) towards T_g + (1 - f) D/C
  const Real A = 4.0*PI*p_.radius*p_.radius;
  const Real mc = p_.mass*pp_.c_heat;
  const Real hA = heat_exchange_coeff(kin, p_.radius, s, gamma_, pp_.accommodation)*A;
  const Real C = kin.R/(gamma_ - 1.0)/inv_gas_mass;
  const Real d_gas = (1.0 - pp_.heat_fraction)*dissipated;
  const Real hA_eff = inv_gas_mass > 0.0 ? hA*C/(C + h*hA) : hA;
  const Real T_ex = inv_gas_mass > 0.0 ? kin.T + d_gas/C : kin.T;
  const Real a_r = pp_.eps_rad*sigma_SB*A/mc;
  const Real T_old = p_.T;
  p_.T = implicit_temperature(T_old, T_ex, kin.T, pp_.heat_fraction*dissipated/mc, hA_eff/mc, a_r, h);
  p_.T_max = std::max(p_.T_max, p_.T);
  const Real T4 = p_.T*p_.T*p_.T*p_.T, Tg4 = kin.T*kin.T*kin.T*kin.T;
  const Real q_exchange = h*hA_eff*(T_ex - p_.T);
  const Real q_radiated = h*pp_.eps_rad*sigma_SB*A*(T4 - Tg4);
  const Real q_gas = d_gas - q_exchange;

  Kokkos::parallel_for("ParticleHeat", Kokkos::RangePolicy<ExecutionSpace>(0, 1), KOKKOS_LAMBDA(int){
    for(int k = 0; k < S.n; ++k) data(S.b[k], S.i[k], S.j[k], IEN) += S.w[k]*q_gas/S.vol[k];
  });
  Kokkos::fence();
  led_.dissipated += dissipated;
  led_.heat_to_gas += q_gas;
  led_.radiated += q_radiated;
}

void ParticleSystem::first_half(Mesh& mesh, Real dt, const PotentialFn& phi){
  if(!active()) return;
  half_kick(mesh, dt, phi);
  if(!p_.active) return;
  p_.x += p_.vx*dt;
  p_.y += p_.vy*dt;
  const RegionSize& d = mesh.inputs().domain;
  const Real Lx = d.x1max - d.x1min, Ly = d.x2max - d.x2min;
  if(mesh.inputs().periodic_x1) p_.x = d.x1min + std::fmod(std::fmod(p_.x - d.x1min, Lx) + Lx, Lx);
  if(mesh.inputs().periodic_x2) p_.y = d.x2min + std::fmod(std::fmod(p_.y - d.x2min, Ly) + Ly, Ly);
  if(p_.x < d.x1min || p_.x > d.x1max || p_.y < d.x2min || p_.y > d.x2max) p_.active = false;
}

void ParticleSystem::second_half(Mesh& mesh, Real dt, const PotentialFn& phi){
  if(!active()) return;
  half_kick(mesh, dt, phi);
}

Real ParticleSystem::time_step(const Mesh& mesh) const {
  const Real inf = std::numeric_limits<Real>::infinity();
  if(!active()) return inf;
  const int b = find_particle_block(mesh, p_.x, p_.y);
  for(const auto& bptr : mesh.blocks()){
    if(bptr->slot_id != b) continue;
    const Real rate = std::fabs(p_.vx)/bptr->dx1() + std::fabs(p_.vy)/bptr->dx2();
    return rate > 0.0 ? pp_.cfl/rate : inf;
  }
  return inf;
}

bool ParticleSystem::in_block(const MeshBlock& block, Real dt, int amr_interval) const {
  if(!active() || !pp_.refine) return false;
  const Real mx = 2.0*block.dx1() + 1.5*std::fabs(p_.vx)*dt*amr_interval;
  const Real my = 2.0*block.dx2() + 1.5*std::fabs(p_.vy)*dt*amr_interval;
  return p_.x >= block.block_size.x1min - mx && p_.x <= block.block_size.x1max + mx &&
         p_.y >= block.block_size.x2min - my && p_.y <= block.block_size.x2max + my;
}

void ParticleSystem::open_output(const std::string& outdir){
  if(!pp_.on) return;
  bin_.open(outdir + "/particles.bin", std::ios::binary);
  hst_.open(outdir + "/particle.hst");
  if(!bin_ || !hst_) throw std::runtime_error("Cannot open particle output files in " + outdir);
  hst_ << "# t step x y vx vy T active Ekin Eheat dissipated heat_to_gas radiated"
          " gas_mass gas_mx gas_my gas_E rho_p u_p v_p p_p\n";
  hst_ << std::setprecision(17) << std::scientific;
}

//particles.bin per snapshot: t, count, then x y vx vy mass radius T active T_max per particle (doubles)
void ParticleSystem::write_frame(Real t){
  if(!pp_.on) return;
  const double tt = t;
  const uint64_t n = 1;
  const double rec[9] = {p_.x, p_.y, p_.vx, p_.vy, p_.mass, p_.radius, p_.T, p_.active ? 1.0 : 0.0, p_.T_max};
  bin_.write(reinterpret_cast<const char*>(&tt), sizeof(double));
  bin_.write(reinterpret_cast<const char*>(&n), sizeof(uint64_t));
  bin_.write(reinterpret_cast<const char*>(rec), sizeof(rec));
  bin_.flush();
}

//gas integrals over dA (multiply by particle_depth for the 3D budget)
void ParticleSystem::record(Mesh& mesh, Real t, int step, bool force){
  if(!pp_.on || (!force && step%pp_.hst_interval != 0)) return;
  View4D data = mesh.get_data_view();
  View1D dx1 = mesh.get_block_dx1_view(), dx2 = mesh.get_block_dx2_view();
  const int ng = mesh.inputs().nghost;
  const int ie = ng + mesh.inputs().nx1_block, je = ng + mesh.inputs().nx2_block;
  Real tot[4] = {0.0, 0.0, 0.0, 0.0};
  for(int k = 0; k < 4; ++k){
    const int var = k;
    Kokkos::parallel_reduce("ParticleGasTotals",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {mesh.num_active_blocks(), ie, je}),
      KOKKOS_LAMBDA(int b, int i, int j, Real& sum){ sum += data(b, i, j, var)*dx1(b)*dx2(b); }, tot[k]);
  }
  GasAtParticle g;
  Real inv_m = 0.0;
  CICStencil S;
  if(!(p_.active && gas_at(mesh, p_.x, p_.y, g, inv_m, S))) g = GasAtParticle{};
  const Real ekin = 0.5*p_.mass*(p_.vx*p_.vx + p_.vy*p_.vy);
  const Real eheat = p_.mass*pp_.c_heat*p_.T;
  hst_ << t << " " << step << " " << p_.x << " " << p_.y << " " << p_.vx << " " << p_.vy << " " << p_.T << " "
       << (p_.active ? 1 : 0) << " " << ekin << " " << eheat << " " << led_.dissipated << " " << led_.heat_to_gas
       << " " << led_.radiated << " " << tot[0] << " " << tot[1] << " " << tot[2] << " " << tot[3] << " "
       << g.rho << " " << g.u << " " << g.v << " " << g.p << "\n";
  hst_.flush();
}

void ParticleSystem::report(std::ostream& os) const {
  if(!pp_.on) return;
  os << "  Particle: " << (p_.active ? "active" : "inactive") << ", T = " << p_.T << " K, T_max = " << p_.T_max
     << " K" << (p_.T_max >= pp_.T_melt ? " (reached particle_T_melt)" : "") << "\n";
  os << "  Particle drag dissipation = " << led_.dissipated << " erg, to the gas = " << led_.heat_to_gas
     << " erg, radiated = " << led_.radiated << " erg\n";
}
