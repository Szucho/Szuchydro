#include "pgen/pgen.hpp"
#include <cmath>
#include <stdexcept>

//Kelvin-Helmholtz instability aesthetic run
//density and x-velocity of the smooth shear profile at scaled height ys = (y - ymin)/Ly
KOKKOS_INLINE_FUNCTION void khi_layer(const Real ys, const Real rho_outer, const Real rho_inner, const Real u_outer, const Real u_inner, const Real smoothing_length, Real& rho, Real& u){
  const Real rho_half_jump = 0.5*(rho_outer - rho_inner);
  const Real u_half_jump = 0.5*(u_outer - u_inner);
  if(ys < 0.25){
    const Real decay = Kokkos::exp((ys - 0.25)/smoothing_length);
    rho = rho_outer - rho_half_jump*decay;
    u = u_outer - u_half_jump*decay;
  }
  else if(ys < 0.5){
    const Real decay = Kokkos::exp((0.25 - ys)/smoothing_length);
    rho = rho_inner + rho_half_jump*decay;
    u = u_inner + u_half_jump*decay;
  }
  else if(ys < 0.75){
    const Real decay = Kokkos::exp((ys - 0.75)/smoothing_length);
    rho = rho_inner + rho_half_jump*decay;
    u = u_inner + u_half_jump*decay;
  }
  else{
    const Real decay = Kokkos::exp((0.75 - ys)/smoothing_length);
    rho = rho_outer - rho_half_jump*decay;
    u = u_outer - u_half_jump*decay;
  }
}

//smooth Kelvin-Helmholtz shear layers (McNally et al. 2012) with a sinusoidal v perturbation, point values at cell centres
void ProblemKhi(Mesh& mesh, const SimParams& par, ProblemHooks& /*hooks*/){
  for(const std::string* bc : {&par.bc_left, &par.bc_right, &par.bc_bottom, &par.bc_top})
    if(*bc != "Periodic")
      throw std::runtime_error("Parameter error: khi needs Periodic boundaries on all sides");
  const ParamStore& s = par.store;
  const Real gamma = par.gamma;
  const Real rho_outer = s.get_real("khi_rho1", 1.0);
  const Real rho_inner = s.get_real("khi_rho2", 2.0);
  const Real u_outer = s.get_real("khi_u1", 0.5);
  const Real u_inner = s.get_real("khi_u2", -0.5);
  const Real smoothing_length = s.get_real("khi_width", 0.025);
  const Real perturbation = s.get_real("khi_pert", 0.01);
  const Real p0 = s.get_real("gas_p0", 2.5);
  if(smoothing_length <= 0.0)
    throw std::runtime_error("Parameter error: khi_width must be > 0");
  const Real xmin = par.xmin, ymin = par.ymin;
  const Real Lx = par.xmax - par.xmin, Ly = par.ymax - par.ymin;
  View4D data = mesh.get_data_view();
  const int nghost = mesh.inputs().nghost;
  for(auto& bptr : mesh.blocks()){
    const MeshBlock& b = *bptr;
    const int b_slot = b.slot_id, is = b.is, js = b.js;
    const int total_i = b.block_size.nx1 + 2*nghost, total_j = b.block_size.nx2 + 2*nghost;
    const Real x1min = b.block_size.x1min, x2min = b.block_size.x2min, dx = b.dx1(), dy = b.dx2();
    Kokkos::parallel_for("InitKhi", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {total_i, total_j}),
      KOKKOS_LAMBDA(int i, int j){
        const Real x = x1min + (i - is + 0.5)*dx;
        const Real y = x2min + (j - js + 0.5)*dy;
        Real rho = 0.0, u = 0.0;
        khi_layer((y - ymin)/Ly, rho_outer, rho_inner, u_outer, u_inner, smoothing_length, rho, u);
        const Real v = perturbation*Kokkos::sin(4.0*M_PI*(x - xmin)/Lx);
        data(b_slot, i, j, IDN) = rho;
        data(b_slot, i, j, IM1) = rho*u;
        data(b_slot, i, j, IM2) = rho*v;
        data(b_slot, i, j, IEN) = p0/(gamma - 1.0) + 0.5*rho*(u*u + v*v);
      }
    );
  }
}
