#include "pgen/pgen.hpp"

//two colliding streams along x: uniform gas_rho0, gas_p0, velocity gas_u0 + streams_du for x < streams_x0 
//(default: the middle of the domain) and gas_u0 - streams_du beyond it
//Cold, two strong shocks run apart and leave a slab at rest in the frame moving with gas_u0

void ProblemStreams(Mesh& mesh, const SimParams& par, ProblemHooks& /*hooks*/){
  const Real gamma = par.gamma;
  const Real rho0 = par.store.get_real("gas_rho0"), p0 = par.store.get_real("gas_p0");
  const Real u0 = par.store.get_real("gas_u0"), du = par.store.get_real("streams_du");
  const Real x0 = par.store.get_real("streams_x0", 0.5*(par.xmin + par.xmax));
  View4D data = mesh.get_data_view();
  const int ng = mesh.inputs().nghost;
  for(auto& bptr : mesh.blocks()){
    const MeshBlock& b = *bptr;
    const int slot = b.slot_id, is = b.is;
    const int ni = b.block_size.nx1 + 2*ng, nj = b.block_size.nx2 + 2*ng;
    const Real x1min = b.block_size.x1min, dx = b.dx1();
    Kokkos::parallel_for("InitStreams", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {ni, nj}),
      KOKKOS_LAMBDA(int i, int j){
        const Real x = x1min + (i - is + 0.5)*dx;
        const Real u = (x < x0) ? u0 + du : u0 - du;
        data(slot, i, j, IDN) = rho0;
        data(slot, i, j, IM1) = rho0*u;
        data(slot, i, j, IM2) = 0.0;
        data(slot, i, j, IEN) = p0/(gamma - 1.0) + 0.5*rho0*u*u;
      });
  }
}
