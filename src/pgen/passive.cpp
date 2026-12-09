#include "pgen/pgen.hpp"
#include <cmath>

//initial passive scalars rho*s from scalar_profile, after the problem has set rho
//(all scalars get the same profile; a problem can overwrite them afterwards)
void InitPassiveScalars(Mesh& mesh, const SimParams& par){
  const int nvar = mesh.inputs().nvar;
  if(nvar <= (int)NVAR) return;
  const std::string sp = par.scalar_profile;
  const int mode = (sp == "one") ? 1 : (sp == "sine_x") ? 2 : (sp == "sine_y") ? 3
                 : (sp == "step_x") ? 4 : (sp == "gauss") ? 5 : 0;
  const Real x0 = par.scalar_x0, w = par.scalar_width;
  const Real Lx = par.xmax - par.xmin, Ly = par.ymax - par.ymin;
  const Real xmin = par.xmin, ymin = par.ymin, yc = 0.5*(par.ymin + par.ymax);
  View4D data = mesh.get_data_view();
  const int ng = mesh.inputs().nghost;
  for(auto& bptr : mesh.blocks()){
    const MeshBlock& b = *bptr;
    const int slot = b.slot_id;
    const Real bx0 = b.block_size.x1min, by0 = b.block_size.x2min, dx = b.dx1(), dy = b.dx2();
    const int ni = b.block_size.nx1 + 2*ng, nj = b.block_size.nx2 + 2*ng;
    Kokkos::parallel_for("InitPassiveScalars",
      Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {ni, nj}),
      KOKKOS_LAMBDA(int i, int j){
        const Real x = bx0 + (i - ng + 0.5)*dx, y = by0 + (j - ng + 0.5)*dy;
        Real s = 0.0;
        if(mode == 1) s = 1.0;
        if(mode == 2) s = 1.0 + 0.5*Kokkos::sin(2.0*M_PI*(x - xmin)/Lx);
        if(mode == 3) s = 1.0 + 0.5*Kokkos::sin(2.0*M_PI*(y - ymin)/Ly);
        if(mode == 4) s = (x < x0) ? 1.0 : 0.0;
        if(mode == 5) s = Kokkos::exp(-((x - x0)*(x - x0) + (y - yc)*(y - yc))/(2.0*w*w));
        for(int k = (int)NVAR; k < nvar; ++k) data(slot, i, j, k) = data(slot, i, j, IDN)*s;
      });
  }
}
