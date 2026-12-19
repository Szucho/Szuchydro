#include "core/hydro_config.hpp"
#include "solver/diffusion_fluxes.hpp"
#include <algorithm>
#include <limits>

using namespace diffusion_detail; //namespace moved to diffusion_fluxes.hpp


//marks the faces that are Closed or Hydrostatic physical walls
//There no diffusive flux is added: free-slip and insulating
WallFlags ReflectingWallFlags(Mesh& mesh, const GridBC& bc){
  const int n_active = mesh.num_active_blocks();
  auto refl = [](BCType t){ return t == BCType::Closed || t == BCType::Hydrostatic; };
  const bool wall[4] = {refl(bc.left.type), refl(bc.right.type), refl(bc.bottom.type), refl(bc.top.type)};
  if(n_active == 0 || !(wall[0] || wall[1] || wall[2] || wall[3])) return WallFlags();
  WallFlags w("reflecting_walls", n_active);
  auto h = Kokkos::create_mirror_view(w);
  const auto& blocks = mesh.blocks();
  for(int b = 0; b < n_active; ++b)
    for(int f = 0; f < 4; ++f) h(b, f) = (blocks[b]->is_physical_boundary[f] && wall[f]) ? 1 : 0;
  Kokkos::deep_copy(w, h);
  return w;
}

//the dual energy kernels are instantiated in diffusion_dual.cpp
extern template void AddDiffusiveFluxesImpl<true>(Mesh&, const View4D&, Real, const DiffusionCoeffs&,
                                                  const FaceFluxes&, const WallFlags&, const View3D&);


//a dispatcher on the offset (empty = no dual energy)
//the plain instantiation at the end of this file, the dual one in diffusion_dual.cpp
void AddDiffusiveFluxes(Mesh& mesh, const View4D& U, Real gamma, const DiffusionCoeffs& d,
                        const FaceFluxes& F, const WallFlags& walls, const View3D& offset){
  if(offset.extent(0) > 0) AddDiffusiveFluxesImpl<true>(mesh, U, gamma, d, F, walls, offset);
  else AddDiffusiveFluxesImpl<false>(mesh, U, gamma, d, F, walls, offset);
}

//the stability limit cell by cell with the power-law conductivity: max over the active blocks'
//interior cells of max(D0, (gamma - 1) kappa T^n/rho) (1/dx^2 + 1/dy^2)
Real PowerLawTimeStep(Mesh& mesh, Real gamma, const DiffusionCoeffs& d, Real D0, Real cfl_diff, const View3D& offset){
  const int n_active = mesh.num_active_blocks();
  const int ng = mesh.inputs().nghost, nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  const View4D U = mesh.get_data_view();
  View1D bdx1 = mesh.get_block_dx1_view();
  View1D bdx2 = mesh.get_block_dx2_view();
  const Real gm1 = gamma - 1.0, kappa = d.kappa, kn = d.kappa_n;
  const bool dual = offset.extent(0) > 0; //dual energy: T from E_th + offset
  const View3D O = offset;
  Real rate = 0.0;
  Kokkos::parallel_reduce("PowerLawTimeStep",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {n_active, ng + nx1, ng + nx2}),
    KOKKOS_LAMBDA(const int b, const int i, const int j, Real& m){
      const Real dx = bdx1(b), dy = bdx2(b);
      const Real T = dual ? temperature<true>(U, O, b, i, j, gm1) : temperature<false>(U, O, b, i, j, gm1);
      const Real Dk = gm1*kappa*Kokkos::pow(T, kn)/U(b, i, j, IDN);
      const Real r = (D0 > Dk ? D0 : Dk)*(1.0/(dx*dx) + 1.0/(dy*dy));
      if(r > m) m = r;
    }, Kokkos::Max<Real>(rate));
  if(rate <= 0.0) return std::numeric_limits<Real>::max();
  return cfl_diff*0.5/rate;
}


//cfl condition for diffusion for the numerical stability of the explicit solver
Real DiffusiveTimeStep(Mesh& mesh, Real gamma, const DiffusionCoeffs& d, Real cfl_diff, const View3D& offset){
  const Real D = std::max((4.0/3.0)*d.nu + d.nu_bulk, gamma*d.chi);
  if(D <= 0.0 && d.kappa <= 0.0) return std::numeric_limits<Real>::max();
  Real dt = std::numeric_limits<Real>::max();
  if(d.kappa > 0.0) return std::min(dt, PowerLawTimeStep(mesh, gamma, d, D, cfl_diff, offset));
  for(const auto& bp : mesh.blocks()){
    const Real dx = bp->dx1(), dy = bp->dx2();
    dt = std::min(dt, cfl_diff*0.5/(D*(1.0/(dx*dx) + 1.0/(dy*dy))));
  }
  return dt;
}

template void AddDiffusiveFluxesImpl<false>(Mesh&, const View4D&, Real, const DiffusionCoeffs&,
                                            const FaceFluxes&, const WallFlags&, const View3D&);
