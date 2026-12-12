#include "solver/rhs.hpp"
#include "solver/rhs_fluxes.hpp"

//allocate the fluxes in x, y direcionts
FaceFluxes AllocateFaceFluxes(const MeshInputs& in){
  FaceFluxes F;
  F.fx = View4D("face_flux_x", in.max_blocks, in.nx1_block + 1, in.nx2_block, in.nvar);
  F.fy = View4D("face_flux_y", in.max_blocks, in.nx1_block, in.nx2_block + 1, in.nvar);
  return F;
}

//the dual energy kernels are instantiated in rhs_dual.cpp
extern template void ComputeFluxesImpl<true>(Mesh&, const View4D&, Real, const ReconOptions&,
                                             const FaceFluxes&, const View3D&, bool, bool,
                                             const WBEquilibrium&, const WallFlags&, const View3D&);


void ComputeFluxes(Mesh& mesh, const View4D& U, Real gamma, const ReconOptions& recon,
                   const FaceFluxes& F, const View3D& phi, 
                   bool well_balanced, bool first_order, const WBEquilibrium& eq,
                   const WallFlags& walls, const View3D& Eu){
  if(Eu.extent(0) > 0)
    ComputeFluxesImpl<true>(mesh, U, gamma, recon, F, phi, well_balanced, first_order, eq, walls, Eu);
  else
    ComputeFluxesImpl<false>(mesh, U, gamma, recon, F, phi, well_balanced, first_order, eq, walls, Eu);
}


void ApplyFluxDivergence(Mesh& mesh, const View4D& U_from, const View4D& U_to,
                         const FaceFluxes& F, Real dt){
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0) return;
  const int nx1 = mesh.inputs().nx1_block;
  const int nx2 = mesh.inputs().nx2_block;
  const int ng  = mesh.inputs().nghost;
  const int is = ng, ie = ng + nx1 - 1;
  const int js = ng, je = ng + nx2 - 1;
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  const View4D fx = F.fx, fy = F.fy;

  const int nvar = mesh.inputs().nvar;
  Kokkos::parallel_for("FluxDivergence",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, is, js}, {n_active, ie + 1, je + 1}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      const Real dx = block_dx1(b), dy = block_dx2(b);
      const int fi = i - is, fj = j - js; //left / bottom face of this cell
      for(int k = 0; k < nvar; ++k){ //update state using face fluxes
        U_to(b, i, j, k) = U_from(b, i, j, k) - (dt/dx)*(fx(b, fi + 1, fj, k) - fx(b, fi, fj, k))
                                              - (dt/dy)*(fy(b, fi, fj + 1, k) - fy(b, fi, fj, k));
      }
    }
  );
}

void CombineFluxDivergence(Mesh& mesh, const View4D& U_a, const View4D& U_b, const View4D& U_to,
                           const FaceFluxes& F, Real dt, Real ca, Real cb){
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0) return;
  const int nx1 = mesh.inputs().nx1_block;
  const int nx2 = mesh.inputs().nx2_block;
  const int ng  = mesh.inputs().nghost;
  const int is = ng, ie = ng + nx1 - 1;
  const int js = ng, je = ng + nx2 - 1;
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  const View4D fx = F.fx, fy = F.fy;

  const int nvar = mesh.inputs().nvar;
  Kokkos::parallel_for("CombineFluxDivergence",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, is, js}, {n_active, ie + 1, je + 1}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      const Real dx = block_dx1(b), dy = block_dx2(b);
      const int fi = i - is, fj = j - js;
      for(int k = 0; k < nvar; ++k){
        const Real ub = U_b(b, i, j, k) - (dt/dx)*(fx(b, fi + 1, fj, k) - fx(b, fi, fj, k))
                                        - (dt/dy)*(fy(b, fi, fj + 1, k) - fy(b, fi, fj, k));
        U_to(b, i, j, k) = ca*U_a(b, i, j, k) + cb*ub;
      }
    }
  );
}


template void ComputeFluxesImpl<false>(Mesh&, const View4D&, Real, const ReconOptions&,
                                       const FaceFluxes&, const View3D&, bool, bool,
                                       const WBEquilibrium&, const WallFlags&, const View3D&);
