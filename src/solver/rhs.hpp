#pragma once

#include "core/hydro_config.hpp"
#include "mesh/mesh.hpp"
#include "solver/dual_energy.hpp"
#include "hydro/reconstruction.hpp"

//per active block and face (XM, XP, YM, YP): 1 if the face is a Hydrostatic physical wall
using WallFlags = Kokkos::View<int*[4], MemorySpace>;


/*
 The hydrodynamic right-hand side on the mesh, in two steps:

   ComputeFluxes:        one thread per FACE: reconstruct the left/right states at that face and
                         call the Riemann solver once. Faces on block edges also go into the mesh's
                         flux register, which ApplyReflux uses to correct coarse/fine faces.
   ApplyFluxDivergence:  one thread per CELL: U_to = U_from - dt/dx (Fx[i+1/2] - Fx[i-1/2])
                                                         - dt/dy (Fy[j+1/2] - Fy[j-1/2])

 Before, every cell computed all four of its face fluxes,
 so every interior face was solved twice (once by each neighbour -- T-T my mistake)
 Computing each face once halves the Riemann solves, with exactly the
 same arithmetic, so the results are bit-for-bit unchanged.

 Splitting fluxes from the update is what a multi-stage integrator (e.g. VL2) needs:
 fluxes from the stage state, update applied to the state at the start of the step.
*/

//face fluxes of all blocks:
//  fx(block, f, j, var): x-faces, f = 0..nx1 (f = 0 is the left edge of the block), j = 0..nx2-1
//  fy(block, i, f, var): y-faces, f = 0..nx2 (f = 0 is the bottom edge of the block), i = 0..nx1-1
struct FaceFluxes{
  View4D fx, fy;
};

FaceFluxes AllocateFaceFluxes(const MeshInputs& in);
//phi/well_balanced:
//with an external potential and well_balanced = true the face states come from
//the hydrostatic reconstruction (reconstruct_face_wb), otherwise phi is not used here
//first_order: piecewise-constant face states (the predictor stage of VL2)
void ComputeFluxes(Mesh& mesh, const View4D& U, Real gamma, const ReconOptions& recon,
                   const FaceFluxes& F, const View3D& phi = View3D(),
                   bool well_balanced = false, bool first_order = false,
                   const WBEquilibrium& eq = WBEquilibrium(),
                   const WallFlags& walls = WallFlags(), //Hydrostatic walls: reflecting-wall flux
                   const View3D& Eu = View3D()); //dual energy: the energy to use (DualEnergySelect)

void ApplyFluxDivergence(Mesh& mesh, const View4D& U_from, const View4D& U_to,
                         const FaceFluxes& F, Real dt);

//U_to = ca*U_a + cb*(U_b - dt div F), for multi-stage integrators (RK2: ca = cb = 1/2)
//U_to may be the same view as U_a: every cell only reads its own values.
void CombineFluxDivergence(Mesh& mesh, const View4D& U_a, const View4D& U_b, const View4D& U_to,
                           const FaceFluxes& F, Real dt, Real ca, Real cb);
