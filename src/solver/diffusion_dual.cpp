#include "solver/diffusion_fluxes.hpp"

//the dual energy instantiation of the diffusive face-flux kernels (see diffusion_fluxes.hpp)
template void AddDiffusiveFluxesImpl<true>(Mesh&, const View4D&, Real, const DiffusionCoeffs&,
                                           const FaceFluxes&, const WallFlags&, const View3D&);
