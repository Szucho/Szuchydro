#include "solver/rhs_fluxes.hpp"

//the dual energy instantiation of the face-flux kernels (see rhs_fluxes.hpp)
template void ComputeFluxesImpl<true>(Mesh&, const View4D&, Real, const ReconOptions&,
                                      const FaceFluxes&, const View3D&, bool, bool,
                                      const WBEquilibrium&, const WallFlags&, const View3D&);
