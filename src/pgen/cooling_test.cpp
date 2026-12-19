#include "pgen/pgen.hpp"
#include <cmath>
#include <stdexcept>

/*
 Cooling tests: gas at rest at constant pressure gas_p0, cooled by the cool_* power law.
   cool_mode uniform   T = gas_p0/gas_rho0 everywhere
   cool_mode hotspot   T = T0 (1 + cool_amp exp(-r^2/(2 cool_sigma^2))) around the domain centre
 cool_heat H > 0: a constant heating rate per volume, added inside the hydro stages, so that a
 uniform gas settles where rho^2 Lambda(T) = H.
 gas_u0: a uniform bulk velocity along x (default 0)
 with periodic x the solution is the one at rest, shifted (cold and fast, the dual energy tests).
*/


void ProblemCoolingTest(Mesh& mesh, const SimParams& par, ProblemHooks& hooks){
  const auto& s = par.store;
  const Real gamma = par.gamma;
  const Real rho0 = s.get_real("gas_rho0"), p0 = s.get_real("gas_p0");
  const std::string mode = s.get("cool_mode", "uniform");
  if(mode != "uniform" && mode != "hotspot")
    throw std::runtime_error("Parameter error: unknown cool_mode '" + mode
                             + "' (uniform, hotspot)");
  const Real A = (mode == "hotspot") ? s.get_real("cool_amp") : 0.0;
  const Real sig = (mode == "hotspot") ? s.get_real("cool_sigma", 0.1) : 1.0;
  const Real heat = s.get_real("cool_heat", 0.0);
  const Real u0 = s.get_real("gas_u0", 0.0);
  if(heat < 0.0) throw std::runtime_error("Parameter error: cool_heat must be >= 0");
  const Real T0 = p0/rho0;
  const Real xc = 0.5*(par.xmin + par.xmax), yc = 0.5*(par.ymin + par.ymax);
  View4D data = mesh.get_data_view();
  const int ng = mesh.inputs().nghost;
  for(auto& bptr : mesh.blocks()){
    const MeshBlock& b = *bptr;
    const int slot = b.slot_id;
    const Real x0 = b.block_size.x1min, y0 = b.block_size.x2min, dx = b.dx1(), dy = b.dx2();
    const int ni = b.block_size.nx1 + 2*ng, nj = b.block_size.nx2 + 2*ng;
    Kokkos::parallel_for("InitCoolingTest",
      Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {ni, nj}),
      KOKKOS_LAMBDA(int i, int j){
        const Real x = x0 + (i - ng + 0.5)*dx, y = y0 + (j - ng + 0.5)*dy;
        const Real r2 = (x - xc)*(x - xc) + (y - yc)*(y - yc);
        const Real T = T0*(1.0 + A*Kokkos::exp(-r2/(2.0*sig*sig)));
        const Real rho = p0/T;
        data(slot, i, j, IDN) = rho;
        data(slot, i, j, IM1) = rho*u0;
        data(slot, i, j, IM2) = 0.0;
        data(slot, i, j, IEN) = p0/(gamma - 1.0) + 0.5*rho*u0*u0;
      });
  }
  PowerLawCoolingFromParams(par, hooks);
  if(heat > 0.0){
    hooks.smooth_sources = [heat](Mesh& m, const View4D&, const View4D& Uo, Real dt){
      const int na = m.num_active_blocks();
      const int g = m.inputs().nghost, nx1 = m.inputs().nx1_block, nx2 = m.inputs().nx2_block;
      Kokkos::parallel_for("CoolingTestHeating",
        Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, g, g}, {na, g + nx1, g + nx2}),
        KOKKOS_LAMBDA(const int b, const int i, const int j){ Uo(b, i, j, IEN) += dt*heat; });
    };
  }
}
