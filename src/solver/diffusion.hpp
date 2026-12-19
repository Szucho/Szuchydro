#pragma once

#include "core/hydro_config.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "solver/rhs.hpp"

/*
 Explicit diffusive fluxes: viscosity and thermal conduction.

 Coefficients (default 0 = off):
   nu       kinematic shear viscosity, mu = rho nu at each face
   nu_bulk  kinematic bulk viscosity, mu_b = rho nu_bulk
   chi      thermal diffusivity, heat flux q = -rho c_p chi grad T, T = p/rho, c_p = gamma/(gamma - 1)
   kappa    power-law conductivity, q = -kappa T^n grad T with n = kappa_n, independent of the
            density (Spitzer: n = 5/2); kappa is evaluated at the mean temperature of the two cells of a face.
            Follows the isotropic conduction of Brueggen, Scannapieco & Grete (2023, ApJ 951, 113: The
            Launching of Cold Clouds by Galaxy Outflows V, AthenaPK). chi and kappa exclude each other.
            Code units (L0, rho0, v0; T_code = p/rho = k T/(mu m_H v0^2)): kappa = f kappa_Sp T_u^(n + 1)/(rho0 v0^3 L0)
            with kappa_Sp = 5.6e-7 erg/(s cm K^3.5), T_u = mu m_H v0^2/k.
   sat      saturation of the power-law heat flux (Cowie & McKee 1977; Brueggen et al. 2023):
            q = q_sat/(q_sat + |q_cl|) q_cl, q_sat = sat rho T^1.5, |q_cl| from the full grad T at
            the face (normal plus tangential gradient): the same limit in every direction.
            Code units: sat = 0.34 (mu/mu_e) (mu m_H/m_e)^1/2 = 5.79 for fully ionised solar gas.
            The time step keeps the classical limit: at a temperature extremum grad T = 0, the
            flux is unsaturated there and the classical kappa sets stability (Sharma, Colella & Martin 2010).
 Stress (2D): tau = mu (grad u + grad u^T - 2/3 div(u) I) + mu_b div(u) I.
 Face fluxes added to the hyperbolic ones: momentum -tau.n, energy -(tau.u).n + q.n.

 Face gradients: the normal derivative from the two cells sharing the face; the tangential one from
 the average of the two cells' central differences, one-sided in a block's first and last row
 (column), so no corner ghost cells are needed and neighbouring blocks compute identical face fluxes.

 The fluxes go into the face arrays AND the flux register right after the hyperbolic fluxes, so
 conservation and refluxing work as for the hyperbolic part, with every integrator.
 Reflecting walls (Closed, Hydrostatic) are free-slip and insulating: no diffusive flux crosses them.

 Time step: an explicit diffusion step is stable for D dt (1/dx^2 + 1/dy^2) <= 1/2, with
 D = max(4/3 nu + nu_bulk, gamma chi) (compressive modes; temperature diffuses with gamma chi at
 constant volume); the run uses cfl_diff times this limit.

 constant volume); the run uses cfl_diff times this limit. With kappa, D = max(..., (gamma - 1) kappa T^n/rho)
 is taken cell by cell: the hottest, thinnest cell sets the step.
 Super-time-stepping: diffusion_integrator rkl2 (solver/sts.hpp) uses the same fluxes and this limit.
*/


struct DiffusionCoeffs{
  //holds nu, nubulk, chi
  //active says wheter any isn't 0
  //if inactive diffusion is skipped
  Real nu = 0.0;
  Real nu_bulk = 0.0;
  Real chi = 0.0;
  Real kappa = 0.0;
  Real kappa_n = 2.5;
  Real sat = 0.0;
  bool active() const { return nu > 0.0 || nu_bulk > 0.0 || chi > 0.0 || kappa > 0.0; }
};

//faces of the active blocks that are reflecting physical walls (Closed or Hydrostatic); empty if none
WallFlags ReflectingWallFlags(Mesh& mesh, const GridBC& bc);

//adds the viscous and conductive fluxes of the state U to F and to the flux register
//offset (dual energy, non-empty): the temperature comes from E_th + offset (DualBeforeOperator)
void AddDiffusiveFluxes(Mesh& mesh, const View4D& U, Real gamma, const DiffusionCoeffs& d,
                        const FaceFluxes& F, const WallFlags& walls, const View3D& offset = View3D());

//cfl_diff times the limit with the power-law conductivity, cell by cell (D0: the constant part of D)
Real PowerLawTimeStep(Mesh& mesh, Real gamma, const DiffusionCoeffs& d, Real D0, Real cfl_diff, const View3D& offset = View3D());
//cfl_diff times the explicit stability limit, minimum over the active blocks
Real DiffusiveTimeStep(Mesh& mesh, Real gamma, const DiffusionCoeffs& d, Real cfl_diff, const View3D& offset = View3D());
