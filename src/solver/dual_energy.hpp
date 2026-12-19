#pragma once

#include "core/hydro_config.hpp"
#include "mesh/mesh.hpp"

/*
 Dual energy: the entropy rho*K = p/rho^(gamma-1) (K = p/rho^gamma) at IDK next to the total energy E.
 In smooth flow K obeys the transport equation d(rho K)/dt + div(rho K v) = 0 and is advected by the
 mass flux like a passive scalar, so where the thermal energy is a tiny part of the local energy
 (cold, fast flows) the pressure from K is far more accurate than (gamma - 1)(E - E_kin). E stays the
 conserved variable and is never overwritten, as in Enzo (Bryan et al. 1995, 2014); the entropy
 variable follows Ryu et al. 1993.
 The pressure test (eta1) compares the thermal energy from K with the cell's own E: at a stagnation
 point of a cold flow E is mostly E's numerical heating, so K stays in use; a neighbour maximum
 would read unfilled corner ghost cells and break conservation (two blocks deciding differently for
 one face). The reset test (eta2) runs on interior cells only and compares E_th from E with E_max,
 the largest E of the cell and its 4 neighbours (Bryan et al. 2014; Cholla, RAMSES): there the cell's
 own E would let a stagnation point's noise reset K.
   pressure: from K where E_th,K = p_K/(gamma - 1) < eta1 E, inside the flux and time-step
             kernels only (DualEnergySelect writes the energy E_kin + p_K/(gamma - 1) they use,
             U keeps its E), and from K wherever E_th <= 0. K is trusted until the reset below:
             testing E_th from E instead (dual_select energy, Enzo and Cholla) also calls cold
             cells warm where E carries numerical heating, at the stagnation point of a converging
             cold flow by factors ~1e4. The price of K: a cell a shock reaches uses its cold K for
             the rest of that step.
   reset:    after every step K = p_E/rho^gamma where E_th > 0 and either E_th > eta2 E_max
             (Bryan et al. 2014) or the cell is compressed (div v < 0) and the relative jump
             |p_n - p|/min(p_n, p) of p_K = K rho^gamma to a neighbour exceeds shock. In cold
             smooth flow p_E is truncation noise (and a cell using it next to cells using p_K would
             look like a shock), while at a shock the density jump makes p_K jump too; a cell reset
             in the previous step has p_K = p_E. The test does not depend on the bulk velocity, so
             it finds shocks in fast flows, where the eta2 test alone misses them (Trac & Pen 2004).
 eta1 = 0 and shock = 0 switch those parts off. Thresholds tested with scripts/dual_thresholds.py on
 dual_cold_compress, dual_amr, dual_collide, dual_streams and dual_khi (128 cells per wavelength, Mach
 1e4 and 850 streams, a slab at Mach ~6 of its own sound speed, shear Mach 100): the defaults eta1 1e-3,
 eta2 0.1, shock 0.5 lie inside the passing ranges eta1 1e-4 - 3e-3 (1e-2: Kelvin-Helmholtz uses 94.5 %
 of E's thermal energy; 1e-4 keeps 100 % there, 1e-3 96 %), eta2 0.1 - 1 (0.03 resets K in smooth cold
 flow; no test tells 0.1 from 1: the shear heating eta2 is for comes with shocks the detector already
 finds) and shock 0.15 - 1 (0.1 fires in smooth compression, 1.5 misses the shock in fast gas). The
 smooth-compression edge depends on resolution: coarser grids give larger jumps per cell.
 dual_select energy failed every combination (pressure at the stagnation point off by ~1e4).
*/



struct DualEnergy{
  bool on = false;
  Real eta1 = 0.0, eta2 = 0.1, shock = 0.0;
  bool select_energy = false; //eta1 tests the thermal energy from E (Enzo, Cholla) instead of K
};

//thermal energy from E and E_max of cell (i, j); neighbours outside the block arrays are skipped
KOKKOS_INLINE_FUNCTION
void dual_thermal(const View4D& U, int b, int i, int j, int ni, int nj, Real& eth, Real& emax){
  const Real r = U(b, i, j, IDN), mx = U(b, i, j, IM1), my = U(b, i, j, IM2);
  eth = U(b, i, j, IEN) - 0.5*(mx*mx + my*my)/r;
  emax = U(b, i, j, IEN);
  if(i > 0) emax = Kokkos::fmax(emax, U(b, i - 1, j, IEN));
  if(i < ni - 1) emax = Kokkos::fmax(emax, U(b, i + 1, j, IEN));
  if(j > 0) emax = Kokkos::fmax(emax, U(b, i, j - 1, IEN));
  if(j < nj - 1) emax = Kokkos::fmax(emax, U(b, i, j + 1, IEN));
}

//the thermal energy the flux kernels use for cell (i, j): E_th from E, or p_K/(gamma - 1) in cold cells
//(directly, not as a difference of the large E and E_kin)
//Local: the flux stencils read ghost cells, whose corner neighbours are never filled,
//so a neighbour maximum would differ between the two blocks of a face and break conservation
KOKKOS_INLINE_FUNCTION
Real dual_thermal_used(const View4D& U, int b, int i, int j, Real gamma, Real eta1, bool select_energy){
  const Real r = U(b, i, j, IDN), mx = U(b, i, j, IM1), my = U(b, i, j, IM2), E = U(b, i, j, IEN);
  const Real eth = E - 0.5*(mx*mx + my*my)/r;
  const Real ek = U(b, i, j, IDK)*Kokkos::pow(r, gamma - 1.0)/(gamma - 1.0);
  if((select_energy ? eth : ek) >= eta1*E && eth > 0.0) return eth;
  return ek;
}

//the energy the flux kernels use for cell (i, j): E, or E_kin + p_K/(gamma - 1) in cold cells
KOKKOS_INLINE_FUNCTION
Real dual_energy_used(const View4D& U, int b, int i, int j, Real gamma, Real eta1, bool select_energy){
  const Real r = U(b, i, j, IDN), mx = U(b, i, j, IM1), my = U(b, i, j, IM2), E = U(b, i, j, IEN);
  const Real eth = E - 0.5*(mx*mx + my*my)/r;
  const Real ek = U(b, i, j, IDK)*Kokkos::pow(r, gamma - 1.0)/(gamma - 1.0);
  if((select_energy ? eth : ek) >= eta1*E && eth > 0.0) return E;
  return E - eth + ek;
}

//QUICK FIX, TODO: revisit later?
//the four stencil states of a face along x (di = 1, dj = 0) or y (0, 1) take their energy from Eu
//A compile-time switch outside the kernel lambdas:
//nvcc does not let a device lambda capture a variable first inside if constexpr,
//so the lambdas always pass Eu and DUAL = false ignores it
template<bool DUAL>
KOKKOS_INLINE_FUNCTION
void dual_stencil_energy(Vec4& m2, Vec4& m1, Vec4& c0, Vec4& p1, const View3D& Eu, int b, int i, int j,
                         int di, int dj){
  if constexpr(DUAL){
    m2[IEN] = Eu(b, i - 2*di, j - 2*dj);
    m1[IEN] = Eu(b, i - di, j - dj);
    c0[IEN] = Eu(b, i, j);
    p1[IEN] = Eu(b, i + di, j + dj);
  }
}

//the pressure of the time-step kernel: from the energy the flux kernels use (DUAL) or from E
template<bool DUAL>
KOKKOS_INLINE_FUNCTION
Real dual_cfl_pressure(Real p_E, const View4D& U, int b, int i, int j, Real gamma, Real eta1,
                       bool select_energy){
  if constexpr(DUAL){
    const Real r = U(b, i, j, IDN), mx = U(b, i, j, IM1), my = U(b, i, j, IM2);
    return (gamma - 1.0)*(dual_energy_used(U, b, i, j, gamma, eta1, select_energy) - 0.5*(mx*mx + my*my)/r);
  }
  return p_E;
}


/*
 FIX FOR SHOCK DETECTION ISSUE
 Split operators (cooling, RKL2 diffusion, problem source terms) with dual energy:
   before: e_used (E_th from E, or p_K/(gamma - 1) in cold cells), O = e_used - E_th and a snapshot of
           E_th and rho in every cell; the operator takes its temperature from (gamma - 1)(E_th + O)/rho, O frozen over the operator
   after:  rho K = (rho_new/rho_old) rho K + (gamma - 1) rho_new^(1 - gamma) (E_th,new - E_th,old)
 At fixed density p, and so rho K, is linear in the thermal energy: the update is exact for every
 operator that keeps rho (all of ours), E only changes by what the operator adds or removes
 Through E the change carries E's rounding, eps E ~ eps Mach^2 e:
 cooling, a cell-local operator, instead starts from e_used itself and hands rho K its own change (no after step)
 eta1 = 0 gives O = 0: the operators then see the temperature of E, as without dual energy.
*/


struct DualWork{
  View3D offset;     //O = e_used - E_th, every cell of the active blocks (ghost cells too)
  View3D eused;      //e_used itself
  View3D eth0, rho0; //E_th and rho before the operator
};
DualWork AllocateDualWork(const MeshInputs& in);

//O and the snapshot, before a split operator (ghost cells filled)
void DualBeforeOperator(Mesh& mesh, Real gamma, const DualEnergy& de, const DualWork& w);

//rho K follows the operator's change of E_th (interior cells; the caller fills the ghost cells)
void DualAfterOperator(Mesh& mesh, Real gamma, const DualWork& w);


//rho*K from the pressure of E in every cell, ghost cells included (after the problem set U)
void InitDualEnergy(Mesh& mesh, Real gamma);

//the energy the flux kernels use, every cell of the active blocks (ghost cells filled) into Eu
void DualEnergySelect(Mesh& mesh, const View4D& U, Real gamma, const DualEnergy& de, const View3D& Eu);

//after every step: reset rho*K from E in the interior cells the eta2 or shock test selects;
//needs filled ghost cells, and the ghost cells need filling again afterwards
void DualEnergySync(Mesh& mesh, Real gamma, const DualEnergy& de);
