#pragma once

#include <functional>
#include <vector>
#include "core/hydro_config.hpp"
#include "mesh/mesh.hpp"

/*
 Optically thin radiative cooling, integrated exactly (Townsend 2009, ApJS 181, 391).

 The problem supplies the cooling function through its hooks: temperatures T_0 < ... < T_N-1
 and a host function Lambda(T). Between the T_k, Lambda is the power law through its values there,
 Lambda(T) = Lambda_k (T/T_k)^alpha_k; above T_N-1 the last power law continues. T_0 is the floor:
 a cell at or below it does not cool.

 In code units the energy loss per volume is rho^2 Lambda(T), T = p/rho, at constant density and
 velocity: dT/dt = -(gamma - 1) rho Lambda(T). With the temporal evolution function
   Y(T) = (Lambda_ref/T_ref) int_T^T_ref dT'/Lambda(T'),   T_ref = T_N-1,
 (analytic on each segment, tabulated as Y_k = Y(T_k)) one step of length dt is exact:
   Y(T_new) = Y(T_old) + (gamma - 1) rho (Lambda_ref/T_ref) dt,
 inverted on the segment it falls into; beyond Y_0 the cell has reached the floor. So the cooling
 never limits the time step and never overshoots the floor, however short the cooling time is.

 Physical units (L0, rho0, v0, T_u = mu m_H v0^2/k_B as for the conduction): with n_H = X rho/m_H,
 Lambda_code = Lambda_cgs (X/m_H)^2 rho0 L0/v0^3 at T_code = T/T_u.

 In the time step: Strang splitting,
   cooling(dt/2) [rkl2(dt/2)] hydro(dt) [rkl2(dt/2)] cooling(dt/2).
*/


struct CoolingFunction{
  std::vector<Real> T;                 //the temperatures T_k, increasing, T_0 = floor
  std::function<Real(Real)> lambda;    //Lambda(T) > 0 at the T_k (host)
  bool active() const { return T.size() >= 2 && (bool)lambda; }
};

class ExactCooling{
public:
  //tabulates Lambda_k, alpha_k, Y_k; a Parameter error for unordered or non-positive input
  explicit ExactCooling(const CoolingFunction& f);
  bool active() const { return active_; }
  //cools the active blocks' interior cells for dt; returns the volume-integrated energy removed
  //eused (dual energy, DualWork::eused): cools that thermal energy
  //E changes by the removed energy only, rho K by the same change of the thermal energy
  Real Step(Mesh& mesh, Real gamma, Real dt, const View3D& eused = View3D());

private:
  bool active_ = false;
  int n_ = 0;
  Real yfac_ = 0.0; //Lambda_ref/T_ref
  Kokkos::View<Real*, MemorySpace> T_, L_, A_, Y_;
};
