#include "solver/cooling.hpp"
#include "core/hydro_config.hpp"
#include <cmath>
#include <stdexcept>

ExactCooling::ExactCooling(const CoolingFunction& f){
  if(!f.active()) return;
  n_ = (int)f.T.size();
  std::vector<Real> T = f.T, L(n_), A(n_, 0.0), Y(n_, 0.0);
  for(int k = 0; k < n_; ++k){
    if(T[k] <= 0.0 || (k > 0 && T[k] <= T[k - 1]))
      throw std::runtime_error("Parameter error: cooling temperatures must be > 0 and increasing");
    L[k] = f.lambda(T[k]);
    if(!(L[k] > 0.0)) throw std::runtime_error("Parameter error: the cooling function must be > 0");
  }
  for(int k = 0; k < n_ - 1; ++k) A[k] = std::log(L[k + 1]/L[k])/std::log(T[k + 1]/T[k]);
  A[n_ - 1] = A[n_ - 2]; //the last power law continues above the table
  yfac_ = L[n_ - 1]/T[n_ - 1];
  //Y_k = Y_k+1 + (Lambda_ref/T_ref) int_T_k^T_k+1 dT/Lambda
  for(int k = n_ - 2; k >= 0; --k){
    const Real r = T[k + 1]/T[k];
    const Real I = (std::fabs(A[k] - 1.0) < 1e-12)
                 ? T[k]/L[k]*std::log(r)
                 : T[k]/(L[k]*(1.0 - A[k]))*(std::pow(r, 1.0 - A[k]) - 1.0);
    Y[k] = Y[k + 1] + yfac_*I;
  }
  T_ = Kokkos::View<Real*, MemorySpace>("cool_T", n_);
  L_ = Kokkos::View<Real*, MemorySpace>("cool_L", n_);
  A_ = Kokkos::View<Real*, MemorySpace>("cool_A", n_);
  Y_ = Kokkos::View<Real*, MemorySpace>("cool_Y", n_);
  auto hT = Kokkos::create_mirror_view(T_), hL = Kokkos::create_mirror_view(L_);
  auto hA = Kokkos::create_mirror_view(A_), hY = Kokkos::create_mirror_view(Y_);
  for(int k = 0; k < n_; ++k){ hT(k) = T[k]; hL(k) = L[k]; hA(k) = A[k]; hY(k) = Y[k]; }
  Kokkos::deep_copy(T_, hT);
  Kokkos::deep_copy(L_, hL);
  Kokkos::deep_copy(A_, hA);
  Kokkos::deep_copy(Y_, hY);
  active_ = true;
}

Real ExactCooling::Step(Mesh& mesh, Real gamma, Real dt, const View3D& eused){
  if(!active_) return 0.0;
  const int n_active = mesh.num_active_blocks();
  const int ng = mesh.inputs().nghost, nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  View4D U = mesh.get_data_view();
  View1D bdx1 = mesh.get_block_dx1_view();
  View1D bdx2 = mesh.get_block_dx2_view();
  const auto T = T_, L = L_, A = A_, Y = Y_;
  const int n = n_;
  const Real gm1 = gamma - 1.0, yfac = yfac_;
  Real removed = 0.0;
  const bool dual = eused.extent(0) > 0; //dual energy: the thermal energy the hydro uses, and rho K
  const View3D EU = eused;
  Kokkos::parallel_reduce("ExactCooling",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {n_active, ng + nx1, ng + nx2}),
    KOKKOS_LAMBDA(const int b, const int i, const int j, Real& sum){
      const Real rho = U(b, i, j, IDN);
      const Real ekin = 0.5*(U(b, i, j, IM1)*U(b, i, j, IM1) + U(b, i, j, IM2)*U(b, i, j, IM2))/rho;
      const Real eint = dual ? EU(b, i, j) : U(b, i, j, IEN) - ekin;
      const Real t0 = gm1*eint/rho;
      if(t0 <= T(0)) return; //at or below the floor: no cooling
      //segment of t0 (the last one continues above the table), Y(t0) on it
      int k = 0;
      while(k < n - 2 && t0 >= T(k + 1)) ++k;
      const Real ak = A(k), c = yfac*T(k)/L(k);
      const Real yold = (Kokkos::fabs(ak - 1.0) < 1e-12)
                      ? Y(k) - c*Kokkos::log(t0/T(k))
                      : Y(k) - c/(1.0 - ak)*(Kokkos::pow(t0/T(k), 1.0 - ak) - 1.0);
      const Real ynew = yold + gm1*rho*yfac*dt;
      Real t1 = T(0);
      if(ynew < Y(0)){
        //the segment of the new state: Y decreases with T, so walk down from k
        int m = k;
        while(m > 0 && ynew > Y(m)) --m;
        const Real am = A(m), cm = yfac*T(m)/L(m);
        t1 = (Kokkos::fabs(am - 1.0) < 1e-12)
           ? T(m)*Kokkos::exp((Y(m) - ynew)/cm)
           : T(m)*Kokkos::pow(1.0 + (1.0 - am)*(Y(m) - ynew)/cm, 1.0/(1.0 - am));
      }
      const Real enew = rho*t1/gm1;
      if(dual){ //E loses eint - enew, rho K gets the change in thermal precision
        U(b, i, j, IEN) += enew - eint;
        //a cell whose thermal energy came from K: rho K from enew directly
        //(adding the change would cancel when the gas cools by a large factor)
        //otherwise K keeps its own offset from E
        const Real ek = U(b, i, j, IDK)*Kokkos::pow(rho, gm1)/gm1;
        U(b, i, j, IDK) = (eint == ek) ? gm1*Kokkos::pow(rho, -gm1)*enew
                                       : U(b, i, j, IDK) + gm1*Kokkos::pow(rho, -gm1)*(enew - eint);
      }
      else U(b, i, j, IEN) = ekin + enew;
      sum += (eint - enew)*bdx1(b)*bdx2(b);
    }, removed);
  return removed;
}
