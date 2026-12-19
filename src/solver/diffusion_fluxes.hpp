#pragma once

//the diffusive face-flux kernels of AddDiffusiveFluxes as a template on dual
//(dual energy: the temperature from E_th + offset)
//Each instantiation lives in its own translation unit (diffusion.cpp: false, diffusion_dual.cpp: true):
//with both in one file GCC's inlining budget for the unit runs out and the kernels without dual energy lose ~5 %

#include "solver/diffusion.hpp"

namespace diffusion_detail { //inline helpers shared by both instantiations
  //velocity component m (IM1 or IM2) of a cell from conserved vars
  KOKKOS_INLINE_FUNCTION
  Real vel(const View4D& U, int b, int i, int j, int m){ return U(b, i, j, m)/U(b, i, j, IDN); }

  //temperature T = p/rho of a cell from conserved vars
  //DUAL: from E_th + O, the thermal energy the hydro uses (dual energy, O frozen over the operator)
  //The switch is a template argument because nvcc does not let device lambdas first-capture inside if constexpr: the kernels always pass O
  template<bool DUAL>
  KOKKOS_INLINE_FUNCTION
  Real temperature(const View4D& U, const View3D& O, int b, int i, int j, Real gm1){
    const Real rho = U(b, i, j, IDN), mx = U(b, i, j, IM1), my = U(b, i, j, IM2);
    if constexpr(DUAL) return gm1*(U(b, i, j, IEN) - 0.5*(mx*mx + my*my)/rho + O(b, i, j))/rho;
    return gm1*(U(b, i, j, IEN) - 0.5*(mx*mx + my*my)/rho)/rho;
  }

  //ddy, ddx are tangential derivatives
  //central differences, one-sided in a block's first and last row (column)
  //d(velocity m)/dy at cell (i, j): central, one-sided in the block's first/last row (no corner cells)
  KOKKOS_INLINE_FUNCTION
  Real ddy(const View4D& U, int b, int i, int j, int m, int js, int je, Real dy){
    const int jm = (j > js) ? j - 1 : j, jp = (j < je) ? j + 1 : j;
    return (vel(U, b, i, jp, m) - vel(U, b, i, jm, m))/((jp - jm)*dy);
  }

  //dT/dy and dT/dx at cell (i, j), the same stencils as ddy and ddx
  template<bool DUAL>
  KOKKOS_INLINE_FUNCTION
  Real dTdy(const View4D& U, const View3D& O, int b, int i, int j, int js, int je, Real dy, Real gm1){
    const int jm = (j > js) ? j - 1 : j, jp = (j < je) ? j + 1 : j;
    return (temperature<DUAL>(U, O, b, i, jp, gm1) - temperature<DUAL>(U, O, b, i, jm, gm1))/((jp - jm)*dy);
  }

  template<bool DUAL> 
  KOKKOS_INLINE_FUNCTION
  Real dTdx(const View4D& U, const View3D& O, int b, int i, int j, int is, int ie, Real dx, Real gm1){
    const int im = (i > is) ? i - 1 : i, ip = (i < ie) ? i + 1 : i;
    return (temperature<DUAL>(U, O, b, ip, j, gm1) - temperature<DUAL>(U, O, b, im, j, gm1))/((ip - im)*dx);
  }

  //saturated power-law heat flux through a face: q_cl = -kappa T^n dT/dn with the full |grad T|
  //(normal dtn, tangential dtt) in the factor q_sat/(q_sat + |q_cl|), q_sat = sat rho T^1.5
  KOKKOS_INLINE_FUNCTION
  Real saturated_flux(Real kappa, Real kn, Real sat, Real rf, Real tf, Real dtn, Real dtt){
    const Real k = kappa*Kokkos::pow(tf, kn);
    const Real qsat = sat*rf*tf*Kokkos::sqrt(tf);
    return -k*dtn*qsat/(qsat + k*Kokkos::sqrt(dtn*dtn + dtt*dtt));
  }

  //d(velocity m)/dx at cell (i, j): central, one-sided in the block's first/last column
  KOKKOS_INLINE_FUNCTION
  Real ddx(const View4D& U, int b, int i, int j, int m, int is, int ie, Real dx){
    const int im = (i > is) ? i - 1 : i, ip = (i < ie) ? i + 1 : i;
    return (vel(U, b, ip, j, m) - vel(U, b, im, j, m))/((ip - im)*dx);
  }
}

//has two kernels (x- and y-faces), each computing the stress and heat flux at the face and adds
//-tau*n, -(tau*u)*n + q*n to face arrays and flux registers at block edges for refluxing
template<bool DUAL>
void AddDiffusiveFluxesImpl(Mesh& mesh, const View4D& U, Real gamma, const DiffusionCoeffs& d,
                            const FaceFluxes& F, const WallFlags& walls, const View3D& O){
  using namespace diffusion_detail;
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0 || !d.active()) return;
  const int ng = mesh.inputs().nghost, nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  const int is = ng, ie = ng + nx1 - 1, js = ng, je = ng + nx2 - 1;
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  View4D reg = mesh.get_flux_view();
  const View4D fx = F.fx, fy = F.fy;
  const Real nu = d.nu, nub = d.nu_bulk, chi = d.chi, kappa = d.kappa, kn = d.kappa_n, sat = d.sat;
  const Real gm1 = gamma - 1.0, cp = gamma/gm1;
  const bool nw = walls.extent(0) > 0;
  const WallFlags wl = walls;

  //x-faces: face f between cells (i - 1, j) and (i, j), i = is + f
  Kokkos::parallel_for("DiffusiveFluxesX",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_active, nx1 + 1, nx2}),
    KOKKOS_LAMBDA(const int b, const int f, const int jj){
      if(nw && ((f == 0 && wl(b, 0)) || (f == nx1 && wl(b, 1)))) return; //free-slip, insulating wall
      const int i = is + f, j = js + jj;
      const Real dx = block_dx1(b), dy = block_dx2(b);
      const Real rf = 0.5*(U(b, i - 1, j, IDN) + U(b, i, j, IDN));
      const Real ul = vel(U, b, i - 1, j, IM1), ur = vel(U, b, i, j, IM1);
      const Real vl = vel(U, b, i - 1, j, IM2), vr = vel(U, b, i, j, IM2);
      const Real dudx = (ur - ul)/dx, dvdx = (vr - vl)/dx;
      const Real dudy = 0.5*(ddy(U, b, i - 1, j, IM1, js, je, dy) + ddy(U, b, i, j, IM1, js, je, dy));
      const Real dvdy = 0.5*(ddy(U, b, i - 1, j, IM2, js, je, dy) + ddy(U, b, i, j, IM2, js, je, dy));
      const Real div = dudx + dvdy;
      const Real mu = rf*nu, mub = rf*nub;
      const Real txx = 2.0*mu*dudx - (2.0/3.0)*mu*div + mub*div;
      const Real txy = mu*(dudy + dvdx); 
      const Real tl = temperature<DUAL>(U, O, b, i - 1, j, gm1), tr = temperature<DUAL>(U, O, b, i, j, gm1);
      Real qx = -rf*cp*chi*(tr - tl)/dx;
      if(kappa > 0.0 && sat > 0.0){
        const Real dtt = 0.5*(dTdy<DUAL>(U, O, b, i - 1, j, js, je, dy, gm1)
                            + dTdy<DUAL>(U, O, b, i, j, js, je, dy, gm1));
        qx += saturated_flux(kappa, kn, sat, rf, 0.5*(tl + tr), (tr - tl)/dx, dtt);
      }
      else if(kappa > 0.0) qx -= kappa*Kokkos::pow(0.5*(tl + tr), kn)*(tr - tl)/dx;
      const Real dF[4] = {0.0, -txx, -txy, -(txx*0.5*(ul + ur) + txy*0.5*(vl + vr)) + qx};
      for(int k = 1; k < 4; ++k){
        fx(b, f, jj, k) += dF[k];
        if(f == 0) reg(b, (int)FaceDir::XM, jj, k) += dF[k];
        if(f == nx1) reg(b, (int)FaceDir::XP, jj, k) += dF[k];
      }
    });

  //y-faces: face f between cells (i, j - 1) and (i, j), j = js + f
  Kokkos::parallel_for("DiffusiveFluxesY",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_active, nx1, nx2 + 1}),
    KOKKOS_LAMBDA(const int b, const int ii, const int f){
      if(nw && ((f == 0 && wl(b, 2)) || (f == nx2 && wl(b, 3)))) return; //free-slip, insulating wall
      const int i = is + ii, j = js + f;
      const Real dx = block_dx1(b), dy = block_dx2(b);
      const Real rf = 0.5*(U(b, i, j - 1, IDN) + U(b, i, j, IDN));
      const Real ul = vel(U, b, i, j - 1, IM1), ur = vel(U, b, i, j, IM1);
      const Real vl = vel(U, b, i, j - 1, IM2), vr = vel(U, b, i, j, IM2);
      const Real dudy = (ur - ul)/dy, dvdy = (vr - vl)/dy;
      const Real dudx = 0.5*(ddx(U, b, i, j - 1, IM1, is, ie, dx) + ddx(U, b, i, j, IM1, is, ie, dx));
      const Real dvdx = 0.5*(ddx(U, b, i, j - 1, IM2, is, ie, dx) + ddx(U, b, i, j, IM2, is, ie, dx));
      const Real div = dudx + dvdy;
      const Real mu = rf*nu, mub = rf*nub;
      const Real tyy = 2.0*mu*dvdy - (2.0/3.0)*mu*div + mub*div;
      const Real txy = mu*(dudy + dvdx);
      const Real tl = temperature<DUAL>(U, O, b, i, j - 1, gm1), tr = temperature<DUAL>(U, O, b, i, j, gm1);
      Real qy = -rf*cp*chi*(tr - tl)/dy;
      if(kappa > 0.0 && sat > 0.0){
        const Real dtt = 0.5*(dTdx<DUAL>(U, O, b, i, j - 1, is, ie, dx, gm1)
                            + dTdx<DUAL>(U, O, b, i, j, is, ie, dx, gm1));
        qy += saturated_flux(kappa, kn, sat, rf, 0.5*(tl + tr), (tr - tl)/dy, dtt);
      }
      else if(kappa > 0.0) qy -= kappa*Kokkos::pow(0.5*(tl + tr), kn)*(tr - tl)/dy;
      const Real dF[4] = {0.0, -txy, -tyy, -(txy*0.5*(ul + ur) + tyy*0.5*(vl + vr)) + qy};
      for(int k = 1; k < 4; ++k){
        fy(b, ii, f, k) += dF[k];
        if(f == 0) reg(b, (int)FaceDir::YM, ii, k) += dF[k];
        if(f == nx2) reg(b, (int)FaceDir::YP, ii, k) += dF[k];
      }
    });
}
