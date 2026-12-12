#include "solver/dual_energy.hpp"

void InitDualEnergy(Mesh& mesh, Real gamma){ //initialization: rho K = p_E/rho^{gamma-1} in every cell ghosts included
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0 || !mesh.inputs().dual_energy) return;
  const int ng = mesh.inputs().nghost;
  const int ni = mesh.inputs().nx1_block + 2*ng, nj = mesh.inputs().nx2_block + 2*ng;
  View4D U = mesh.get_data_view();
  Kokkos::parallel_for("InitDualEnergy",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_active, ni, nj}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      const Real r = U(b, i, j, IDN), mx = U(b, i, j, IM1), my = U(b, i, j, IM2);
      const Real p = (gamma - 1.0)*(U(b, i, j, IEN) - 0.5*(mx*mx + my*my)/r);
      U(b, i, j, IDK) = p*Kokkos::pow(r, 1.0 - gamma);
    });
}

void DualEnergySelect(Mesh& mesh, const View4D& U, Real gamma, const DualEnergy& de, const View3D& Eu){
  const int n_active = mesh.num_active_blocks();  //we fill Eu with dual_energy_used for every cell of the active block
  if(n_active == 0) return;
  const int ng = mesh.inputs().nghost;
  const int ni = mesh.inputs().nx1_block + 2*ng, nj = mesh.inputs().nx2_block + 2*ng;
  const Real eta1 = de.eta1;
  const bool sel_e = de.select_energy;
  Kokkos::parallel_for("DualEnergySelect",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_active, ni, nj}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      Eu(b, i, j) = dual_energy_used(U, b, i, j, ni, nj, gamma, eta1, sel_e); //we fill here
    });
}

void DualEnergySync(Mesh& mesh, Real gamma, const DualEnergy& de){ //resync of interior cells
  const int n_active = mesh.num_active_blocks();                   //from debug: new rho K has to go into scratch array first
  if(n_active == 0 || !de.on) return;                              //and copied back by a second kernel because tests read
  const int ng = mesh.inputs().nghost;                             //neighbours K too. TODO: maybe a better solution for this?
  const int nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  const int ni = nx1 + 2*ng, nj = nx2 + 2*ng;
  View4D U = mesh.get_data_view(), Kn = mesh.get_data_next_view(); //Kn: scratch for the new rho*K
  View1D bdx1 = mesh.get_block_dx1_view(), bdx2 = mesh.get_block_dx2_view();
  const Real eta2 = de.eta2, shock = de.shock;
  Kokkos::parallel_for("DualEnergySync",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {n_active, ng + nx1, ng + nx2}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      //the pressure from K (a cell reset last step has p_K = p_E)
      auto pk = [&](int ii, int jj){ return U(b, ii, jj, IDK)*Kokkos::pow(U(b, ii, jj, IDN), gamma - 1.0); };
      Real e0, emax;
      dual_thermal(U, b, i, j, ni, nj, e0, emax);
      Kn(b, i, j, IDK) = U(b, i, j, IDK);
      if(e0 <= 0.0) return; //E gives no usable pressure: K stays
      bool reset = e0 > eta2*emax;
      if(!reset && shock > 0.0){
        auto vel = [&](int ii, int jj, int k){ return U(b, ii, jj, k)/U(b, ii, jj, IDN); };
        const Real div = (vel(i + 1, j, IM1) - vel(i - 1, j, IM1))*bdx2(b)
                       + (vel(i, j + 1, IM2) - vel(i, j - 1, IM2))*bdx1(b);
        if(div < 0.0){
          const int ni4[4] = {i - 1, i + 1, i, i}, nj4[4] = {j, j, j - 1, j + 1};
          const Real p0 = pk(i, j);
          for(int n = 0; n < 4; ++n){
            const Real pn = pk(ni4[n], nj4[n]);
            if(pn > 0.0 && p0 > 0.0 && Kokkos::fabs(pn - p0) > shock*Kokkos::fmin(pn, p0)) reset = true;
          }
        }
      }
      if(reset) Kn(b, i, j, IDK) = (gamma - 1.0)*e0*Kokkos::pow(U(b, i, j, IDN), 1.0 - gamma);
    });
  //the tests read the neighbours' K: written back only once all are done
  Kokkos::parallel_for("DualEnergySyncCopy",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {n_active, ng + nx1, ng + nx2}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){ U(b, i, j, IDK) = Kn(b, i, j, IDK); });
}
