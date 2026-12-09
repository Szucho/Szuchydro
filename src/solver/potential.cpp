#include "solver/potential.hpp"
#include "hydro/reconstruction.hpp"

void PotentialField::fill(Mesh& mesh, const PotentialFn& phi){ //fill potential array
  const int ng = mesh.inputs().nghost;
  const int ni = mesh.inputs().nx1_block + 2*ng, nj = mesh.inputs().nx2_block + 2*ng;
  if(phi_.extent(0) == 0){
    phi_ = View3D("potential", mesh.inputs().max_blocks, ni, nj);
    h_phi_ = Kokkos::create_mirror_view(phi_);
  }
  for(const auto& bptr : mesh.blocks()){
    const MeshBlock& b = *bptr;
    const int s = b.slot_id;
    const Real dx = b.dx1(), dy = b.dx2();
    for(int i = 0; i < ni; ++i){
      const Real x = b.block_size.x1min + (i - b.is + 0.5)*dx; //cell centers
      for(int j = 0; j < nj; ++j){
        const Real y = b.block_size.x2min + (j - b.js + 0.5)*dy;
        h_phi_(s, i, j) = phi(x, y); //evaluate phi at cell centers and fill array
      }
    }
  }
  Kokkos::deep_copy(phi_, h_phi_);
}

//the potential has to work as a source term
void AddPotentialSource(Mesh& mesh, const View3D& phi, const View4D& U_stage, const View4D& U_out, Real dt){
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0) return;
  const int ng = mesh.inputs().nghost, nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  Kokkos::parallel_for("PotentialSource",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {n_active, ng + nx1, ng + nx2}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      const Real ax = (phi(b, i + 1, j) - phi(b, i - 1, j))/(2.0*block_dx1(b)); //acceleration componets
      const Real ay = (phi(b, i, j + 1) - phi(b, i, j - 1))/(2.0*block_dx2(b)); //coming from grad Phi
      const Real rho = U_stage(b, i, j, IDN);
      U_out(b, i, j, IM1) -= dt*rho*ax; //rho ax dt for time integration
      U_out(b, i, j, IM2) -= dt*rho*ay;
      U_out(b, i, j, IEN) -= dt*(U_stage(b, i, j, IM1)*ax + U_stage(b, i, j, IM2)*ay); //energy
    }
  );
}

void AddPotentialSourceBarotropic(Mesh& mesh, const View3D& phi, const View4D& U_stage, const View4D& U_out,
                                  Real dt, Real gamma, const WBEquilibrium& eq){
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0) return;
  const int ng = mesh.inputs().nghost, nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  const WBEquilibrium e = eq;
  Kokkos::parallel_for("PotentialSourceBarotropic",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, ng, ng}, {n_active, ng + nx1, ng + nx2}),
    KOKKOS_LAMBDA(const int b, const int i, const int j){
      const Real rho = U_stage(b, i, j, IDN);
      const Real mx = U_stage(b, i, j, IM1), my = U_stage(b, i, j, IM2);
      const Real p = (gamma - 1.0)*(U_stage(b, i, j, IEN) - 0.5*(mx*mx + my*my)/rho);
      const Real dx = block_dx1(b), dy = block_dx2(b);
      const Real ph = phi(b, i, j);
      //momentum: difference of the cell's own equilibrium pressure at its two faces (phi_face = mean)
      const Real fx = (wb_p0(e, p, rho, 0.5*(phi(b, i + 1, j) - ph))-wb_p0(e, p, rho, 0.5*(phi(b, i - 1, j) - ph)))/dx;
      const Real fy = (wb_p0(e, p, rho, 0.5*(phi(b, i, j + 1) - ph))-wb_p0(e, p, rho, 0.5*(phi(b, i, j - 1) - ph)))/dy;
      //energy: -(rho v).grad phi with the centred gradient, as in the linear source
      const Real ax = (phi(b, i + 1, j) - phi(b, i - 1, j))/(2.0*dx);
      const Real ay = (phi(b, i, j + 1) - phi(b, i, j - 1))/(2.0*dy);
      U_out(b, i, j, IM1) += dt*fx;
      U_out(b, i, j, IM2) += dt*fy;
      U_out(b, i, j, IEN) -= dt*(mx*ax + my*ay);
    }
  );
}

//ghost cell (gi, gj) of a Hydrostatic wall from the adjacent interior cell (ii, jj)
KOKKOS_INLINE_FUNCTION
void hydrostatic_ghost(const View4D& U, const View3D& phi, Real gamma,
                       int b, int gi, int gj, int ii, int jj){
  const Real rho_in = U(b, ii, jj, IDN);
  const Real p_in = (gamma - 1.0)*(U(b, ii, jj, IEN) - 0.5*(U(b, ii, jj, IM1)*U(b, ii, jj, IM1)
                                                          + U(b, ii, jj, IM2)*U(b, ii, jj, IM2))/rho_in);
  const Real rho_old = U(b, gi, gj, IDN);
  const Real u = U(b, gi, gj, IM1)/rho_old, v = U(b, gi, gj, IM2)/rho_old; //mirrored, reflected
  const Real p = p_in - rho_in*(phi(b, gi, gj) - phi(b, ii, jj));
  U(b, gi, gj, IDN) = rho_in;
  U(b, gi, gj, IM1) = rho_in*u;
  U(b, gi, gj, IM2) = rho_in*v;
  U(b, gi, gj, IEN) = p/(gamma - 1.0) + 0.5*rho_in*(u*u + v*v);
}

//barotropic ghost cell (M3b.2): rho and p of the interior cell's own equilibrium, extrapolated
KOKKOS_INLINE_FUNCTION
void hydrostatic_ghost_baro(const View4D& U, const View3D& phi, Real gamma, const WBEquilibrium& e,
                            int b, int gi, int gj, int ii, int jj, int nvar){
  const Real rho_in = U(b, ii, jj, IDN);
  const Real p_in = (gamma - 1.0)*(U(b, ii, jj, IEN) - 0.5*(U(b, ii, jj, IM1)*U(b, ii, jj, IM1)
                                                          + U(b, ii, jj, IM2)*U(b, ii, jj, IM2))/rho_in);
  const Real rho_old = U(b, gi, gj, IDN);
  const Real u = U(b, gi, gj, IM1)/rho_old, v = U(b, gi, gj, IM2)/rho_old; //mirrored, reflected
  const Real dphi = phi(b, gi, gj) - phi(b, ii, jj);
  const Real rho = wb_rho0(e, p_in, rho_in, dphi), p = wb_p0(e, p_in, rho_in, dphi);
  U(b, gi, gj, IDN) = rho;
  U(b, gi, gj, IM1) = rho*u;
  U(b, gi, gj, IM2) = rho*v;
  U(b, gi, gj, IEN) = p/(gamma - 1.0) + 0.5*rho*(u*u + v*v);
  //passive variables: the mirrored specific value s
  for(int k = (int)NVAR; k < nvar; ++k) U(b, gi, gj, k) = rho*(U(b, gi, gj, k)/rho_old);
}

WallFlags HydrostaticWallFlags(Mesh& mesh, const GridBC& bc){
  const int n_active = mesh.num_active_blocks();
  const bool wall[4] = {bc.left.type == BCType::Hydrostatic, bc.right.type == BCType::Hydrostatic,
                        bc.bottom.type == BCType::Hydrostatic, bc.top.type == BCType::Hydrostatic};
  if(n_active == 0 || !(wall[0] || wall[1] || wall[2] || wall[3])) return WallFlags();

  //per active block: which faces are Hydrostatic physical walls (XM, XP, YM, YP)
  WallFlags hw("hydrostatic_walls", n_active);
  auto h_hw = Kokkos::create_mirror_view(hw);  //mirror: same layout as the device view
  const auto& blocks = mesh.blocks();
  for(int b = 0; b < n_active; ++b)
    for(int f = 0; f < 4; ++f) h_hw(b, f) = (blocks[b]->is_physical_boundary[f] && wall[f]) ? 1 : 0;
  Kokkos::deep_copy(hw, h_hw);
  return hw;
}

void ApplyHydrostaticGhosts(Mesh& mesh, const View3D& phi, const GridBC& bc,
                            Real gamma, const WBEquilibrium& eq){
  const int n_active = mesh.num_active_blocks();
  if(n_active == 0) return;
  const WallFlags hw = HydrostaticWallFlags(mesh, bc);
  if(hw.extent(0) == 0) return;

  View4D U = mesh.get_data_view();
  const int ng = mesh.inputs().nghost, nx1 = mesh.inputs().nx1_block, nx2 = mesh.inputs().nx2_block;
  const int is = ng, ie = ng + nx1 - 1, js = ng, je = ng + nx2 - 1;


  //x-walls: ghost columns, interior rows; y-walls: ghost rows, interior columns
  const WBEquilibrium e = eq;                  //plain struct copied into the kernels
  const int nvar = mesh.inputs().nvar;
  Kokkos::parallel_for("HydrostaticGhostsX",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, js, 0}, {n_active, je + 1, ng}),
    KOKKOS_LAMBDA(const int b, const int j, const int g){
      if(hw(b, 0)) hydrostatic_ghost_baro(U, phi, gamma, e, b, is - 1 - g, j, is, j, nvar);
      if(hw(b, 1)) hydrostatic_ghost_baro(U, phi, gamma, e, b, ie + 1 + g, j, ie, j, nvar);
    });
  Kokkos::parallel_for("HydrostaticGhostsY",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, is, 0}, {n_active, ie + 1, ng}),
    KOKKOS_LAMBDA(const int b, const int i, const int g){
      if(hw(b, 2)) hydrostatic_ghost_baro(U, phi, gamma, e, b, i, js - 1 - g, i, js, nvar);
      if(hw(b, 3)) hydrostatic_ghost_baro(U, phi, gamma, e, b, i, je + 1 + g, i, je, nvar);
    });
}
