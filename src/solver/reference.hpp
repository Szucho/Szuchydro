#pragma once

#include "core/hydro_config.hpp"
#include <functional>
#include <vector>
#include "mesh/mesh.hpp"
#include "hydro/reconstruction.hpp"

/*
 Reference equilibrium for well-balancing across refinement levels
 This is sort of a patchwork fix and maybe I will have to return here to fix the whole thing T-T

 At a level boundary the ghost exchange interpolates coarse data onto fine ghost cells
 (prolongation) and averages fine data onto coarse ghost cells (restriction). Neither operation
 knows the hydrostatic equilibrium, so it creates ghost cells that deviate from the discrete
 equilibrium of their level, and the well-balanced scheme turns that deviation into spurious flow.
 This defeats the whole purpose of the well-balanced method

 Fix: run the exchange on the DEVIATION from a reference equilibrium of each level,
   delta = U - U_ref,   U_ref = (rho_ref, 0, 0, p_ref/(gamma - 1)),
 and add the reference back afterwards. At rest delta = 0 everywhere, so every ghost cell becomes
 exactly its own level's equilibrium. The round trip (U - U_ref) + U_ref is exact in floating point
 for states within a factor of 2 of the reference (Sterbenz' lemma).

 The reference is captured from the initial state, right after the problem setup: the problem
 fills every block (ghost cells included) at the block's own resolution, so every level gets its
 own exact discrete equilibrium. On faces between blocks of the SAME level (incl. periodic wraps)
 the reference ghost cells are then made exact copies of the neighbour's reference, which keeps
 the exchange conservative (see capture). Static refinement only for now: blocks created later by AMR
 would need a reference built on the fly.

 Refinement: prolonging the full state (minmod slopes of rho and E) gives children that are
 not the fine level's equilibrium; in a stratified atmosphere the error is a grid-scale O(dx^2) pressure
 noise (|v|/cs ~ 1e-3 after a regrid, enough to make the contrast criterion refine everything).
 prolong_on_reference instead prolongs the deviation and takes the sub-cell structure from the new fine
 reference:  U_child = U_ref,child - <U_ref,child>_quartet + U_ref,parent + P(delta_parent).
 Each quartet still averages exactly to its parent cell (mass, momentum, energy conserved); at rest the
 children differ from the fine equilibrium only by the smooth offset U_ref,parent - <U_ref,child>,
 O(dx^2) relative: the price of conservation (exact balance and exact conservation exclude each other).
 Derefinement needs no change: averaging the children's deviation and correcting by the same offset is
 exactly the plain average of the children.
*/

class ReferenceEquilibrium{
public:
  //rho and p of every cell (ghost cells included) of the current state
  void capture(Mesh& mesh, Real gamma);
  //U -> U - U_ref, and back (all cells of the active blocks)
  void to_deviation(Mesh& mesh, Real gamma) const;
  void from_deviation(Mesh& mesh, Real gamma) const;
  bool captured() const { return rho_.extent(0) > 0; }
  void reset(Mesh& mesh, Real gamma, const View3D& phi, const WBEquilibrium& eq);
  bool was_reset() const { return reset_done_; }

  void begin_regrid(Mesh& mesh, const View3D& phi_old);
  void end_regrid(Mesh& mesh, Real gamma, const View3D& phi_new, const WBEquilibrium& eq,
                  const std::function<void()>& initial_into_next);

  //after end_regrid: the interior of blocks created by refinement, from the parent's old state old_data
  //(slot-indexed like before the regrid): reference + prolonged deviation, conservative per parent cell
  void prolong_on_reference(Mesh& mesh, Real gamma, const View4D& old_data);

  Real compare_with_initial(Mesh& mesh, Real gamma, const std::function<void()>& initial_into_next);
  Real check_reset_ghosts(Mesh& mesh, const View3D& phi, const WBEquilibrium& eq);

  const View3D& rho() const { return rho_; }
  const View3D& p() const { return p_; }

  void sync_same_level_ghosts(Mesh& mesh, Real gamma);


private:
  View3D rho_, p_;
  View3D rho_old_, p_old_;
  std::vector<LogicalLocation> old_locs_;
  std::vector<int> old_slots_;
  std::vector<Real> old_phi_c_;
  bool reset_done_ = false;
};
