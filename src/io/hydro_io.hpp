#pragma once

#include <string>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <map>
#include <iomanip>
#include <cstdint>
#include <vector>
#include "core/hydro_config.hpp"
#include "bvals/bvals.hpp"
#include "mesh/mesh.hpp"
#include "hydro/reconstruction.hpp"
#include "param_store.hpp"

/*
 Input / Output header for Kokkos AMR Hydro Simulation
 Bertalan Szuchovszky 20.04.2026
 
 Modified on 21.09.2026:
  - Adapted to parse full params.txt configuration files.
  - Added support for exporting binary grid structures and simulation frames directly from flat Kokkos device views

*/

//structure holding all simulation, grid, physics, and I/O parameters parsed from config files
struct SimParams {
  //grid
  int Nx=0, Ny=0, Nt=0; //root grid cells, initial number of time steps (first dt guess)
  Real t0, tf;
  Real xmin, xmax, ymin, ymax;
  //refinement
  int nx1_block = 0, nx2_block = 0;
  int nghost = 2;
  std::vector<RefinementRegion> refine_regions;
  //physics
  Real gamma;
  //boundary conditions
  std::string bc_left, bc_right, bc_top, bc_bottom;
  //problem to set up (src/pgen/); its own parameters are read from 'store'
  std::string gas_profile;
  //output
  std::string outdir;
  int n_frames = 100; //number of snapshots written to grid.bin
  //run control
  bool use_amr = true; //false -> static mesh (SMR only)
  int max_blocks = 1024; //capacity of block arrays, memory is allocated for all of them
  int amr_max_level = 3; //AMR never refines beyond this level
  int amr_interval = 5;  //check refinement level every amr interval steps
  Real amr_refine_tol = 0.05; //refine a block if the relative density jump exeeds this tolerance value
  Real amr_derefine_tol = 0.01; //derefine if it stays below this everywhere
  //one refinement criterion per run (density_gradient, pressure_gradient, vorticity, contrast, hook);
  //empty: density_gradient, or contrast when the well-balanced reference is active
  std::string amr_criterion;
  //diffusion: kinematic shear and bulk viscosity, thermal diffusivity; 0 = off
  Real viscosity_nu = 0.0, viscosity_bulk = 0.0, conduction_chi = 0.0;
  //power-law conductivity q = -kappa T^n grad T (code units, see solver/diffusion.hpp); 0 = off
  Real conduction_kappa = 0.0, conduction_n = 2.5, conduction_sat = 0.0; //sat: saturation, 0 = off
  Real cfl_diff = 0.5; //safety factor of the explicit diffusive time-step limit
  int hist_interval = 0; //history.hst: a line every N steps (0 = no history file)
  //diffusion time integration: explicit (inside the hydro stages) or rkl2 (RKL2 super-time-stepping,
  //Strang-split); sts_max_stages caps the RKL2 stages per half step
  std::string diffusion_integrator = "explicit";
  int sts_max_stages = 50;
  //passive scalars rho*s (index NVAR on), advected with the mass flux; initial s from
  //scalar_profile (zero, one, sine_x, sine_y, step_x, gauss, slab_y) unless a problem sets it; extra.bin
  int passive_scalars = 0;
  //dual energy: the entropy rho*K = p/rho^(gamma-1) at IDK, advected with the mass flux; the
  //pressure comes from K where its thermal energy is below dual_eta1 of the cell's E,
  //K is reset from E after every step where the thermal energy from E exceeds dual_eta2 of
  //the largest neighbouring E or a shock is detected (compression and a relative jump of p_K above dual_shock)
  //0 switches eta1 and shock off
  //Cooling, RKL2 diffusion and problem source terms update K with E's thermal energy
  //(solver/dual_energy.hpp, also for the tested ranges of the three thresholds)
  int dual_energy = 0;
  Real dual_eta1 = 1e-3, dual_eta2 = 0.1, dual_shock = 0.5;
  std::string dual_select = "entropy"; //eta1 tests the thermal energy from K (entropy) or from E (energy)
  std::string scalar_profile = "zero";
  Real scalar_x0 = 0.5, scalar_width = 0.1;
  //reconstruction: limiter (minmod, vanleer, superbee, mc) and variables (conserved, primitive)
  ReconOptions recon;
  //time integrator (euler, vl2, rk2), checked when integrator is created
  std::string integrator = "vl2";
  //external potential field from problems potential hook 
  //well balanced treatment on/off, by default: off
  bool well_balanced;
  //equilibrium family of the well-balanced scheme:
  //wb_equilibrium linear|isothermal|polytropic,
  //wb_polytropic_gamma (default gamma);
  //read only with well_balanced 1
  WBEquilibrium wb_eq;
  Real wb_reference_reset = -1.0; //dont reset ref
  bool wb_reference_check = false; //dont compare wb after regrid to initial
  //Dirichlet walls: fixed primitive state (rho, u, v, p), only used if that wall is Dirichlet
  struct WallState { Real rho = 0.0, u = 0.0, v = 0.0, p = 0.0; };
  WallState dir_left, dir_right, dir_bottom, dir_top;
  Real cfl = 0.4;

  //all "key value" pairs of the parameter file (problem generators read their keys here)
  ParamStore store;
};

//parameter and setup functions
SimParams readParams(const std::string& filename);
BCType parseBC(const std::string& s);
void setupOutputDir(const std::string& dir);
void writeMetadata(const std::string& outdir, const SimParams& par);
std::ofstream openGridFile(const std::string& outdir, Mesh& mesh);
void writeFrame(std::ofstream& f, Mesh& mesh, Real t);
//extra.bin: the variables beyond the hydro ones, per frame t, their count, then per block
//(same order as grid.bin) every interior cell; opened only with nvar > NVAR
std::ofstream openExtraFile(const std::string& outdir);
void writeExtraFrame(std::ofstream& f, Mesh& mesh, Real t);
void setDirichletStates(GridBC& bc, const SimParams& p);
