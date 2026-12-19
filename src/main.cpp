//includes needed
#include <cmath>
#include <exception>
#include <iomanip>
#include <ios>
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <stdexcept>
#include <chrono>
#include <limits>
#include <Kokkos_Core.hpp>
#include <memory>

//hpp files written by me
#include "core/hydro_config.hpp"
#include "bvals/bvals.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hllc.hpp"
#include "hydro/slope_limiters.hpp"
#include "hydro/reconstruction.hpp"
#include "io/hydro_io.hpp"
#include "io/history.hpp"
#include "pgen/pgen.hpp"
#include "solver/time_integrator.hpp"
#include "solver/potential.hpp"
#include "solver/reference.hpp"
#include "solver/diffusion.hpp"
#include "solver/sts.hpp"
#include "solver/cooling.hpp"
#include "solver/dual_energy.hpp"
#include "particles/particles.hpp"

//CFL time step calculation (GPU/CPU parallel reduction)
//DUAL: dual energy, the pressure of the
//flux kernels (a compile-time switch, like ComputeFluxes)
template<bool DUAL>
Real compute_cfl_dt_impl(Mesh& mesh, Real gamma, Real cfl_max, const DualEnergy& de){
  int n_active = mesh.num_active_blocks();
  if(n_active == 0) return 1.0;

  View4D data = mesh.get_data_view();
  int nx1 = mesh.inputs().nx1_block;
  int nx2 = mesh.inputs().nx2_block;
  int nghost = mesh.inputs().nghost;
  int is = nghost, ie = nghost + nx1 - 1;
  int js = nghost, je = nghost + nx2 - 1;

  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();

  Real max_wave_speed = 0.0;
  //these are for the dual energy, they tell us when to use entropy instead of the conserved E
  const Real eta1 = de.eta1;
  const bool sel_e = de.select_energy;

  Kokkos::parallel_reduce(
    "ComputeCFL",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, is, js}, {n_active, ie + 1, je + 1}),
    KOKKOS_LAMBDA(const int b, const int i, const int j, Real& local_max){
      Real dx1 = block_dx1(b);
      Real dx2 = block_dx2(b);

      Vec4 q_cell;
      for(size_t k = 0; k < NVAR; ++k){
        q_cell[k] = data(b, i, j, k);
      }

      Real rho = q_cell[IDN];
      Real u = q_cell[IM1]/rho;
      Real v = q_cell[IM2]/rho;
      Real p = (gamma - 1.0)*(q_cell[IEN] - rho*0.5*(u*u + v*v));
      p = dual_cfl_pressure<DUAL>(p, data, b, i, j, gamma, eta1, sel_e); //calculate pressure from entropy
      Real cs = Kokkos::sqrt(gamma*p/rho);

      Real speed = (Kokkos::abs(u) + cs)/dx1 + (Kokkos::abs(v) + cs)/dx2;
      if(speed > local_max) local_max = speed;
    },
    Kokkos::Max<Real>(max_wave_speed)
  );

  return cfl_max/max_wave_speed;
}

//wrapper for when to use the dual energy
Real compute_cfl_dt(Mesh& mesh, Real gamma, Real cfl_max, const DualEnergy& de = DualEnergy()){
  if(de.on && de.eta1 > 0.0) return compute_cfl_dt_impl<true>(mesh, gamma, cfl_max, de);
  return compute_cfl_dt_impl<false>(mesh, gamma, cfl_max, de);
}

//for conservation check: volume integral of conserved variable k (0 = mass, 3 = energy)
Real compute_total(Mesh& mesh, size_t k) {
  int n_active = mesh.num_active_blocks();
  if(n_active == 0) return 0.0;

  View4D data = mesh.get_data_view();
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  int nghost = mesh.inputs().nghost;
  int is = nghost, ie = nghost + mesh.inputs().nx1_block - 1;
  int js = nghost, je = nghost + mesh.inputs().nx2_block - 1;

  Real total = 0.0;
  //sum over active cell indices [is, ie] x [js, je]
  Kokkos::parallel_reduce("ComputeTotal",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, is, js}, {n_active, ie + 1, je + 1}),
    KOKKOS_LAMBDA(const int b, const int i, const int j, Real& local_sum){
      local_sum += data(b, i, j, k) * block_dx1(b) * block_dx2(b);
    },
    total
  );
  return total;
}

//net outflow rate of conserved variable k through the physical domain walls,
//integrated from the face fluxes the solver actually used in the last step
Real compute_boundary_outflow(Mesh& mesh, size_t k) {
  int n_active = mesh.num_active_blocks();
  if(n_active == 0) return 0.0;

  View4D flux = mesh.get_flux_view();
  IntView2D n_level = mesh.get_neighbor_level_view();
  View1D block_dx1 = mesh.get_block_dx1_view();
  View1D block_dx2 = mesh.get_block_dx2_view();
  int nx1 = mesh.inputs().nx1_block;
  int nx2 = mesh.inputs().nx2_block;

  Real outflow = 0.0;
  Kokkos::parallel_reduce("ComputeBoundaryOutflow",
    Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_active, 4, Kokkos::max(nx1, nx2)}),
    KOKKOS_LAMBDA(const int b, const int fi, const int t, Real& local_sum){
      if(n_level(b, fi) != static_cast<int>(NeighborLevel::PhysicalBoundary)) return;
      bool xface = (fi == (int)FaceDir::XM || fi == (int)FaceDir::XP);
      if(t >= (xface ? nx2 : nx1)) return;
      Real face_len = xface ? block_dx2(b) : block_dx1(b);
      Real sign = (fi == (int)FaceDir::XP || fi == (int)FaceDir::YP) ? +1.0 : -1.0; //outward normal
      local_sum += sign * flux(b, fi, t, k) * face_len;
    },
    outflow
  );
  return outflow;
}

//relative central density gradient max(|d rho/dx|, |d rho/dy|)/rho at cell (i, j), used by the AMR criteria
KOKKOS_INLINE_FUNCTION
Real rel_density_gradient(const View4D& data, int b, int i, int j){
  Real rho_ij = data(b, i, j, IDN);
  Real grad_x = Kokkos::abs(data(b, i + 1, j, IDN) - data(b, i - 1, j, IDN))/(2.0*rho_ij + 1e-12);
  Real grad_y = Kokkos::abs(data(b, i, j + 1, IDN) - data(b, i, j - 1, IDN))/(2.0*rho_ij + 1e-12);
  return Kokkos::max(grad_x, grad_y);
}

//AMR criteria (amr_criterion): one measure per cell, the same for refinement and derefinement
enum AmrCriterion : int { AMR_DENSITY = 0, AMR_PRESSURE = 1, AMR_VORTICITY = 2, AMR_CONTRAST = 3 };

KOKKOS_INLINE_FUNCTION
Real cell_pressure(const View4D& data, int b, int i, int j, Real gm1){
  const Real rho = data(b, i, j, IDN), mx = data(b, i, j, IM1), my = data(b, i, j, IM2);
  return gm1*(data(b, i, j, IEN) - 0.5*(mx*mx + my*my)/rho);
}

KOKKOS_INLINE_FUNCTION
Real refinement_measure(int crit, const View4D& data, int b, int i, int j, Real gm1, Real dx, Real dy,
                        const View3D& ref_rho, const View3D& ref_p){
  if(crit == AMR_PRESSURE){ //relative central pressure jump, like the density criterion
    const Real p = cell_pressure(data, b, i, j, gm1);
    const Real gx = Kokkos::abs(cell_pressure(data, b, i + 1, j, gm1) -
        cell_pressure(data, b, i - 1, j, gm1))/(2.0*p + 1e-12);
    const Real gy = Kokkos::abs(cell_pressure(data, b, i, j + 1, gm1) -
        cell_pressure(data, b, i, j - 1, gm1))/(2.0*p + 1e-12);
    return Kokkos::max(gx, gy);
  }
  if(crit == AMR_VORTICITY){ //|omega| dx / c_s: velocity change across a cell from rotation, in sound speeds
    auto u = [&](int ii, int jj){ return data(b, ii, jj, IM1)/data(b, ii, jj, IDN); };
    auto v = [&](int ii, int jj){ return data(b, ii, jj, IM2)/data(b, ii, jj, IDN); };
    const Real omega = (v(i + 1, j) - v(i - 1, j))/(2.0*dx) - (u(i, j + 1) - u(i, j - 1))/(2.0*dy);
    const Real cs = Kokkos::sqrt((gm1 + 1.0)*cell_pressure(data, b, i, j, gm1)/data(b, i, j, IDN));
    return Kokkos::abs(omega)*Kokkos::min(dx, dy)/cs;
  }
  if(crit == AMR_CONTRAST){ //deviation from the well-balanced reference equilibrium
    const Real rho = data(b, i, j, IDN);
    const Real pr = cell_pressure(data, b, i, j, gm1);
    return Kokkos::fmax(Kokkos::fabs(rho/ref_rho(b, i, j) - 1.0), Kokkos::fabs(pr/ref_p(b, i, j) - 1.0));
  }
  return rel_density_gradient(data, b, i, j);
}

int main(int argc, char* argv[]){
  int exit_code = 0; //not zero if run fails so scripts and CI can tell
  Kokkos::initialize(argc, argv); //GPU accel
  try{ //setup errors like bad params, invalid mesh end runs cleanly with exit code 1
    std::string param_file = (argc > 1) ? argv[1] : "params.txt"; //look for input file
    //reading and processing simulation parameters
    SimParams par = readParams(param_file);
    //unknown name: fails here, before any setup
    const ProblemEntry& problem = FindProblem(par.gas_profile); 

    MeshInputs inputs;
    inputs.domain = RegionSize{par.xmin, par.xmax, par.ymin, par.ymax, par.Nx, par.Ny};
    inputs.nx1_block = par.nx1_block;
    inputs.nx2_block = par.nx2_block;
    inputs.nghost = par.nghost;
    inputs.max_blocks = par.max_blocks;
    inputs.nvar = (int)NVAR + par.dual_energy + par.passive_scalars; //now include dual energy too if needed besides pas. scalars
    inputs.dual_energy = par.dual_energy == 1;
    inputs.refine_regions = par.refine_regions;

    GridBC bc;
    bc.left.type   = parseBC(par.bc_left);
    bc.right.type  = parseBC(par.bc_right);
    bc.bottom.type = parseBC(par.bc_bottom);
    bc.top.type    = parseBC(par.bc_top);
    validateBC(bc);
    setDirichletStates(bc, par);

    inputs.periodic_x1 = (bc.left.type == BCType::Periodic);
    inputs.periodic_x2 = (bc.bottom.type == BCType::Periodic);

    Mesh mesh(inputs);
    TimeIntegrator integrator(par.integrator, mesh.inputs()); //owns the face flux arrays
    DiffusionCoeffs diff; //viscosity and conduction
    diff.nu = par.viscosity_nu;
    diff.nu_bulk = par.viscosity_bulk;
    diff.chi = par.conduction_chi;
    diff.kappa = par.conduction_kappa;
    diff.kappa_n = par.conduction_n;
    diff.sat = par.conduction_sat;
    bool diffusion_limited = false; //which limit sets the time step (logged when it changes)
    //diffusion_integrator rkl2: diffusion (and a problem drag) by RKL2 substeps, Strang-split around the hydro step
    const bool sts = par.diffusion_integrator == "rkl2";
    SuperTimeStepper stepper(mesh.inputs(), par.sts_max_stages);
    WallFlags sts_walls;          //reflecting walls: no diffusive flux in the RKL2 substeps either
    Real dt_sts = 0.0;            //forward-Euler-safe step of the RKL2 operator, this step
    int sts_last_s = 0;           //logged when the stage count changes
    bool sts_capped = false;      //logged when sts_max_stages starts or stops limiting the step
    mesh.BuildTree();
    mesh.CreateMeshBlocks();
    mesh.SetupNeighbors();

    setupOutputDir(par.outdir);
    writeMetadata(par.outdir, par);
    std::ofstream gridfile = openGridFile(par.outdir, mesh);
    const bool extra_out = inputs.nvar > (int)NVAR;
    std::ofstream extrafile;
    if(extra_out) extrafile = openExtraFile(par.outdir);

    std::cout << "Active leaf blocks created: " << mesh.num_active_blocks() << "\n";
    //after the blocks exist the wall flags are per active block
    if(diff.active() && !sts) integrator.set_diffusion(diff, ReflectingWallFlags(mesh, bc));
    if(sts) sts_walls = ReflectingWallFlags(mesh, bc);


    //initial state + problem-specific extras for the time loop (src/pgen/)
    ProblemHooks hooks;
    problem.init(mesh, par, hooks);
    InitPassiveScalars(mesh, par);
    InitDualEnergy(mesh, par.gamma); //fill mesh with dual energy vals
    DualEnergy dual;
    dual.on = par.dual_energy == 1; //switch
    dual.eta1 = par.dual_eta1;      //shock detectors and all that
    dual.eta2 = par.dual_eta2;
    dual.shock = par.dual_shock;
    dual.select_energy = par.dual_select == "energy";
    integrator.set_dual_energy(dual);
    //split operators (cooling, RKL2, problem source terms): K follows their change of the thermal energy
    const DualWork dual_work = dual.on ? AllocateDualWork(mesh.inputs()) : DualWork();
    auto dual_before = [&](){ if(dual.on) DualBeforeOperator(mesh, par.gamma, dual, dual_work); };
    auto dual_after = [&](){ if(dual.on) DualAfterOperator(mesh, par.gamma, dual_work); };
    //the operators' view of the offset and e_used: none with eta1 = 0 (the plain code's arithmetic)
    const View3D dual_offset = (dual.on && dual.eta1 > 0.0) ? dual_work.offset : View3D();
    const View3D dual_eused = (dual.on && dual.eta1 > 0.0) ? dual_work.eused : View3D();

    //Lagrangian particle with two-way drag (src/particles/), split around everything else
    ParticleSystem particles(ReadParticleParams(par), par.gamma, dual.on, dual.eta1, dual.select_energy);
    particles.open_output(par.outdir);

    if(sts && !diff.active() && hooks.linear_drag <= 0.0)
      throw std::runtime_error("Parameter error: diffusion_integrator rkl2 needs viscosity, conduction or a problem drag");

    //well-balancing across static refinement levels (src/solver/reference.*):
    //the initial state is the reference equilibrium of every level,
    //and ghost exchanges run on the deviation from it
    ReferenceEquilibrium reference;
    const bool use_reference = par.well_balanced && (par.use_amr || !par.refine_regions.empty());

    if(use_reference) reference.capture(mesh, par.gamma);
    auto exchange_ghosts = [&](){
      if(use_reference){
        reference.to_deviation(mesh, par.gamma);
        ExchangeGhostZones(mesh);
        reference.from_deviation(mesh, par.gamma);
      }else{
        ExchangeGhostZones(mesh);
      }
    };

    //keys in the parameter file that nothing has read: almost always a typo
    for(const auto& key : par.store.unused())
      std::cerr << "Warning: parameter '" << key << "' is not used by this setup (typo?)\n";

    
    //external potential from the problem (src/solver/potential.*):
    //tabulated on the mesh, refilled after every regrid.
    //its source is part of L(U), well-balanced if requested
    
    const bool has_potential = static_cast<bool>(hooks.potential);
    const bool hydrostatic_walls = bc.left.type == BCType::Hydrostatic || bc.right.type == BCType::Hydrostatic ||
                                   bc.bottom.type == BCType::Hydrostatic || bc.top.type == BCType::Hydrostatic;
    if(par.well_balanced && !has_potential)
      throw std::runtime_error("Parameter error: well_balanced 1, but gas_profile '" + par.gas_profile +
                               "' defines no potential (hooks.potential)");
    if(hydrostatic_walls && !has_potential)
      throw std::runtime_error("Parameter error: Hydrostatic walls need a potential, but gas_profile '" +
                               par.gas_profile + "' defines none (hooks.potential)");

    PotentialField potential;
    if(has_potential){
      potential.fill(mesh, hooks.potential);
      integrator.set_potential(potential.view(), par.well_balanced, par.wb_eq);
      integrator.set_walls(HydrostaticWallFlags(mesh, bc));
    }


    auto apply_bcs = [&](){
      ApplyPhysicalBoundaryConditions(mesh, bc);
      if(hydrostatic_walls) ApplyHydrostaticGhosts(mesh, potential.view(), bc, par.gamma, par.wb_eq);
      if(hooks.boundaries) hooks.boundaries(mesh);
    };

    //capturing initial density profile
    mesh.CaptureInitialState();
    Real initial_mass = compute_total(mesh, 0);
    Real initial_energy = compute_total(mesh, 3);

    Real refine_grad_threshold = par.amr_refine_tol;     //refine if local density gradient is high
    Real derefine_grad_threshold = par.amr_derefine_tol; //derefine if local gradients are quiet

    //well balancing thru the reference equilibrium
    //during regrid the blocks are keeping well balancing with an error of delta x^2/L
    //whithout giving up the conserved vars
    //first: do we have references? if not then use 0 as reference
    View3D ref_rho = use_reference ? reference.rho() : View3D(), ref_p = use_reference ? reference.p() : View3D();
    const Real gm1 = par.gamma - 1.0; //just to make life easier
    //one criterion per run; default density_gradient, or contrast when the reference is active
    const std::string crit_name = !par.amr_criterion.empty() ? par.amr_criterion
                                                             : (use_reference ? "contrast" : "density_gradient");
    if(par.use_amr && crit_name == "contrast" && !use_reference)
      throw std::runtime_error("Parameter error: amr_criterion contrast needs well_balanced 1 "
                               "(it measures the deviation from the reference equilibrium)");
    if(par.use_amr && crit_name == "hook" && !hooks.refine)
      throw std::runtime_error("Parameter error: amr_criterion hook needs a problem that defines a refinement hook");
    const int crit = crit_name == "pressure_gradient" ? AMR_PRESSURE
                   : crit_name == "vorticity" ? AMR_VORTICITY
                   : crit_name == "contrast" ? AMR_CONTRAST : AMR_DENSITY;
    //the same measure decides both: refine if any cell is above amr_refine_tol,
    //derefine only if every cell is below amr_derefine_tol
    BlockCriterion measure_refine = [=](const MeshBlock& block, const View4D& data, const View3D&){

      const int b = block.slot_id;
      const Real dx = block.dx1(), dy = block.dx2();
      bool refine = false;
      Kokkos::parallel_reduce("AmrRefineCheck",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({block.is, block.js}, {block.ie + 1, block.je + 1}),
        KOKKOS_LAMBDA(int i, int j, bool& r){
          if(refinement_measure(crit, data, b, i, j, gm1, dx, dy, ref_rho, ref_p) > refine_grad_threshold) r = true;
        }, Kokkos::LOr<bool>(refine));
      return refine;
    };
    BlockCriterion measure_derefine = [=](const MeshBlock& block, const View4D& data, const View3D&){
      const int b = block.slot_id;
      const Real dx = block.dx1(), dy = block.dx2();
      bool quiet = true;
      Kokkos::parallel_reduce("AmrDerefineCheck",
        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({block.is, block.js}, {block.ie + 1, block.je + 1}),
        KOKKOS_LAMBDA(int i, int j, bool& q){
          if(refinement_measure(crit, data, b, i, j, gm1, dx, dy, ref_rho, ref_p)>=derefine_grad_threshold) q = false;
        }, Kokkos::LAnd<bool>(quiet));
      return quiet;
    };

    //amr_criterion hook: the problem decides from the block's region, level and the time of the check
    Real amr_time = par.t0;
    BlockCriterion hook_refine = [&hooks, &amr_time](const MeshBlock& block, const View4D&, const View3D&){
      return hooks.refine(block.block_size.x1min, block.block_size.x1max, block.block_size.x2min,
                          block.block_size.x2max, block.loc.level, amr_time) > 0;
    };
    BlockCriterion hook_derefine = [&hooks, &amr_time](const MeshBlock& block, const View4D&, const View3D&){
      return hooks.refine(block.block_size.x1min, block.block_size.x1max, block.block_size.x2min,
                          block.block_size.x2max, block.loc.level, amr_time) < 0;
    };
    const BlockCriterion amr_refine_crit = (crit_name == "hook") ? hook_refine : measure_refine;
    const BlockCriterion amr_derefine_crit = (crit_name == "hook") ? hook_derefine : measure_derefine;


    exchange_ghosts();
    apply_bcs();
    auto data_check = mesh.get_data_view();
    int n_act = mesh.num_active_blocks();
    int nx1_b = mesh.inputs().nx1_block;
    int nx2_b = mesh.inputs().nx2_block;
    int ng = mesh.inputs().nghost;
    Real gamma = par.gamma;

    int n_invalid = 0;
    Kokkos::parallel_reduce("CheckStates",
      Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_act, nx1_b + 2*ng, nx2_b + 2*ng}),
      KOKKOS_LAMBDA(int b, int i, int j, int& bad){
        Real rho = data_check(b, i, j, IDN);
        Real mom_u = data_check(b, i, j, IM1);
        Real mom_v = data_check(b, i, j, IM2);
        Real E = data_check(b, i, j, IEN);
        Real p = (gamma - 1.0)*(E - 0.5*(mom_u*mom_u + mom_v*mom_v)/(rho > 1e-12 ? rho : 1e-12));
        
        if (!(rho > 0.0) || !(p > 0.0)){
          //this will print the exact block slot and cell coordinates causing the failure!
          printf("INVALID STATE at block %d, cell (%d,%d): rho=%f, p=%f\n", b, i, j, rho, p);
          bad += 1;
        }
      }, n_invalid
    );
    if(n_invalid > 0){
      throw std::runtime_error("initial state has " + std::to_string(n_invalid) +
                               " cells (ghost cells included) with rho <= 0 or p <= 0: "
                               "check the initial condition and the boundary states");
    }
    Kokkos::fence();

    Real t0 = par.t0;
    Real tf = par.tf;
    Real Nt = par.Nt;
    Real dt = (tf - t0)/Nt;

    //CFL check
    Real cfl = compute_cfl_dt(mesh, par.gamma, par.cfl, dual);
    if (dt > cfl) {
      std::cout << "Warning: Initial dt=" << dt << " exceeds CFL limit=" << cfl << "\n";
      std::cout << "Forcing dt to safe CFL limit for step 1...\n";
      dt = cfl; //automatically capping it so step 1 doesn't blow up!
    }

    Real t = t0;
    int n = 0;

    //TODO: REVISIT: blocks holding the particle refine to amr_max_level and never derefine, on top of the
    //run's own criterion (a constraint, not a criterion, so one amr_criterion per run still holds)
    BlockCriterion run_refine_crit = [&](const MeshBlock& block, const View4D& d, const View3D& r){
      return particles.in_block(block, dt, par.amr_interval) || amr_refine_crit(block, d, r);
    };
    BlockCriterion run_derefine_crit = [&](const MeshBlock& block, const View4D& d, const View3D& r){
      return !particles.in_block(block, dt, par.amr_interval) && amr_derefine_crit(block, d, r);
    };

    Real t_save = (tf - t0)/par.n_frames; 
    Real t_next_save = t0;

    //progressbar
    int lastpercentshown = -1;
    auto draw_progress = [&](Real t_now, bool force){
      int barwidth = 40;
      Real progress = (tf > par.t0) ? (t_now - par.t0)/(tf - par.t0) : 1.0;
      if (progress > 1.0) progress = 1.0;
      int percent = (int)(progress*100.0);
      if (!force && percent == lastpercentshown) return;
      lastpercentshown = percent;
      int filled = (int)(progress * barwidth);
      std::cout << "\r[" << std::string(filled, '#') << std::string(barwidth - filled, '-') << "] "
                << std::setw(3) << percent << "%  t=" << std::fixed << std::setprecision(3) << t_now
                << "  step " << n << std::flush;
    };

    //runtime measurement
    auto start_time = std::chrono::high_resolution_clock::now();
    Real cumulative_mass_loss = 0.0;
    Real cumulative_energy_loss = 0.0;

    //optically thin cooling from the problem's hook, exact (Townsend)
    //Strang halves around the hydro step, history gets Q_rad,
    //the exact loss of the previous step averaged over it
    ExactCooling cooling(hooks.cooling);
    double cumulative_radiated = 0.0;
    Real cool_removed_step = 0.0, cool_dt_step = 0.0;
    if(cooling.active()){
      HistoryHook inner = hooks.history;
      hooks.history = [inner, &cool_removed_step, &cool_dt_step](Mesh& m, Real g){
        std::vector<HistoryTerm> terms = inner ? inner(m, g) : std::vector<HistoryTerm>{};
        const Real rate = (cool_dt_step > 0.0) ? cool_removed_step/cool_dt_step : 0.0;
        terms.push_back({"Q_rad", rate, 0, true});
        return terms;
      };
    }

    try{
      //history.hst (hist_interval): integrals every step, a line every hist_interval steps
      HistoryRecorder history(par.outdir, par.hist_interval, par.gamma,
                              par.viscosity_nu, par.viscosity_bulk, hooks.history);
      while(t < tf){
        if(use_reference && par.wb_reference_reset >= 0.0 && !reference.was_reset() && t >= par.wb_reference_reset){
          reference.reset(mesh, par.gamma, potential.view(), par.wb_eq);
          std::cout << "\nwell_balanced: reference equilibrium re-captured at t = " << t << "\n";
          if(par.wb_reference_check)
            std::cout << "wb_reference_check: max relative deviation of the reset ghost cells from the closure = "
                      << reference.check_reset_ghosts(mesh, potential.view(), par.wb_eq) << "\n";
        }
        //AMR part
        if(par.use_amr && n%par.amr_interval == 0){
          std::vector<std::unique_ptr<MeshBlock>> old_blocks;
          for(auto& b : mesh.blocks()) old_blocks.push_back(std::make_unique<MeshBlock>(*b));
          
          View4D old_data("old_data", inputs.max_blocks, nx1_b + 2*ng, nx2_b + 2*ng, inputs.nvar);
          Kokkos::deep_copy(old_data, mesh.get_data_view());

          //run Tree Refinement & Derefinement
          if(use_reference) reference.begin_regrid(mesh, potential.view()); //regrid with wb
          //either contrast based refinement if wb or the simple gradient refinement otherwise
          amr_time = t;
          mesh.UpdateDynamicMesh(run_refine_crit, run_derefine_crit,
                                 par.amr_max_level, derefine_grad_threshold);


          //(UpdateDynamicMesh already rebuilt the active block slots and neighbor maps)
          if(has_potential){ //here we have a new block layout -> tabulate potential again
            potential.fill(mesh, hooks.potential);
            integrator.set_potential(potential.view(), par.well_balanced, par.wb_eq);
            integrator.set_walls(HydrostaticWallFlags(mesh, bc));
          }

          //map old states to new blocks (Direct, Prolongation, Restriction)
          mesh.TransferSolution(old_blocks, old_data);
          if(diff.active() && !sts) integrator.set_diffusion(diff, ReflectingWallFlags(mesh, bc)); //blocks changed
          if(sts) sts_walls = ReflectingWallFlags(mesh, bc);                                       //need to reapply

          //map initial to new blocks ~> end regrid and compare new state to initial
          auto initial_into_next = [&](){
            mesh.swap_data_views();
            ProblemHooks scratch_hooks;
            problem.init(mesh, par, scratch_hooks);
            mesh.swap_data_views();
          };
          if(use_reference){
            reference.end_regrid(mesh, par.gamma, potential.view(), par.wb_eq, initial_into_next);
            reference.prolong_on_reference(mesh, par.gamma, old_data); //refined blocks: balanced and conservative
            if(par.wb_reference_check && !reference.was_reset())
              std::cout << "\nwb_reference_check: max relative difference reference vs initial condition = "
                        << reference.compare_with_initial(mesh, par.gamma, initial_into_next) << "\n";
          }


          //populating ghost zones and boundaries for the new mesh layout immediately!!!
          //OTHERWISE UNSTABLE, DO NOT REMOVE
          exchange_ghosts();
          apply_bcs();
        }

        //history sample: after any regrid and its ghost exchange, the state writeFrame saves
        if(history.active()) history.record(mesh, t, n%history.interval() == 0);
        particles.record(mesh, t, n);

        //CFL every step (also right after regridding!!! OTHERWISE UNSTABLE, DO NOT REMOVE)
        Real dt_cfl = compute_cfl_dt(mesh, par.gamma, par.cfl, dual);
        if(!std::isfinite(dt_cfl) || dt_cfl <= 0.0) //a blown-up state would otherwise loop forever
          throw std::runtime_error("invalid time step dt = " + std::to_string(dt_cfl) +
                                  " at t = " + std::to_string(t) +
                                  ": the solution contains non-physical values (NaN, rho <= 0 or p <= 0)");
        if(sts){ //RKL2: the step stays CFL-limited unless the stage cap sts_max_stages would be exceeded
          dual_before(); //the stability limit with the temperature the operator will see
          dt_sts = StsTimeStep(mesh, par.gamma, diff, hooks.linear_drag, par.cfl_diff, dual_offset);
          const Real dt_max = stepper.MaxStep(dt_sts);
          if((dt_max < dt_cfl) != sts_capped){
            sts_capped = dt_max < dt_cfl;
            if(sts_capped) std::cout << "\nrkl2: time step limited by sts_max_stages = " << par.sts_max_stages
                                     << " at t = " << t << " (dt = " << dt_max << ", dt_cfl = " << dt_cfl << ")\n";
          }
          dt_cfl = std::min(dt_cfl, dt_max);
        }
        if(diff.active() && !sts){ //explicit diffusion: its own stability limit, the smaller step wins
                                   //the diffusive cfl is needed for stability, DO NOT TOUCH
          const Real dt_diff = DiffusiveTimeStep(mesh, par.gamma, diff, par.cfl_diff);
          if((dt_diff < dt_cfl) != diffusion_limited || n == 0){
            diffusion_limited = dt_diff < dt_cfl;
            std::cout << "\ntime step now limited by " << (diffusion_limited ? "diffusion" : "the CFL condition")
                      << " at t = " << t << " (dt_cfl = " << dt_cfl << ", dt_diff = " << dt_diff << ")\n";
          }
          dt_cfl = std::min(dt_cfl, dt_diff);
        }
        dt_cfl = std::min(dt_cfl, particles.time_step(mesh)); //the particle crosses at most particle_cfl cells
        dt = std::min(dt_cfl, tf - t);

        draw_progress(t, n == 0);

        if(t >= t_next_save){
          writeFrame(gridfile, mesh, t);
          if(extra_out) writeExtraFrame(extrafile, mesh, t);
          particles.write_frame(t);
          gridfile.flush();
          t_next_save += t_save;
        }

        //this one, 170 degrees 40 minutes
        if(hooks.begin_step) hooks.begin_step(mesh, dt);
        //one RKL2 substep of length tau (Strang: half before and half after the hydro step)
        auto sts_half = [&](Real tau){
          dual_before();
          const int s = stepper.Step(mesh, tau, dt_sts, par.gamma, diff, hooks.linear_drag, sts_walls,
                                     [&](){ exchange_ghosts(); apply_bcs(); }, dual_offset);
          if(dual.on){
            dual_after();
            exchange_ghosts();
            apply_bcs();
          }
          if(s != sts_last_s){
            sts_last_s = s;
            std::ostringstream msg;
            msg << std::setprecision(17) << "\nrkl2: s = " << s 
                << " stages per half step (ratio " << tau/dt_sts << ")\n";
            std::cout << msg.str();
          }
          //the register holds the substep's effective diffusive flux: boundary outflow of the substep
          cumulative_mass_loss   += compute_boundary_outflow(mesh, 0)*tau;
          cumulative_energy_loss += compute_boundary_outflow(mesh, 3)*tau;
        };
        //one exact cooling substep of length tau, then ghost cells again
        auto cool_half = [&](Real tau){
          dual_before();
          const Real e = cooling.Step(mesh, par.gamma, tau, dual_eused);
          if(dual.on && dual.eta1 <= 0.0) dual_after(); //with e_used the cooling updates rho K itself
          cool_removed_step += e;
          cumulative_radiated += e;
          exchange_ghosts();
          apply_bcs();
        };
        //particle half kick + back-reaction (the first one also drifts), its heat updates rho K
        auto particle_half = [&](bool first){
          dual_before();
          if(first) particles.first_half(mesh, dt, hooks.potential);
          else particles.second_half(mesh, dt, hooks.potential);
          dual_after();
          exchange_ghosts();
          apply_bcs();
        };
        if(particles.active()) particle_half(true);
        if(cooling.active()){
          cool_removed_step = 0.0;
          cool_dt_step = dt;
          cool_half(0.5*dt);
        }
        if(sts) sts_half(0.5*dt);
        integrator.step(mesh, dt, gamma, par.recon, hooks.smooth_sources,
                        [&](){ exchange_ghosts(), apply_bcs(); }); //between stages
        //you work hard, you recover harder
        ApplyReflux(mesh, dt);
        if(hooks.source_terms){
          dual_before();
          hooks.source_terms(mesh, dt);
          dual_after();
        }
        exchange_ghosts();
        apply_bcs();
        if(dual.on){ //reset K from E where E is reliable (needs the neighbours, then fresh ghosts)
          DualEnergySync(mesh, par.gamma, dual);
          exchange_ghosts();
          apply_bcs();
        }

        //flux_view still holds this step's face fluxes (reflux and ghost exchange don't touch it)
        cumulative_mass_loss   += compute_boundary_outflow(mesh, 0) * dt;
        cumulative_energy_loss += compute_boundary_outflow(mesh, 3) * dt;
        if(sts) sts_half(0.5*dt);
        if(cooling.active()) cool_half(0.5*dt);
        if(particles.active()) particle_half(false);

        n += 1;
        t += dt;
      }

      if(history.active()) history.record(mesh, t, true); //final state hst sample
      particles.record(mesh, t, n, true);
      writeFrame(gridfile, mesh, t);
      if(extra_out) writeExtraFrame(extrafile, mesh, t);
      particles.write_frame(t);
      gridfile.flush();
      draw_progress(tf, true);

      //runtime measurement
      auto end_time = std::chrono::high_resolution_clock::now();
      std::chrono::duration<Real> elapsed = end_time - start_time;

      std::cout << "\nSimulation completed in " << n << " steps!\n";
      std::cout << "Output saved to " << par.outdir << "/grid.bin\n";

      Real final_mass = compute_total(mesh, 0);
      Real final_energy = compute_total(mesh, 3);
      
      Real delta_mass_domain = std::abs(initial_mass - final_mass);
      Real delta_energy_domain = std::abs(initial_energy - final_energy);

      Real expected_mass = initial_mass - cumulative_mass_loss;
      Real expected_energy = initial_energy - cumulative_energy_loss - cumulative_radiated;


      std::cout << std::scientific << std::setprecision(12);
      std::cout << "  Initial Mass M(t=0)      = " << initial_mass << "\n";
      std::cout << "  Final Mass M(t=tf)       = " << final_mass << "\n";
      std::cout << "  Domain Drop |M0 - Mf|    = " << delta_mass_domain << "\n";
      std::cout << "  Net Boundary Loss (Flux) = " << std::abs(cumulative_mass_loss) << "\n";
      std::cout << "  Mass Discrepancy         = " << std::abs(final_mass - expected_mass) << "\n\n";

      std::cout << "  Initial Energy E(t=0)    = " << initial_energy << "\n";
      std::cout << "  Final Energy E(t=tf)     = " << final_energy << "\n";
      std::cout << "  Domain Drop |E0 - Ef|    = " << delta_energy_domain << "\n";
      std::cout << "  Net Boundary Loss (Flux) = " << std::abs(cumulative_energy_loss) << "\n";
      if(cooling.active())
        std::cout << "  Radiated (cooling)       = " << cumulative_radiated << "\n";
      std::cout << "  Energy Discrepancy       = " << std::abs(final_energy - expected_energy) << "\n";
      particles.report(std::cout);
      std::cout << "RUNTIME: " << elapsed.count() << " seconds.\n";
    }catch(const std::exception& e){
      std::cerr << "\n[ERROR] Exception caught in simulation loop: " << e.what() << "\n";
      exit_code = 1;
    }
  }catch(const std::exception& e){
    std::cerr << "\n[ERROR] " << e.what() << "\n";
    exit_code = 1;
  }
  Kokkos::finalize();

  return exit_code;
}
