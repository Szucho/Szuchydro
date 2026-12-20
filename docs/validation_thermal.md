# Thermal validation report

Szuchydro thermal test group: viscosity, diffusion, conduction, Kolmogorov flow, history output, RKL2 super-time-stepping, exact cooling, passive scalars and dual energy. Each check compares a numerical result with an exact or reference solution, or with a conservation law, and records the measured value and the limit it must meet. The figures are drawn from the same run outputs, and each figure's own scalar is compared with the test value (see the consistency table).

Regenerate with:

```
python3 scripts/validation_report.py --group thermal --workdir validation_runs --out docs/validation_thermal.md --figdir docs/figures/validation
```

## Governing relations

$$ u_x(y,t) = u_0\, e^{-\nu k^2 t}\,\sin(k y) \tag{1} $$

$$ \delta s \propto e^{-\chi k^2 t}, \qquad \chi = \kappa/(\rho c_p) \tag{2} $$

$$ \mathbf{q}_{\rm S} = -\kappa(T)\nabla T, \qquad \kappa(T) = \kappa_0 T^{n}, \quad n = \tfrac{5}{2} \tag{3} $$

$$ |q| = \frac{|q_{\rm S}|\, q_{\rm sat}}{q_{\rm sat} + |q_{\rm S}|}, \qquad q_{\rm sat} = 6\,\rho\, T^{3/2} \tag{4} $$

$$ \frac{dT}{dt} = -(\gamma - 1)\,\rho\,\Lambda(T) \tag{5} $$

$$ u(y,t) = U\bigl[1 - e^{-(\nu k^2 + \alpha)t}\bigr]\sin(k y), \qquad U = \frac{F}{\nu k^2 + \alpha} \tag{6} $$

$$ \frac{s^2 + s - 2}{4} \ge r, \qquad r = \frac{\Delta t}{\Delta t_{\rm diff}} \tag{7} $$

$$ p_K = (\rho K)\,\rho^{\gamma - 1}, \qquad p_E = (\gamma - 1)\left(E - \tfrac{1}{2}\rho v^2\right) \tag{8} $$

## Summary

| sub-group | tests | checks | passed |
|---|---|---|---|
| viscosity | 6 | 37 | 37 |
| diffusion | 12 | 103 | 103 |
| conduction | 18 | 121 | 121 |
| kolmogorov | 10 | 60 | 60 |
| history | 7 | 64 | 64 |
| sts | 18 | 125 | 125 |
| cooling | 7 | 29 | 29 |
| scalars | 5 | 17 | 17 |
| dual | 16 | 55 | 55 |
| invalid | 8 | 58 | 58 |
| **total** | 107 | 669 | 669 |

## Viscosity

Viscosity (nu, nu_b): a shear wave decays at the rate of Equation (1), and the measured rate must match it at second order in the grid spacing (N = 16, 32, 64). The diagonal-mode check subtracts the inviscid run, which carries the scheme's own numerical damping.

![F1: F1_decay](figures/validation/F1_decay.png)

![F2: F2_convergence](figures/validation/F2_convergence.png)

Tests: 6, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| visc_shear_decay | exit code | 0 | = 0 | yes |
| visc_shear_decay | no INVALID/ERROR in log | 0 | = 0 | yes |
| visc_shear_decay | no unused-parameter warnings | 0 | = 0 | yes |
| visc_shear_decay | snapshots written | 3 | >= 2 | yes |
| visc_shear_decay | all values finite | 1 | = 1 | yes |
| visc_shear_decay | min density | 1 | > 0 | yes |
| visc_shear_decay | min pressure | 1 | > 0 | yes |
| visc_shear_decay | shear decay rate vs exp(-nu k^2 t) | 0.000803 | < 0.005 (relative) | yes |
| visc_shear_walls | exit code | 0 | = 0 | yes |
| visc_shear_walls | no INVALID/ERROR in log | 0 | = 0 | yes |
| visc_shear_walls | no unused-parameter warnings | 0 | = 0 | yes |
| visc_shear_walls | snapshots written | 3 | >= 2 | yes |
| visc_shear_walls | all values finite | 1 | = 1 | yes |
| visc_shear_walls | min density | 1 | > 0 | yes |
| visc_shear_walls | min pressure | 1 | > 0 | yes |
| visc_shear_walls | shear decay rate vs exp(-nu k^2 t) | 0.000803 | < 0.005 (relative) | yes |
| visc_convergence | convergence order of the diffusive decay rate | 2.03 | >= 1.8 | yes |
| visc_convergence | diffusive decay rate at N = 64 vs exact | 0.00197 | < 5e-3 (relative) | yes |
| visc_integrators | shear decay rate vs exp(-nu k^2 t) (euler) | 3e-05 | < 5e-3 (relative) | yes |
| visc_integrators | shear decay rate vs exp(-nu k^2 t) (rk2) | 0.000803 | < 5e-3 (relative) | yes |
| visc_dt_limited | exit code | 0 | = 0 | yes |
| visc_dt_limited | no INVALID/ERROR in log | 0 | = 0 | yes |
| visc_dt_limited | no unused-parameter warnings | 0 | = 0 | yes |
| visc_dt_limited | snapshots written | 3 | >= 2 | yes |
| visc_dt_limited | all values finite | 1 | = 1 | yes |
| visc_dt_limited | min density | 1 | > 0 | yes |
| visc_dt_limited | min pressure | 1 | > 0 | yes |
| visc_dt_limited | shear decay rate vs exp(-nu k^2 t) | 0.000803 | < 0.01 (relative) | yes |
| visc_dt_limited | log reports the diffusive time-step limit | 1 | = 1 | yes |
| visc_heating | exit code | 0 | = 0 | yes |
| visc_heating | no INVALID/ERROR in log | 0 | = 0 | yes |
| visc_heating | no unused-parameter warnings | 0 | = 0 | yes |
| visc_heating | snapshots written | 3 | >= 2 | yes |
| visc_heating | all values finite | 1 | = 1 | yes |
| visc_heating | min density | 1 | > 0 | yes |
| visc_heating | min pressure | 1 | > 0 | yes |
| visc_heating | viscous heating pattern: measured / predicted cos(2ky) amplitude | 0.935 | in (0.8, 1.2) | yes |

## Diffusion

Diffusion with well-balancing: a hydrostatic atmosphere with viscosity and conduction must stay at rest to round-off, on uniform, refined (SMR) and adaptive (AMR) grids, with the explicit integrator and with RKL2 [Meyer2014].

![F7: F7_wellbalance_diffusion](figures/validation/F7_wellbalance_diffusion.png)

Tests: 12, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| diffusion_sound_damping | damping from viscosity_nu vs linear theory | 0.00269 | < 2e-2 (relative) | yes |
| diffusion_sound_damping | damping from viscosity_bulk vs linear theory | 0.0023 | < 2e-2 (relative) | yes |
| diffusion_sound_damping | damping from conduction_chi vs linear theory | 0.00888 | < 2e-2 (relative) | yes |
| diffusion_conservation | exit code | 0 | = 0 | yes |
| diffusion_conservation | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_conservation | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_conservation | snapshots written | 2 | >= 2 | yes |
| diffusion_conservation | all values finite | 1 | = 1 | yes |
| diffusion_conservation | min density | 0.494 | > 0 | yes |
| diffusion_conservation | min pressure | 0.383 | > 0 | yes |
| diffusion_conservation | mass conservation \|dQ\|/Q | 2.22e-16 | < 1e-12 | yes |
| diffusion_conservation | energy conservation \|dQ\|/Q | 4.44e-16 | < 1e-12 | yes |
| diffusion_conservation | x-momentum conservation | 1.22e-16 | < 1e-12 (relative) | yes |
| diffusion_conservation | y-momentum conservation | 3.67e-16 | < 1e-12 (relative) | yes |
| diffusion_conservation | kinetic-energy loss with diffusion minus without | 0.0368 | > 1e-2 | yes |
| diffusion_smr | exit code | 0 | = 0 | yes |
| diffusion_smr | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_smr | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_smr | snapshots written | 3 | >= 2 | yes |
| diffusion_smr | all values finite | 1 | = 1 | yes |
| diffusion_smr | min density | 1 | > 0 | yes |
| diffusion_smr | min pressure | 1 | > 0 | yes |
| diffusion_smr | mass conservation \|dQ\|/Q | 1.11e-16 | < 1e-12 | yes |
| diffusion_smr | energy conservation \|dQ\|/Q | 6.66e-16 | < 1e-12 | yes |
| diffusion_smr | x-momentum conservation | 5.5e-19 | < 1e-12 (relative) | yes |
| diffusion_smr | y-momentum conservation | 1.3e-22 | < 1e-12 (relative) | yes |
| diffusion_smr | shear decay rate with a refined band | 0.00732 | < 1e-2 (relative) | yes |
| diffusion_smr | refined blocks present (max level) | 1 | >= 1 | yes |
| diffusion_wb_rest | exit code | 0 | = 0 | yes |
| diffusion_wb_rest | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_rest | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_rest | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_rest | all values finite | 1 | = 1 | yes |
| diffusion_wb_rest | min density | 0.0189 | > 0 | yes |
| diffusion_wb_rest | min pressure | 0.0189 | > 0 | yes |
| diffusion_wb_rest | max \|v\|/cs | 2.33e-15 | < 1e-12 | yes |
| diffusion_wb_rest | max \|rho/rho0 - 1\| | 0 | < 1e-12 | yes |
| diffusion_wb_rest | mass change | 0 | < 1e-12 | yes |
| diffusion_wb_tjump | exit code | 0 | = 0 | yes |
| diffusion_wb_tjump | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_tjump | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_tjump | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_tjump | all values finite | 1 | = 1 | yes |
| diffusion_wb_tjump | min density | 0.0117 | > 0 | yes |
| diffusion_wb_tjump | min pressure | 0.117 | > 0 | yes |
| diffusion_wb_tjump | max \|v\|/cs | 5.32e-15 | < 1e-12 | yes |
| diffusion_wb_tjump | max \|rho/rho0 - 1\| | 1.55e-15 | < 1e-12 | yes |
| diffusion_wb_tjump | mass change | 0 | < 1e-12 | yes |
| diffusion_wb_tjump_cond | exit code | 0 | = 0 | yes |
| diffusion_wb_tjump_cond | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_tjump_cond | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_tjump_cond | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_tjump_cond | all values finite | 1 | = 1 | yes |
| diffusion_wb_tjump_cond | min density | 0.0117 | > 0 | yes |
| diffusion_wb_tjump_cond | min pressure | 0.117 | > 0 | yes |
| diffusion_wb_tjump_cond | heat flows at the jump: max \|dT/T\| | 0.132 | > 1e-4 | yes |
| diffusion_wb_tjump_cond | mass conservation \|dM\|/M | 2.22e-16 | < 1e-12 | yes |
| diffusion_wb_tjump_cond | far from the jump (\|y - y_jump\| > 1.3): max \|v\|/cs | 3.6e-16 | < 1e-12 | yes |
| diffusion_wb_pointmass_iso | exit code | 0 | = 0 | yes |
| diffusion_wb_pointmass_iso | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_pointmass_iso | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_pointmass_iso | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_pointmass_iso | all values finite | 1 | = 1 | yes |
| diffusion_wb_pointmass_iso | min density | 0.051 | > 0 | yes |
| diffusion_wb_pointmass_iso | min pressure | 0.051 | > 0 | yes |
| diffusion_wb_pointmass_iso | max \|v\|/cs | 8.83e-16 | < 1e-12 | yes |
| diffusion_wb_pointmass_iso | max \|rho/rho0 - 1\| | 1.11e-15 | < 1e-12 | yes |
| diffusion_wb_pointmass_iso | mass change | 2.22e-16 | < 1e-12 | yes |
| diffusion_wb_pointmass_poly | exit code | 0 | = 0 | yes |
| diffusion_wb_pointmass_poly | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_pointmass_poly | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_pointmass_poly | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_pointmass_poly | all values finite | 1 | = 1 | yes |
| diffusion_wb_pointmass_poly | min density | 0.00866 | > 0 | yes |
| diffusion_wb_pointmass_poly | min pressure | 0.0013 | > 0 | yes |
| diffusion_wb_pointmass_poly | max \|v\|/cs | 4.1e-15 | < 1e-12 | yes |
| diffusion_wb_pointmass_poly | max \|rho/rho0 - 1\| | 7.99e-15 | < 1e-12 | yes |
| diffusion_wb_pointmass_poly | mass change | 0 | < 1e-12 | yes |
| diffusion_wb_smr | exit code | 0 | = 0 | yes |
| diffusion_wb_smr | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_smr | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_smr | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_smr | all values finite | 1 | = 1 | yes |
| diffusion_wb_smr | min density | 0.0186 | > 0 | yes |
| diffusion_wb_smr | min pressure | 0.0186 | > 0 | yes |
| diffusion_wb_smr | max \|v\|/cs | 1.75e-15 | < 1e-12 | yes |
| diffusion_wb_smr | max \|rho/rho0 - 1\| | 0 | < 1e-12 | yes |
| diffusion_wb_smr | mass change | 0 | < 1e-12 | yes |
| diffusion_wb_amr | exit code | 0 | = 0 | yes |
| diffusion_wb_amr | no INVALID/ERROR in log | 0 | = 0 | yes |
| diffusion_wb_amr | no unused-parameter warnings | 0 | = 0 | yes |
| diffusion_wb_amr | snapshots written | 3 | >= 2 | yes |
| diffusion_wb_amr | all values finite | 1 | = 1 | yes |
| diffusion_wb_amr | min density | 0.0186 | > 0 | yes |
| diffusion_wb_amr | min pressure | 0.0186 | > 0 | yes |
| diffusion_wb_amr | nothing refined at rest (max level, all snapshots) | 0 | = 0 | yes |
| diffusion_wb_amr | max \|v\|/cs | 1.6e-15 | < 1e-12 | yes |
| diffusion_wb_amr | max \|rho/rho0 - 1\| | 9.99e-16 | < 1e-12 | yes |
| diffusion_wb_amr | mass change | 0 | < 1e-12 | yes |
| diffusion_wb_pulse | far field with nu: max \|v\|/cs for r > 1.7 | 9.94e-16 | < 1e-12 | yes |
| diffusion_wb_pulse | wave with nu / without | 0.728 | < 1 | yes |
| diffusion_wb_integrators | max \|v\|/cs (euler) | 2.33e-15 | < 1e-12 | yes |
| diffusion_wb_integrators | max \|v\|/cs (rk2) | 2.33e-15 | < 1e-12 | yes |

## Conduction

Conduction: entropy modes decay at the rate of Equation (2). Steady conduction with a power-law coefficient kappa T^n, n = 2.5 (Equation (3); the Spitzer dependence [Spitzer1962]), is compared with the exact solution of the steady ODE. The saturated flux (Equation (4)) limits the conductive flux [Cowie1977]; the implementation follows [Brueggen2023], and the saturated profile is checked against a shooting solution.

![F3: F3_steady_conduction](figures/validation/F3_steady_conduction.png)

Tests: 18, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| cond_entropy_mode | exit code | 0 | = 0 | yes |
| cond_entropy_mode | no INVALID/ERROR in log | 0 | = 0 | yes |
| cond_entropy_mode | no unused-parameter warnings | 0 | = 0 | yes |
| cond_entropy_mode | snapshots written | 3 | >= 2 | yes |
| cond_entropy_mode | all values finite | 1 | = 1 | yes |
| cond_entropy_mode | min density | 1 | > 0 | yes |
| cond_entropy_mode | min pressure | 1 | > 0 | yes |
| cond_entropy_mode | entropy-mode decay rate vs exp(-chi k^2 t) | 0.0013 | < 5e-3 (relative) | yes |
| cond_walls | exit code | 0 | = 0 | yes |
| cond_walls | no INVALID/ERROR in log | 0 | = 0 | yes |
| cond_walls | no unused-parameter warnings | 0 | = 0 | yes |
| cond_walls | snapshots written | 3 | >= 2 | yes |
| cond_walls | all values finite | 1 | = 1 | yes |
| cond_walls | min density | 1 | > 0 | yes |
| cond_walls | min pressure | 1 | > 0 | yes |
| cond_walls | entropy-mode decay rate vs exp(-chi k^2 t) | 0.0013 | < 5e-3 (relative) | yes |
| cond_walls | total energy conserved (insulating walls) | 2.22e-16 | < 1e-12 | yes |
| cond_convergence | convergence order of the diffusive decay rate | 1.98 | >= 1.8 | yes |
| cond_convergence | diffusive decay rate at N = 64 vs exact | 0.000583 | < 5e-3 (relative) | yes |
| cond_pl_steady | steady T vs exact (T^(n + 1) linear), Ny = 64 | 2.27e-05 | < 1e-3 | yes |
| cond_pl_steady | steady state at rest, max \|v\|/cs (Ny = 64) | 2.33e-05 | < 1e-4 | yes |
| cond_pl_steady | order of convergence (Ny 64 -> 128) | 2.03 | >= 1.8 | yes |
| cond_pl_mode | entropy-mode rate vs kappa T0^n k^2/(rho0 c_p), T0 = 1 | 0.000316 | < 5e-3 (relative) | yes |
| cond_pl_mode | entropy-mode rate vs kappa T0^n k^2/(rho0 c_p), T0 = 2 | 0.00273 | < 5e-3 (relative) | yes |
| cond_pl_mode | rate ratio T0 = 2 / T0 = 1 vs 2^(n + 1) | 0.00242 | < 5e-3 (relative) | yes |
| cond_kappa_vs_chi | decay rate kappa (n = 0) / chi = kappa/(rho c_p) - 1 (amplitude 1e-8) | 1.6e-08 | < 1e-6 | yes |
| cond_pl_hotspot | exit code | 0 | = 0 | yes |
| cond_pl_hotspot | no INVALID/ERROR in log | 0 | = 0 | yes |
| cond_pl_hotspot | no unused-parameter warnings | 0 | = 0 | yes |
| cond_pl_hotspot | snapshots written | 3 | >= 2 | yes |
| cond_pl_hotspot | all values finite | 1 | = 1 | yes |
| cond_pl_hotspot | min density | 0.0247 | > 0 | yes |
| cond_pl_hotspot | min pressure | 0.85 | > 0 | yes |
| cond_pl_hotspot | max T never above the initial max (maximum principle) | 0 | < 1e-3 (relative) | yes |
| cond_pl_hotspot | min T never below the initial min | 0 | < 1e-9 (relative) | yes |
| cond_pl_hotspot | conduction cools the spot: max T(end)/max T(0) | 0.443 | < 0.9 | yes |
| cond_pl_rkl2 | T rkl2 vs explicit (relative to max T) | 0.000537 | < 1e-3 | yes |
| cond_pl_rkl2 | stage-count lines logged (1 to RKL2 substeps) | 7 | 1 to 60 | yes |
| cond_pl_rkl2 | stage counts not matching (s^2 + s - 2)/4 >= ratio | 0 | = 0 | yes |
| cond_pl_rkl2 | RKL2 stages used (max) | 8 | > 2 | yes |
| cond_pl_conservation | mass \|dM\|/M (SMR explicit) | 6.66e-16 | < 1e-12 | yes |
| cond_pl_conservation | energy \|dE\|/E (SMR explicit) | 1.11e-15 | < 1e-12 | yes |
| cond_pl_conservation | refined blocks present (SMR explicit) | 1 | >= 1 | yes |
| cond_pl_conservation | mass \|dM\|/M (rkl2) | 1.33e-15 | < 1e-12 | yes |
| cond_pl_conservation | energy \|dE\|/E (rkl2) | 0 | < 1e-12 | yes |
| cond_pl_conservation | refined blocks present (rkl2) | 1 | >= 1 | yes |
| cond_pl_conservation | mass \|dM\|/M (1 density_gradient) | 6.66e-16 | < 1e-12 | yes |
| cond_pl_conservation | energy \|dE\|/E (1 density_gradient) | 1.11e-15 | < 1e-12 | yes |
| cond_pl_conservation | refined blocks present (1 density_gradient) | 1 | >= 1 | yes |
| cond_pl_conservation | mass \|dM\|/M (density_gradient rkl2) | 1.33e-15 | < 1e-12 | yes |
| cond_pl_conservation | energy \|dE\|/E (density_gradient rkl2) | 0 | < 1e-12 | yes |
| cond_pl_conservation | refined blocks present (density_gradient rkl2) | 1 | >= 1 | yes |
| cond_pl_wb | cond_pl_wb: max \|v\|/cs | 2.45e-15 | < 1e-12 | yes |
| cond_pl_wb | diffusion_wb_smr: max \|v\|/cs | 1.75e-15 | < 1e-12 | yes |
| cond_pl_wb | diffusion_wb_amr: max \|v\|/cs | 1.75e-15 | < 1e-12 | yes |
| cond_pl_wb | rkl2: max \|v\|/cs | 2.6e-14 | < 1e-12 | yes |
| cond_pl_wb_blast_amr | explicit: reference self-checks after regrids | 119 | >= 1 | yes |
| cond_pl_wb_blast_amr | explicit: worst reference vs initial condition | 0 | < 1e-14 | yes |
| cond_pl_wb_blast_amr | explicit: mass \|dM\|/M | 2.22e-16 | < 1e-12 | yes |
| cond_pl_wb_blast_amr | rkl2: reference self-checks after regrids | 68 | >= 1 | yes |
| cond_pl_wb_blast_amr | rkl2: worst reference vs initial condition | 0 | < 1e-14 | yes |
| cond_pl_wb_blast_amr | rkl2: mass \|dM\|/M | 5.55e-16 | < 1e-12 | yes |
| cond_pl_wb_blast_amr | explicit: shock position vs uniform (fine cells) | 0 | <= 1 | yes |
| cond_pl_wb_blast_amr | explicit: peak \|v\|/cs vs uniform | 0.000395 | < 1e-2 (relative) | yes |
| cond_pl_wb_blast_amr | explicit: max T vs uniform | 0.00079 | < 1e-2 (relative) | yes |
| cond_pl_wb_blast_amr | explicit: \|v\|/cs beyond 1.2 from the blast (regrid offsets ahead of the shock) | 4.97e-07 | < 1e-5 | yes |
| cond_pl_wb_blast_amr | explicit: \|v\|/cs beyond 1.4 (never refined, at rest) | 3.19e-13 | < 1e-11 | yes |
| cond_pl_wb_blast_amr | rkl2: shock position vs uniform (fine cells) | 0 | <= 1 | yes |
| cond_pl_wb_blast_amr | rkl2: peak \|v\|/cs vs uniform | 0.000154 | < 1e-2 (relative) | yes |
| cond_pl_wb_blast_amr | rkl2: max T vs uniform | 0.00146 | < 1e-2 (relative) | yes |
| cond_pl_wb_blast_amr | rkl2: \|v\|/cs beyond 1.2 from the blast (regrid offsets ahead of the shock) | 5.57e-07 | < 1e-5 | yes |
| cond_pl_wb_blast_amr | rkl2: \|v\|/cs beyond 1.4 (never refined, at rest) | 2.96e-13 | < 1e-11 | yes |
| cond_sat_steady | steady T vs exact saturated profile, Ny = 64 | 2.38e-05 | < 1e-3 | yes |
| cond_sat_steady | differs from the unsaturated profile (relative) | 0.0302 | > 0.02 | yes |
| cond_sat_steady | order of convergence (Ny 32 -> 64) | 1.85 | >= 1.8 | yes |
| cond_sat_weak | sat 1e12 vs no saturation: max field difference (relative) | 1.28e-13 | < 1e-10 | yes |
| cond_sat_diagonal | saturated: amplitude decay diagonal / along y - 1 | 5.1e-05 | < 1e-3 | yes |
| cond_sat_diagonal | unsaturated: diagonal / along y - 1 (same discretisation) | 6.73e-07 | < 1e-4 | yes |
| cond_sat_diagonal | saturation matters: decay with / without saturation | 0.334 | < 0.7 | yes |
| cond_sat_hotspot | exit code | 0 | = 0 | yes |
| cond_sat_hotspot | no INVALID/ERROR in log | 0 | = 0 | yes |
| cond_sat_hotspot | no unused-parameter warnings | 0 | = 0 | yes |
| cond_sat_hotspot | snapshots written | 3 | >= 2 | yes |
| cond_sat_hotspot | all values finite | 1 | = 1 | yes |
| cond_sat_hotspot | min density | 0.0114 | > 0 | yes |
| cond_sat_hotspot | min pressure | 0.988 | > 0 | yes |
| cond_sat_hotspot | max T never above the initial max (maximum principle) | 0 | < 1e-3 (relative) | yes |
| cond_sat_hotspot | min T never below the initial min | 0 | < 1e-9 (relative) | yes |
| cond_sat_hotspot | conduction cools the spot: max T(end)/max T(0) | 0.884 | < 0.9 | yes |
| cond_sat_hotspot | saturation slows the cooling (without it: 0.44, cond_pl_hotspot) | 0.884 | > 0.6 | yes |
| cond_sat_rkl2 | T rkl2 vs explicit (relative to max T) | 4.69e-05 | < 1e-3 | yes |
| cond_sat_rkl2 | stage-count lines logged (1 to RKL2 substeps) | 3 | 1 to 74 | yes |
| cond_sat_rkl2 | stage counts not matching (s^2 + s - 2)/4 >= ratio | 0 | = 0 | yes |
| cond_sat_conservation | mass \|dM\|/M (SMR explicit) | 5e-15 | < 1e-12 | yes |
| cond_sat_conservation | energy \|dE\|/E (SMR explicit) | 4.11e-15 | < 1e-12 | yes |
| cond_sat_conservation | refined blocks present (SMR explicit) | 1 | >= 1 | yes |
| cond_sat_conservation | mass \|dM\|/M (rkl2) | 5.11e-15 | < 1e-12 | yes |
| cond_sat_conservation | energy \|dE\|/E (rkl2) | 5.33e-15 | < 1e-12 | yes |
| cond_sat_conservation | refined blocks present (rkl2) | 1 | >= 1 | yes |
| cond_sat_conservation | mass \|dM\|/M (1 density_gradient) | 5e-15 | < 1e-12 | yes |
| cond_sat_conservation | energy \|dE\|/E (1 density_gradient) | 4.11e-15 | < 1e-12 | yes |
| cond_sat_conservation | refined blocks present (1 density_gradient) | 1 | >= 1 | yes |
| cond_sat_conservation | mass \|dM\|/M (density_gradient rkl2) | 5.11e-15 | < 1e-12 | yes |
| cond_sat_conservation | energy \|dE\|/E (density_gradient rkl2) | 5.33e-15 | < 1e-12 | yes |
| cond_sat_conservation | refined blocks present (density_gradient rkl2) | 1 | >= 1 | yes |
| cond_sat_wb_blast_amr | explicit: reference self-checks after regrids | 152 | >= 1 | yes |
| cond_sat_wb_blast_amr | explicit: worst reference vs initial condition | 0 | < 1e-14 | yes |
| cond_sat_wb_blast_amr | explicit: mass \|dM\|/M | 4.44e-16 | < 1e-12 | yes |
| cond_sat_wb_blast_amr | rkl2: reference self-checks after regrids | 70 | >= 1 | yes |
| cond_sat_wb_blast_amr | rkl2: worst reference vs initial condition | 0 | < 1e-14 | yes |
| cond_sat_wb_blast_amr | rkl2: mass \|dM\|/M | 3.66e-15 | < 1e-12 | yes |
| cond_sat_wb_blast_amr | explicit: shock position vs uniform (fine cells) | 0 | <= 1 | yes |
| cond_sat_wb_blast_amr | explicit: peak \|v\|/cs vs uniform | 0.000467 | < 1e-2 (relative) | yes |
| cond_sat_wb_blast_amr | explicit: max T vs uniform | 0.000973 | < 1e-2 (relative) | yes |
| cond_sat_wb_blast_amr | explicit: \|v\|/cs beyond 1.2 from the blast (regrid offsets ahead of the shock) | 4.82e-07 | < 1e-5 | yes |
| cond_sat_wb_blast_amr | explicit: \|v\|/cs beyond 1.4 (never refined, at rest) | 4.23e-13 | < 1e-11 | yes |
| cond_sat_wb_blast_amr | rkl2: shock position vs uniform (fine cells) | 0 | <= 1 | yes |
| cond_sat_wb_blast_amr | rkl2: peak \|v\|/cs vs uniform | 0.000146 | < 1e-2 (relative) | yes |
| cond_sat_wb_blast_amr | rkl2: max T vs uniform | 0.00206 | < 1e-2 (relative) | yes |
| cond_sat_wb_blast_amr | rkl2: \|v\|/cs beyond 1.2 from the blast (regrid offsets ahead of the shock) | 5.57e-07 | < 1e-5 | yes |
| cond_sat_wb_blast_amr | rkl2: \|v\|/cs beyond 1.4 (never refined, at rest) | 2.73e-13 | < 1e-11 | yes |

## Kolmogorov

Kolmogorov flow: the laminar transient follows Equation (6) with U = F/(nu k^2 + alpha). The steady profile is U sin(k y), and the energy budget closes: injected work equals friction plus viscous loss.

![F6: F6_kolmogorov_laminar](figures/validation/F6_kolmogorov_laminar.png)

Tests: 10, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| kol_laminar_transient | exit code | 0 | = 0 | yes |
| kol_laminar_transient | no INVALID/ERROR in log | 0 | = 0 | yes |
| kol_laminar_transient | no unused-parameter warnings | 0 | = 0 | yes |
| kol_laminar_transient | snapshots written | 5 | >= 2 | yes |
| kol_laminar_transient | all values finite | 1 | = 1 | yes |
| kol_laminar_transient | min density | 1 | > 0 | yes |
| kol_laminar_transient | min pressure | 1 | > 0 | yes |
| kol_laminar_transient | amplitude vs U (1 - exp(-(nu k^2 + alpha) t)), all snapshots | 0.000265 | < 1e-3 (relative) | yes |
| kol_laminar_transient | total energy change vs forcing work - drag work | 0.000159 | < 2e-3 (relative) | yes |
| kol_laminar_steady | exit code | 0 | = 0 | yes |
| kol_laminar_steady | no INVALID/ERROR in log | 0 | = 0 | yes |
| kol_laminar_steady | no unused-parameter warnings | 0 | = 0 | yes |
| kol_laminar_steady | snapshots written | 3 | >= 2 | yes |
| kol_laminar_steady | all values finite | 1 | = 1 | yes |
| kol_laminar_steady | min density | 1 | > 0 | yes |
| kol_laminar_steady | min pressure | 1 | > 0 | yes |
| kol_laminar_steady | amplitude vs the laminar U = F/(nu k^2 + alpha) | 0.000634 | < 1e-3 (relative) | yes |
| kol_laminar_steady | transverse flow: max \|rho v\| / U | 8.64e-05 | < 1e-3 | yes |
| kol_laminar_steady | energy budget: (friction + viscous) / injection | 0.998 | 1 +- 1e-2 | yes |
| kol_momentum | exit code | 0 | = 0 | yes |
| kol_momentum | no INVALID/ERROR in log | 0 | = 0 | yes |
| kol_momentum | no unused-parameter warnings | 0 | = 0 | yes |
| kol_momentum | snapshots written | 3 | >= 2 | yes |
| kol_momentum | all values finite | 1 | = 1 | yes |
| kol_momentum | min density | 1 | > 0 | yes |
| kol_momentum | min pressure | 1 | > 0 | yes |
| kol_momentum | mean flow: Px(t)/Px(0) vs exp(-alpha t) | 2.33e-09 | < 1e-6 (relative) | yes |
| kol_momentum | no y-momentum: \|Py\|/\|Px(0)\| | 6.62e-21 | < 1e-12 | yes |
| kol_instability | Re = 5: v_rms(t = 20) / v_rms(0) | 17.2 | > 10 | yes |
| kol_instability | Re = 0.5: v_rms(t = 20) / v_rms(0) | 0.052 | < 1 | yes |
| kol_cooling | exit code | 0 | = 0 | yes |
| kol_cooling | no INVALID/ERROR in log | 0 | = 0 | yes |
| kol_cooling | no unused-parameter warnings | 0 | = 0 | yes |
| kol_cooling | snapshots written | 2 | >= 2 | yes |
| kol_cooling | all values finite | 1 | = 1 | yes |
| kol_cooling | min density | 1 | > 0 | yes |
| kol_cooling | min pressure | 1.02 | > 0 | yes |
| kol_cooling | (T - T0)/(T_init - T0) vs exp(-t/tau), tau < dt | 2.22e-15 | < 1e-12 | yes |
| kol_heating_balance | exit code | 0 | = 0 | yes |
| kol_heating_balance | no INVALID/ERROR in log | 0 | = 0 | yes |
| kol_heating_balance | no unused-parameter warnings | 0 | = 0 | yes |
| kol_heating_balance | snapshots written | 5 | >= 2 | yes |
| kol_heating_balance | all values finite | 1 | = 1 | yes |
| kol_heating_balance | min density | 1 | > 0 | yes |
| kol_heating_balance | min pressure | 1 | > 0 | yes |
| kol_heating_balance | max \|T/T0 - 1\| over all snapshots | 5.2e-07 | < 1e-5 | yes |
| kol_reproducible | same seed: max \|difference\| | 0 | = 0 | yes |
| kol_reproducible | other seed: max \|difference\| | 0.00177 | > 1e-6 | yes |
| kol_drag_guard | non-zero exit code | 1 | != 0 | yes |
| kol_drag_guard | message names the drag limit | 1 | = 1 | yes |
| kol_energy_budget | exit code | 0 | = 0 | yes |
| kol_energy_budget | no INVALID/ERROR in log | 0 | = 0 | yes |
| kol_energy_budget | no unused-parameter warnings | 0 | = 0 | yes |
| kol_energy_budget | snapshots written | 21 | >= 2 | yes |
| kol_energy_budget | all values finite | 1 | = 1 | yes |
| kol_energy_budget | min density | 0.999 | > 0 | yes |
| kol_energy_budget | min pressure | 9.99 | > 0 | yes |
| kol_energy_budget | settled state is non-laminar: v_rms/u_rms | 0.654 | > 0.3 | yes |
| kol_energy_budget | settled state: (friction + viscous) / injection | 0.86 | in (0.8, 1.02) | yes |
| kol_scaling_laminar | exponent p of u_rms ~ a_rms^p (laminar) | 1 | 1 +- 1e-3 | yes |

## History

History output: integrals in history.hst agree with the snapshots to round-off, the kinetic-energy budget closes to the numerical dissipation of the scheme, and the rates are integrated every step, independently of the output interval.

![F8: F8_history_budget](figures/validation/F8_history_budget.png)

Tests: 7, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| hist_conservation | exit code | 0 | = 0 | yes |
| hist_conservation | no INVALID/ERROR in log | 0 | = 0 | yes |
| hist_conservation | no unused-parameter warnings | 0 | = 0 | yes |
| hist_conservation | snapshots written | 2 | >= 2 | yes |
| hist_conservation | all values finite | 1 | = 1 | yes |
| hist_conservation | min density | 0.477 | > 0 | yes |
| hist_conservation | min pressure | 0.364 | > 0 | yes |
| hist_conservation | history lines written | 10 | >= 2 | yes |
| hist_conservation | mass column constant: max relative change | 3.11e-15 | < 1e-12 | yes |
| hist_conservation | Etot column constant: max relative change | 1.78e-15 | < 1e-12 | yes |
| hist_matches_snapshots | exit code | 0 | = 0 | yes |
| hist_matches_snapshots | no INVALID/ERROR in log | 0 | = 0 | yes |
| hist_matches_snapshots | no unused-parameter warnings | 0 | = 0 | yes |
| hist_matches_snapshots | snapshots written | 5 | >= 2 | yes |
| hist_matches_snapshots | all values finite | 1 | = 1 | yes |
| hist_matches_snapshots | min density | 0.477 | > 0 | yes |
| hist_matches_snapshots | min pressure | 0.364 | > 0 | yes |
| hist_matches_snapshots | history lines written | 45 | >= 2 | yes |
| hist_matches_snapshots | history line at snapshot t = 0.0000 | 1 | = 1 | yes |
| hist_matches_snapshots | history line at snapshot t = 0.2559 | 1 | = 1 | yes |
| hist_matches_snapshots | history line at snapshot t = 0.5113 | 1 | = 1 | yes |
| hist_matches_snapshots | history line at snapshot t = 0.7664 | 1 | = 1 | yes |
| hist_matches_snapshots | history line at snapshot t = 1.0000 | 1 | = 1 | yes |
| hist_matches_snapshots | history vs grid.bin integrals: max relative difference | 2.12e-15 | < 1e-12 | yes |
| hist_interval_independent | rows of the sparse history found in the dense one | 4 | = 4 | yes |
| hist_interval_independent | max \|difference\| over all columns | 0 | = 0 | yes |
| hist_shear_decay | exit code | 0 | = 0 | yes |
| hist_shear_decay | no INVALID/ERROR in log | 0 | = 0 | yes |
| hist_shear_decay | no unused-parameter warnings | 0 | = 0 | yes |
| hist_shear_decay | snapshots written | 3 | >= 2 | yes |
| hist_shear_decay | all values finite | 1 | = 1 | yes |
| hist_shear_decay | min density | 1 | > 0 | yes |
| hist_shear_decay | min pressure | 1 | > 0 | yes |
| hist_shear_decay | history lines written | 239 | >= 2 | yes |
| hist_shear_decay | int D_visc vs -(E_kin(t) - E_kin(0)) | 0.00241 | < 1e-2 (relative) | yes |
| hist_shear_decay | \|eps_num/dE_kin\| vs the stencil difference (k dy)^2/4 | 0.999 | 1 +- 0.05 | yes |
| hist_pressure_work | exit code | 0 | = 0 | yes |
| hist_pressure_work | no INVALID/ERROR in log | 0 | = 0 | yes |
| hist_pressure_work | no unused-parameter warnings | 0 | = 0 | yes |
| hist_pressure_work | snapshots written | 3 | >= 2 | yes |
| hist_pressure_work | all values finite | 1 | = 1 | yes |
| hist_pressure_work | min density | 1 | > 0 | yes |
| hist_pressure_work | min pressure | 0.999 | > 0 | yes |
| hist_pressure_work | history lines written | 428 | >= 2 | yes |
| hist_pressure_work | kinetic energy oscillates: max \|E_kin - E_kin0\| / E_kin max | 1 | > 0.5 | yes |
| hist_pressure_work | max \|eps_num\| / oscillation amplitude | 0.00257 | < 5e-3 | yes |
| hist_laminar_budget | exit code | 0 | = 0 | yes |
| hist_laminar_budget | no INVALID/ERROR in log | 0 | = 0 | yes |
| hist_laminar_budget | no unused-parameter warnings | 0 | = 0 | yes |
| hist_laminar_budget | snapshots written | 5 | >= 2 | yes |
| hist_laminar_budget | all values finite | 1 | = 1 | yes |
| hist_laminar_budget | min density | 1 | > 0 | yes |
| hist_laminar_budget | min pressure | 1 | > 0 | yes |
| hist_laminar_budget | history lines written | 475 | >= 2 | yes |
| hist_laminar_budget | \|eps_num\| / kinetic-energy gain | 0.00159 | < 3e-3 | yes |
| hist_kolmogorov_eps | exit code | 0 | = 0 | yes |
| hist_kolmogorov_eps | no INVALID/ERROR in log | 0 | = 0 | yes |
| hist_kolmogorov_eps | no unused-parameter warnings | 0 | = 0 | yes |
| hist_kolmogorov_eps | snapshots written | 21 | >= 2 | yes |
| hist_kolmogorov_eps | all values finite | 1 | = 1 | yes |
| hist_kolmogorov_eps | min density | 0.999 | > 0 | yes |
| hist_kolmogorov_eps | min pressure | 9.99 | > 0 | yes |
| hist_kolmogorov_eps | history lines written | 2490 | >= 2 | yes |
| hist_kolmogorov_eps | settled state: eps_num rate / forcing power | 0.131 | in (0.05, 0.3) | yes |

## Sts

RKL2 super-time-stepping [Meyer2014]: decay rates and the time order match the explicit integrator, and the stage count follows the condition of Equation (7). The operator splitting is second order in time [Strang1968].

Tests: 18, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| sts_shear_decay | exit code | 0 | = 0 | yes |
| sts_shear_decay | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_shear_decay | no unused-parameter warnings | 0 | = 0 | yes |
| sts_shear_decay | snapshots written | 3 | >= 2 | yes |
| sts_shear_decay | all values finite | 1 | = 1 | yes |
| sts_shear_decay | min density | 1 | > 0 | yes |
| sts_shear_decay | min pressure | 1 | > 0 | yes |
| sts_shear_decay | decay rate vs exact (rkl2) | 0.00087 | < 0.005 (relative) | yes |
| sts_shear_decay | RKL2 stages used (max) | 9 | > 2 | yes |
| sts_entropy_mode | exit code | 0 | = 0 | yes |
| sts_entropy_mode | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_entropy_mode | no unused-parameter warnings | 0 | = 0 | yes |
| sts_entropy_mode | snapshots written | 3 | >= 2 | yes |
| sts_entropy_mode | all values finite | 1 | = 1 | yes |
| sts_entropy_mode | min density | 1 | > 0 | yes |
| sts_entropy_mode | min pressure | 1 | > 0 | yes |
| sts_entropy_mode | decay rate vs exact (rkl2) | 0.00148 | < 0.005 (relative) | yes |
| sts_entropy_mode | RKL2 stages used (max) | 5 | > 2 | yes |
| sts_matches_explicit | decay rate rkl2 / explicit - 1 | 6.7e-05 | < 1e-3 | yes |
| sts_time_convergence | order in time of the decay rate (RKL2) | 1.85 | >= 1.8 | yes |
| sts_strang_order | steady amplitude rkl2 / explicit - 1 (cfl 0.4) | 2.83e-05 | < 1e-4 | yes |
| sts_strang_order | order in time of the splitting error | 2.07 | >= 1.8 | yes |
| sts_sound_damping | damping from nu (rkl2) vs linear theory | 0.00264 | < 2e-2 (relative) | yes |
| sts_sound_damping | damping from nu_b (rkl2) vs linear theory | 0.00224 | < 2e-2 (relative) | yes |
| sts_sound_damping | damping from chi (rkl2) vs linear theory | 0.00888 | < 2e-2 (relative) | yes |
| sts_stage_count | exit code | 0 | = 0 | yes |
| sts_stage_count | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_stage_count | no unused-parameter warnings | 0 | = 0 | yes |
| sts_stage_count | snapshots written | 3 | >= 2 | yes |
| sts_stage_count | all values finite | 1 | = 1 | yes |
| sts_stage_count | min density | 1 | > 0 | yes |
| sts_stage_count | min pressure | 1 | > 0 | yes |
| sts_stage_count | stage-count lines logged (1 to RKL2 substeps) | 2 | 1 to 24 | yes |
| sts_stage_count | stage counts not matching (s^2 + s - 2)/4 >= ratio | 0 | = 0 | yes |
| sts_large_ratio | exit code | 0 | = 0 | yes |
| sts_large_ratio | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_large_ratio | no unused-parameter warnings | 0 | = 0 | yes |
| sts_large_ratio | snapshots written | 3 | >= 2 | yes |
| sts_large_ratio | all values finite | 1 | = 1 | yes |
| sts_large_ratio | min density | 1 | > 0 | yes |
| sts_large_ratio | min pressure | 1 | > 0 | yes |
| sts_large_ratio | decay rate vs exact (rkl2) | 0.000149 | < 0.01 (relative) | yes |
| sts_large_ratio | RKL2 stages used (max) | 39 | > 2 | yes |
| sts_large_ratio | largest ratio (dt/2)/dt_sts | 371 | > 200 | yes |
| sts_max_stages | exit code | 0 | = 0 | yes |
| sts_max_stages | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_max_stages | no unused-parameter warnings | 0 | = 0 | yes |
| sts_max_stages | snapshots written | 3 | >= 2 | yes |
| sts_max_stages | all values finite | 1 | = 1 | yes |
| sts_max_stages | min density | 1 | > 0 | yes |
| sts_max_stages | min pressure | 1 | > 0 | yes |
| sts_max_stages | decay rate vs exact (rkl2) | 0.000813 | < 0.005 (relative) | yes |
| sts_max_stages | RKL2 stages used (max) | 5 | > 2 | yes |
| sts_max_stages | at most sts_max_stages = 5 stages | 5 | <= 5 | yes |
| sts_max_stages | log reports the shortened step | 1 | = 1 | yes |
| sts_conservation | exit code | 0 | = 0 | yes |
| sts_conservation | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_conservation | no unused-parameter warnings | 0 | = 0 | yes |
| sts_conservation | snapshots written | 2 | >= 2 | yes |
| sts_conservation | all values finite | 1 | = 1 | yes |
| sts_conservation | min density | 0.494 | > 0 | yes |
| sts_conservation | min pressure | 0.384 | > 0 | yes |
| sts_conservation | mass conservation \|dQ\|/Q | 2.22e-16 | < 1e-12 | yes |
| sts_conservation | energy conservation \|dQ\|/Q | 1.11e-16 | < 1e-12 | yes |
| sts_conservation | x-momentum conservation | 0 | < 1e-12 (relative) | yes |
| sts_conservation | y-momentum conservation | 1.22e-16 | < 1e-12 (relative) | yes |
| sts_conservation | RKL2 stages used (max) | 2 | >= 2 | yes |
| sts_conservation | kinetic-energy loss with diffusion minus without | 0.0367 | > 1e-2 | yes |
| sts_smr | exit code | 0 | = 0 | yes |
| sts_smr | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_smr | no unused-parameter warnings | 0 | = 0 | yes |
| sts_smr | snapshots written | 3 | >= 2 | yes |
| sts_smr | all values finite | 1 | = 1 | yes |
| sts_smr | min density | 1 | > 0 | yes |
| sts_smr | min pressure | 1 | > 0 | yes |
| sts_smr | mass conservation \|dQ\|/Q | 4.82e-14 | < 1e-12 | yes |
| sts_smr | energy conservation \|dQ\|/Q | 3.31e-14 | < 1e-12 | yes |
| sts_smr | x-momentum conservation | 1.34e-17 | < 1e-12 (relative) | yes |
| sts_smr | y-momentum conservation | 1.53e-21 | < 1e-12 (relative) | yes |
| sts_smr | shear decay rate with a refined band | 0.00721 | < 1e-2 (relative) | yes |
| sts_smr | refined blocks present (max level) | 1 | >= 1 | yes |
| sts_smr | RKL2 stages used (max) | 8 | >= 2 | yes |
| sts_amr | exit code | 0 | = 0 | yes |
| sts_amr | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_amr | no unused-parameter warnings | 0 | = 0 | yes |
| sts_amr | snapshots written | 2 | >= 2 | yes |
| sts_amr | all values finite | 1 | = 1 | yes |
| sts_amr | min density | 0.514 | > 0 | yes |
| sts_amr | min pressure | 0.396 | > 0 | yes |
| sts_amr | mass conservation \|dQ\|/Q | 5.55e-16 | < 1e-12 | yes |
| sts_amr | energy conservation \|dQ\|/Q | 3.33e-16 | < 1e-12 | yes |
| sts_amr | x-momentum conservation | 4.89e-16 | < 1e-12 (relative) | yes |
| sts_amr | y-momentum conservation | 0 | < 1e-12 (relative) | yes |
| sts_amr | AMR refined (max level over snapshots) | 1 | >= 1 | yes |
| sts_amr | RKL2 stages used (max) | 2 | >= 2 | yes |
| sts_walls | shear mode between Closed walls: rate vs nu k^2 (free-slip) | 0.00087 | < 5e-3 (relative) | yes |
| sts_walls | entropy mode between Closed walls: rate vs chi k^2 | 0.00148 | < 5e-3 (relative) | yes |
| sts_walls | total energy conserved (insulating walls) | 2.91e-14 | < 1e-12 | yes |
| sts_wb_rest | diffusion_wb_rest: max \|v\|/cs | 2.04e-15 | < 1e-12 | yes |
| sts_wb_rest | diffusion_wb_tjump: max \|v\|/cs | 2.58e-15 | < 1e-12 | yes |
| sts_wb_rest | diffusion_wb_pointmass_iso: max \|v\|/cs | 1.04e-15 | < 1e-12 | yes |
| sts_wb_rest | diffusion_wb_smr: max \|v\|/cs | 5.09e-15 | < 1e-12 | yes |
| sts_wb_rest | diffusion_wb_amr: max \|v\|/cs | 1.69e-15 | < 1e-12 | yes |
| sts_wb_rest | diffusion_wb_amr: nothing refined (max level) | 0 | = 0 | yes |
| sts_integrators | shear decay rate vs exp(-nu k^2 t) (euler) | 0.00087 | < 5e-3 (relative) | yes |
| sts_integrators | shear decay rate vs exp(-nu k^2 t) (rk2) | 0.00087 | < 5e-3 (relative) | yes |
| sts_drag_rate | drag rate at alpha dt ~ 1 vs alpha (RKL2 accuracy limit ~6%) | 0.0333 | < 0.1 (relative) | yes |
| sts_drag_rate | order in time of the drag rate | 2.18 | >= 1.8 | yes |
| sts_drag_stiff | exit code | 0 | = 0 | yes |
| sts_drag_stiff | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_drag_stiff | no unused-parameter warnings | 0 | = 0 | yes |
| sts_drag_stiff | snapshots written | 11 | >= 2 | yes |
| sts_drag_stiff | all values finite | 1 | = 1 | yes |
| sts_drag_stiff | min density | 1 | > 0 | yes |
| sts_drag_stiff | min pressure | 1 | > 0 | yes |
| sts_drag_stiff | momentum damped: \|Px(end)/Px(0)\| | 5.82e-13 | < 1e-6 | yes |
| sts_drag_stiff | snapshots with negative Px (sign oscillation) | 0 | = 0 | yes |
| sts_drag_kolmogorov | exit code | 0 | = 0 | yes |
| sts_drag_kolmogorov | no INVALID/ERROR in log | 0 | = 0 | yes |
| sts_drag_kolmogorov | no unused-parameter warnings | 0 | = 0 | yes |
| sts_drag_kolmogorov | snapshots written | 3 | >= 2 | yes |
| sts_drag_kolmogorov | all values finite | 1 | = 1 | yes |
| sts_drag_kolmogorov | min density | 1 | > 0 | yes |
| sts_drag_kolmogorov | min pressure | 1 | > 0 | yes |
| sts_drag_kolmogorov | laminar amplitude vs F/(nu k^2 + alpha) (rkl2) | 0.000634 | < 1e-3 (relative) | yes |

## Cooling

Exact cooling [Townsend2009] with the rate of Equation (5), integrated exactly for power laws, a temperature floor and a broken law. The time-step and the Strang splitting order [Strang1968] are checked, and the energy budget equals the integrated radiated energy.

![F4: F4_cooling](figures/validation/F4_cooling.png)

Tests: 7, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| cool_powerlaw | T after every step vs exact (alpha 0.5) | 5.11e-15 | < 1e-12 (relative) | yes |
| cool_powerlaw | never below the floor (alpha 0.5) | 0 | < 1e-14 (relative) | yes |
| cool_powerlaw | uniform: spread of T (alpha 0.5) | 0 | < 1e-12 | yes |
| cool_powerlaw | largest step / cooling time at its end (alpha 0.5) | 21.7 | > 3 | yes |
| cool_powerlaw | T after every step vs exact (alpha 1) | 6.77e-15 | < 1e-12 (relative) | yes |
| cool_powerlaw | never below the floor (alpha 1) | 0 | < 1e-14 (relative) | yes |
| cool_powerlaw | uniform: spread of T (alpha 1) | 0 | < 1e-12 | yes |
| cool_powerlaw | largest step / cooling time at its end (alpha 1) | 16.2 | > 3 | yes |
| cool_powerlaw | T after every step vs exact (alpha -1) | 3.24e-13 | < 1e-12 (relative) | yes |
| cool_powerlaw | never below the floor (alpha -1) | 0 | < 1e-14 (relative) | yes |
| cool_powerlaw | uniform: spread of T (alpha -1) | 0 | < 1e-12 | yes |
| cool_powerlaw | largest step / cooling time at its end (alpha -1) | 5.99 | > 3 | yes |
| cool_floor | T after every step vs exact (alpha 0.5) | 3.02e-14 | < 1e-12 (relative) | yes |
| cool_floor | never below the floor (alpha 0.5) | 0 | < 1e-14 (relative) | yes |
| cool_floor | uniform: spread of T (alpha 0.5) | 0 | < 1e-12 | yes |
| cool_floor | steps after the floor is reached | 2 | >= 1 | yes |
| cool_floor | exactly at the floor after | 3.77e-15 | < 1e-14 (relative) | yes |
| cool_broken | T after every step vs exact (broken) | 1.24e-14 | < 1e-12 (relative) | yes |
| cool_broken | never below the floor (broken) | 0 | < 1e-14 (relative) | yes |
| cool_broken | uniform: spread of T (broken) | 0 | < 1e-12 | yes |
| cool_dt_independent | final T, cfl 0.1 vs cfl 0.4 | 6.77e-15 | < 1e-12 (relative) | yes |
| cool_strang_order | steady T vs T* = 1 (cfl 0.4) | 0.00348 | < 1e-2 | yes |
| cool_strang_order | order in time of the splitting error | 1.96 | >= 1.8 | yes |
| cool_budget | mass conservation | 9.33e-15 | < 1e-12 | yes |
| cool_budget | energy lost vs integrated Q_rad (relative to E) | 3.67e-15 | < 1e-10 | yes |
| cool_budget | energy radiated / E | 0.0601 | > 1e-2 | yes |
| cool_budget | refined blocks present | 1 | >= 1 | yes |
| cool_wb_floor | cool_wb_floor: max \|v\|/cs | 2.33e-15 | < 1e-12 | yes |
| cool_wb_floor | diffusion_wb_amr: max \|v\|/cs | 1.56e-15 | < 1e-12 | yes |

## Scalars

Passive scalars: advection of a profile at second order, consistency with the density, conservation of the scalar mass, and well-balancing with diffusion.

Tests: 5, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| scalar_advect | L1 error after one period, N = 128 | 0.000633 | < 1e-3 | yes |
| scalar_advect | order of convergence (L1, N 64 -> 128) | 2.01 | >= 1.8 | yes |
| scalar_consistency | scalar_consistency: max \|s - 1\| | 0 | < 1e-13 | yes |
| scalar_consistency | sod_smr: max \|s - 1\| | 0 | < 1e-13 | yes |
| scalar_consistency | wb_amr_pulse_far: max \|s - 1\| | 4.44e-16 | < 1e-13 | yes |
| scalar_consistency | contact_primitive: max \|s - 1\| | 0 | < 1e-13 | yes |
| scalar_consistency | cond_pl_wb_blast_amr: max \|s - 1\| | 8.88e-15 | < 1e-13 | yes |
| scalar_consistency | visc_shear_decay: max \|s - 1\| | 0 | < 1e-13 | yes |
| scalar_conservation | total rho s conserved (SMR) | 0 | < 1e-12 | yes |
| scalar_conservation | snapshots with level boundaries (SMR) | 5 | >= 2 | yes |
| scalar_conservation | total rho s conserved (AMR, Sod) | 2.22e-16 | < 1e-12 | yes |
| scalar_conservation | snapshots with level boundaries (AMR, Sod) | 6 | >= 2 | yes |
| scalar_wb | at rest: max \|v\|/cs | 3.36e-16 | < 1e-12 | yes |
| scalar_wb | scalar unchanged (max \|ds\|) | 5.55e-16 | < 1e-12 | yes |
| scalar_contact | min s (no undershoot) | 0 | > -1e-12 | yes |
| scalar_contact | max s (no overshoot) | 1 | < 1 + 1e-12 | yes |
| scalar_contact | the step moved (mean s grew) | 0.489 | > 0.1 | yes |

## Dual

Dual energy [Bryan1995]: cold compression keeps the entropy variable exact where the total energy is dominated by kinetic energy (Equation (8)); the shock detector switches back to the energy-based pressure at shocks.

![F5: F5_dual_cold_compress](figures/validation/F5_dual_cold_compress.png)

Tests: 16, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| dual_cold_compress | max \|K/K0 - 1\| (all snapshots) | 5.84e-10 | < 1e-8 | yes |
| dual_cold_compress | pressure used = pressure from K (all cells, all snapshots) | 0 | < 1e-12 | yes |
| dual_cold_compress | pressure from E: max \|p_E/p_K - 1\| (why dual energy) | 2.35e+04 | > 100 | yes |
| dual_cold_compress | density vs exact pressureless collapse (L1, relative) | 0.00234 | < 5e-3 | yes |
| dual_cold_compress | dual_select energy: used pressure at the stagnation point / p_K - 1 | 4.22e+04 | > 10 | yes |
| dual_conservation | mass conserved (max relative change) | 8.88e-16 | < 1e-13 | yes |
| dual_conservation | total energy E conserved (max relative change) | 1.33e-15 | < 1e-13 | yes |
| dual_conservation | sum rho K conserved (no reset in the smooth flow) | 0 | < 1e-13 | yes |
| dual_eta0_identical | sod_smr: rho, m, E bit-identical to dual off | 1 | = 1 | yes |
| dual_eta0_identical | dual_streams: rho, m, E bit-identical to dual off | 1 | = 1 | yes |
| dual_collide | post-shock density vs Rankine-Hugoniot (plateau mean) | 9.9e-05 | < 1e-2 | yes |
| dual_collide | post-shock temperature (max over the plateau) | 0.00127 | < 1e-2 | yes |
| dual_collide | upstream temperature unchanged | 6.55e-12 | < 1e-6 | yes |
| dual_streams | slab density vs the pressure-from-E run | 1.05e-05 | < 1e-3 | yes |
| dual_streams | slab temperature vs the pressure-from-E run | 3.96e-06 | < 1e-3 | yes |
| dual_streams | slab density and temperature vs Rankine-Hugoniot | 0.0582 | < 0.1 | yes |
| dual_streams | without the shock detector (eta2 only): slab T / T of the E run | 9.03e-06 | < 0.5 | yes |
| dual_amr | finest level reached | 2 | = 2 | yes |
| dual_amr | max \|K/K0 - 1\| (all snapshots, all levels) | 6.03e-10 | < 1e-8 | yes |
| dual_amr | sum rho K conserved across regrids | 1.11e-16 | < 1e-13 | yes |
| dual_amr | total energy E conserved across regrids | 8.88e-16 | < 1e-13 | yes |
| dual_amr | runs on through shock formation at the caustic (t = 0.14) | 1 | = 1 | yes |
| dual_wb_amr_pulse_far | rho, m, E bit-identical to dual off | 1 | = 1 | yes |
| dual_wb_amr_pulse_far | K carried through the regrids: max \|K/K_E - 1\| | 2.06e-05 | < 1e-4 | yes |
| dual_wb_amr_pulse_far | finest level reached | 2 | = 2 | yes |
| dual_wb_amr_pulse | rho, m, E bit-identical to dual off | 1 | = 1 | yes |
| dual_wb_amr_pulse | K carried through the regrids: max \|K/K_E - 1\| | 2.04e-05 | < 1e-4 | yes |
| dual_wb_amr_pulse | finest level reached | 2 | = 2 | yes |
| dual_block_consistency | mass conserved, 16 blocks (max relative change) | 3.33e-16 | < 1e-14 | yes |
| dual_block_consistency | total energy E conserved, 16 blocks (max relative change) | 4.44e-16 | < 1e-14 | yes |
| dual_block_consistency | 16 blocks vs one block: every cell bit-identical (rho, m, E, rho K) | 1 | = 1 | yes |
| dual_cool_cold | T from K vs exact, every snapshot (alpha 0.5) | 5.66e-15 | < 1e-10 | yes |
| dual_cool_cold | E lost = integrated Q_rad, relative to E_th (alpha 0.5) | 6.4e-12 | < 1e-9 | yes |
| dual_cool_cold | T from K vs exact, every snapshot (alpha 1) | 2.33e-13 | < 1e-10 | yes |
| dual_cool_cold | E lost = integrated Q_rad, relative to E_th (alpha 1) | 1.16e-11 | < 1e-9 | yes |
| dual_cool_cold | T from K vs exact, every snapshot (alpha -1) | 2.3e-11 | < 1e-10 | yes |
| dual_cool_cold | E lost = integrated Q_rad, relative to E_th (alpha -1) | 1.16e-12 | < 1e-9 | yes |
| dual_cool_warm | T from E vs exact, every snapshot (alpha 0.5) | 6.66e-16 | < 1e-12 | yes |
| dual_cool_warm | K = K_E, every snapshot (alpha 0.5) | 6.66e-16 | < 1e-12 | yes |
| dual_cool_warm | T from E vs exact, every snapshot (alpha 1) | 1.78e-13 | < 1e-12 | yes |
| dual_cool_warm | K = K_E, every snapshot (alpha 1) | 2.33e-13 | < 1e-12 | yes |
| dual_cool_warm | T from E vs exact, every snapshot (alpha -1) | 3.19e-13 | < 1e-12 | yes |
| dual_cool_warm | K = K_E, every snapshot (alpha -1) | 2.22e-16 | < 1e-12 | yes |
| dual_cond_moving | T from K vs the pressure-from-E run (constant chi) | 5e-06 | < 1e-4 | yes |
| dual_cond_moving | cells using K at the end (constant chi) | 4096 | = 4096 | yes |
| dual_cond_moving | T from K vs the pressure-from-E run (power law) | 6.19e-07 | < 1e-4 | yes |
| dual_cond_moving | cells using K at the end (power law) | 4096 | = 4096 | yes |
| dual_cond_moving | cold collapse with conduction: max \|K/K0 - 1\| (T from K, not E's noise) | 0.00724 | < 0.05 | yes |
| dual_visc_heating | thermal energy from K gained / kinetic energy lost - 1 (every snapshot) | 7.38e-05 | < 1e-3 | yes |
| dual_visc_heating | first snapshot: cells still using K | 576 | > 0 | yes |
| dual_visc_heating | first snapshot, cells using K: max \|p_K/p_E - 1\| | 6.66e-16 | < 1e-2 | yes |
| dual_khi_shear | thermal energy used / thermal energy in E (min over snapshots) | 0.964 | > 0.95 | yes |
| dual_hooks | no resets, K followed cooling hook, RKL2 heating, drag: max \|K/K_E - 1\| | 7.72e-10 | < 1e-8 | yes |
| dual_wb_cool | rho, m, E bit-identical to dual off (cooling, RKL2 viscosity and conduction) | 1 | = 1 | yes |
| dual_wb_cool | K = K_E | 6.66e-16 | < 1e-12 | yes |

## Invalid

Invalid input of the thermal modules: the code must stop with a non-zero exit code and a 'Parameter error' message.

Tests: 8, failed: none.

| test | check | value | need | pass |
|---|---|---|---|---|
| invalid_kolmogorov | non-zero exit code | 1 | != 0 | yes |
| invalid_kolmogorov | 'Parameter error' message | 1 | = 1 | yes |
| invalid_hist_interval | non-zero exit code | 1 | != 0 | yes |
| invalid_hist_interval | 'Parameter error' message | 1 | = 1 | yes |
| invalid_sts | non-zero exit code (diffusion_integrator rk4) | 1 | != 0 | yes |
| invalid_sts | 'Parameter error' (diffusion_integrator rk4) | 1 | = 1 | yes |
| invalid_sts | non-zero exit code (viscosity_nu 0.01 diffusion_integrator rkl2 sts_max_stages 1) | 1 | != 0 | yes |
| invalid_sts | 'Parameter error' (viscosity_nu 0.01 diffusion_integrator rkl2 sts_max_stages 1) | 1 | = 1 | yes |
| invalid_sts | non-zero exit code (diffusion_integrator rkl2) | 1 | != 0 | yes |
| invalid_sts | 'Parameter error' (diffusion_integrator rkl2) | 1 | = 1 | yes |
| invalid_cond | non-zero exit code (conduction_kappa -1) | 1 | != 0 | yes |
| invalid_cond | 'Parameter error' (conduction_kappa -1) | 1 | = 1 | yes |
| invalid_cond | non-zero exit code (conduction_kappa 0.1 conduction_n -1) | 1 | != 0 | yes |
| invalid_cond | 'Parameter error' (conduction_kappa 0.1 conduction_n -1) | 1 | = 1 | yes |
| invalid_cond | non-zero exit code (conduction_kappa 0.1 conduction_chi 0.1) | 1 | != 0 | yes |
| invalid_cond | 'Parameter error' (conduction_kappa 0.1 conduction_chi 0.1) | 1 | = 1 | yes |
| invalid_sat | non-zero exit code (conduction_sat -1) | 1 | != 0 | yes |
| invalid_sat | 'Parameter error' (conduction_sat -1) | 1 | = 1 | yes |
| invalid_sat | non-zero exit code (conduction_kappa 0 conduction_sat 1) | 1 | != 0 | yes |
| invalid_sat | 'Parameter error' (conduction_kappa 0 conduction_sat 1) | 1 | = 1 | yes |
| invalid_cool | non-zero exit code (cool_lambda0 -1) | 1 | != 0 | yes |
| invalid_cool | 'Parameter error' (cool_lambda0 -1) | 1 | = 1 | yes |
| invalid_cool | non-zero exit code (cool_lambda0 1 cool_tbreak 0.05 cool_alpha2 1) | 1 | != 0 | yes |
| invalid_cool | 'Parameter error' (cool_lambda0 1 cool_tbreak 0.05 cool_alpha2 1) | 1 | = 1 | yes |
| invalid_cool | non-zero exit code (cool_lambda0 1 cool_tfloor 0) | 1 | != 0 | yes |
| invalid_cool | 'Parameter error' (cool_lambda0 1 cool_tfloor 0) | 1 | = 1 | yes |
| invalid_scalar | non-zero exit code (passive_scalars -1) | 1 | != 0 | yes |
| invalid_scalar | 'Parameter error' (passive_scalars -1) | 1 | = 1 | yes |
| invalid_scalar | non-zero exit code (passive_scalars 4) | 1 | != 0 | yes |
| invalid_scalar | 'Parameter error' (passive_scalars 4) | 1 | = 1 | yes |
| invalid_scalar | non-zero exit code (passive_scalars 1 scalar_profile spiral) | 1 | != 0 | yes |
| invalid_scalar | 'Parameter error' (passive_scalars 1 scalar_profile spiral) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (dual_eta1 -0.1) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (dual_eta1 -0.1) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: dual_eta1 1) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: dual_eta1 1) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: dual_eta2 0) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: dual_eta2 0) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: dual_eta2 1.5) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: dual_eta2 1.5) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: dual_shock -1) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: dual_shock -1) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: dual_select pressure) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: dual_select pressure) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: dual_energy 2) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: dual_energy 2) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: reconstruct conserved) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: reconstruct conserved) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: passive_scalars 3) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: passive_scalars 3) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: viscosity_nu 0.01) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: viscosity_nu 0.01) | 1 | = 1 | yes |
| invalid_dual | non-zero exit code (invalid_dual: conduction_chi 0.01) | 1 | != 0 | yes |
| invalid_dual | 'Parameter error' (invalid_dual: conduction_chi 0.01) | 1 | = 1 | yes |
| invalid_dual | 2 passive scalars, dual energy: mass conserved (first to last) | 4.44e-16 | < 1e-12 | yes |
| invalid_dual | 2 passive scalars, dual energy: total energy E conserved (first to last) | 2.22e-16 | < 1e-12 | yes |
| invalid_dual | cooling, viscosity, rkl2, dual energy: mass conserved (first to last) | 0 | < 1e-12 | yes |
| invalid_dual | cooling, viscosity, rkl2, dual energy: frames written | 3 | >= 2 | yes |

## Figure consistency

Each figure recomputes one scalar from its run outputs, with the formula of the test, and it must match the JSON value to 1e-10 relative (1e-14 absolute below 1e-12).

| figure | test | check | script | JSON | match |
|---|---|---|---|---|---|
| F1 | visc_shear_decay | shear decay rate vs exp(-nu k^2 t) | 8.033950e-04 | 0.000803 | yes |
| F1 | sts_shear_decay | decay rate vs exact (rkl2) | 8.703505e-04 | 0.00087 | yes |
| F1 | cond_entropy_mode | entropy-mode decay rate vs exp(-chi k^2 t) | 1.298421e-03 | 0.0013 | yes |
| F1 | sts_entropy_mode | decay rate vs exact (rkl2) | 1.477568e-03 | 0.00148 | yes |
| F2 | visc_convergence | diffusive decay rate at N = 64 vs exact | 1.968053e-03 | 0.00197 | yes |
| F2 | cond_convergence | diffusive decay rate at N = 64 vs exact | 5.829588e-04 | 0.000583 | yes |
| F2 | scalar_advect | L1 error after one period, N = 128 | 6.328774e-04 | 0.000633 | yes |
| F2 | sts_time_convergence | order in time of the decay rate (RKL2) | 1.845730e+00 | 1.85 | yes |
| F3 | cond_pl_steady | steady T vs exact (T^(n + 1) linear), Ny = 64 | 2.271482e-05 | 2.27e-05 | yes |
| F3 | cond_sat_steady | steady T vs exact saturated profile, Ny = 64 | 2.384757e-05 | 2.38e-05 | yes |
| F4 | cool_powerlaw | T after every step vs exact (alpha 0.5) | 5.107026e-15 | 5.11e-15 | yes |
| F4 | cool_powerlaw | T after every step vs exact (alpha 1) | 6.772360e-15 | 6.77e-15 | yes |
| F4 | cool_powerlaw | T after every step vs exact (alpha -1) | 3.239631e-13 | 3.24e-13 | yes |
| F4 | cool_broken | T after every step vs exact (broken) | 1.243450e-14 | 1.24e-14 | yes |
| F4 | cool_floor | T after every step vs exact (alpha 0.5) | 3.019807e-14 | 3.02e-14 | yes |
| F5 | dual_cold_compress | max \|K/K0 - 1\| (all snapshots) | 5.838674e-10 | 5.84e-10 | yes |
| F5 | dual_cold_compress | density vs exact pressureless collapse (L1, relative) | 2.337095e-03 | 0.00234 | yes |
| F6 | kol_laminar_transient | amplitude vs U (1 - exp(-(nu k^2 + alpha) t)), all snapshots | 2.651555e-04 | 0.000265 | yes |
| F6 | kol_laminar_steady | amplitude vs the laminar U = F/(nu k^2 + alpha) | 6.335785e-04 | 0.000634 | yes |
| F7 | diffusion_wb_rest | max \|v\|/cs | 2.327702e-15 | 2.33e-15 | yes |
| F7 | sts_wb_rest | diffusion_wb_rest: max \|v\|/cs | 2.040320e-15 | 2.04e-15 | yes |
| F8 | hist_shear_decay | \|eps_num/dE_kin\| vs the stencil difference (k dy)^2/4 | 9.986278e-01 | 0.999 | yes |
| F8 | hist_kolmogorov_eps | settled state: eps_num rate / forcing power | 1.312833e-01 | 0.131 | yes |

## References

[Spitzer1962] Spitzer, L. (1962), Physics of Fully Ionized Gases, Interscience (book).

[Cowie1977] Cowie, L. L. & McKee, C. F. (1977), The evaporation of spherical clouds in a hot gas. I. Classical and saturated mass loss rates, ApJ 211, 135. doi:10.1086/154911

[Brueggen2023] Brüggen, M., Scannapieco, E. & Grete, P. (2023), The Launching of Cold Clouds by Galaxy Outflows. V. The Role of Anisotropic Thermal Conduction, ApJ 951, 113. doi:10.3847/1538-4357/acd63e

[Townsend2009] Townsend, R. H. D. (2009), An Exact Integration Scheme for Radiative Cooling in Hydrodynamical Simulations, ApJS 181, 391. doi:10.1088/0067-0049/181/2/391

[Meyer2014] Meyer, C. D., Balsara, D. S. & Aslam, T. D. (2014), A stabilized Runge-Kutta-Legendre method for explicit super-time-stepping of parabolic and mixed equations, J. Comput. Phys. 257, 594. doi:10.1016/j.jcp.2013.08.021

[Bryan1995] Bryan, G. L., Norman, M. L., Stone, J. M., Cen, R. & Ostriker, J. P. (1995), A piecewise parabolic method for cosmological hydrodynamics, Comput. Phys. Commun. 89, 149. doi:10.1016/0010-4655(94)00191-4

[Strang1968] Strang, G. (1968), On the Construction and Comparison of Difference Schemes, SIAM J. Numer. Anal. 5, 506. doi:10.1137/0705041

