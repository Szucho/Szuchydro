#!/usr/bin/env python3
"""
Thermal validation report for Szuchydro.

Runs the thermal test group (tests/run_tests.py), writes a Markdown report with one section per
sub-group, and draws eight figures from the same run outputs. Every figure recomputes one scalar
that its test also reports, and compares it with the JSON value: a mismatch is an error.

Usage:
    python3 scripts/validation_report.py                      (full thermal run, default paths)
    python3 scripts/validation_report.py --skip-run --workdir validation_runs
    python3 scripts/validation_report.py --selftest           (two quick tests, checks the pipeline)

Relative paths are taken from the repository root.
"""

import argparse, json, os, re, shutil, subprocess, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import run_tests as rt  # noqa: E402  (shared helpers, so the figures use the test formulas)

CASES = rt.CASES
REL_TOL, ABS_TOL, SMALL = 1e-10, 1e-14, 1e-12
FIG_NAMES = {"F1": "F1_decay", "F2": "F2_convergence", "F3": "F3_steady_conduction",
             "F4": "F4_cooling", "F5": "F5_dual_cold_compress", "F6": "F6_kolmogorov_laminar",
             "F7": "F7_wellbalance_diffusion", "F8": "F8_history_budget"}
SUB_ORDER = ["viscosity", "diffusion", "conduction", "kolmogorov", "history", "sts", "cooling",
             "scalars", "dual"]
SUB_TEXT = {
    "viscosity": "Viscosity (nu, nu_b): a shear wave decays at the rate of Equation (1), and the measured "
                 "rate must match it at second order in the grid spacing (N = 16, 32, 64). The diagonal-mode "
                 "check subtracts the inviscid run, which carries the scheme's own numerical damping.",
    "diffusion": "Diffusion with well-balancing: a hydrostatic atmosphere with viscosity and conduction must "
                 "stay at rest to round-off, on uniform, refined (SMR) and adaptive (AMR) grids, with the "
                 "explicit integrator and with RKL2 [Meyer2014].",
    "conduction": "Conduction: entropy modes decay at the rate of Equation (2). Steady conduction with a "
                  "power-law coefficient kappa T^n, n = 2.5 (Equation (3); the Spitzer dependence "
                  "[Spitzer1962]), is compared with the exact solution of the steady ODE. The saturated flux "
                  "(Equation (4)) limits the conductive flux [Cowie1977]; the implementation follows "
                  "[Brueggen2023], and the saturated profile is checked against a shooting solution.",
    "kolmogorov": "Kolmogorov flow: the laminar transient follows Equation (6) with U = F/(nu k^2 + alpha). "
                  "The steady profile is U sin(k y), and the energy budget closes: injected work equals "
                  "friction plus viscous loss.",
    "history": "History output: integrals in history.hst agree with the snapshots to round-off, the "
               "kinetic-energy budget closes to the numerical dissipation of the scheme, and the rates are "
               "integrated every step, independently of the output interval.",
    "sts": "RKL2 super-time-stepping [Meyer2014]: decay rates and the time order match the explicit "
           "integrator, and the stage count follows the condition of Equation (7). The operator splitting "
           "is second order in time [Strang1968].",
    "cooling": "Exact cooling [Townsend2009] with the rate of Equation (5), integrated exactly for "
               "power laws, "
               "a temperature floor and a broken law. The time-step and the Strang splitting order "
               "[Strang1968] are checked, and the energy budget equals the integrated radiated energy.",
    "scalars": "Passive scalars: advection of a profile at second order, consistency with the density, "
               "conservation of the scalar mass, and well-balancing with diffusion.",
    "dual": "Dual energy [Bryan1995]: cold compression keeps the entropy variable exact where the total "
            "energy is dominated by kinetic energy (Equation (8)); the shock detector switches back to the "
            "energy-based pressure at shocks.",
    "invalid": "Invalid input of the thermal modules: the code must stop with a non-zero exit code and a "
               "'Parameter error' message.",
}
EQUATIONS = [
    r"u_x(y,t) = u_0\, e^{-\nu k^2 t}\,\sin(k y)",
    r"\delta s \propto e^{-\chi k^2 t}, \qquad \chi = \kappa/(\rho c_p)",
    r"\mathbf{q}_{\rm S} = -\kappa(T)\nabla T, \qquad \kappa(T) = \kappa_0 T^{n}, \quad n = \tfrac{5}{2}",
    r"|q| = \frac{|q_{\rm S}|\, q_{\rm sat}}{q_{\rm sat} + |q_{\rm S}|}, "
    r"\qquad q_{\rm sat} = 6\,\rho\, T^{3/2}",
    r"\frac{dT}{dt} = -(\gamma - 1)\,\rho\,\Lambda(T)",
    r"u(y,t) = U\bigl[1 - e^{-(\nu k^2 + \alpha)t}\bigr]\sin(k y), \qquad U = \frac{F}{\nu k^2 + \alpha}",
    r"\frac{s^2 + s - 2}{4} \ge r, \qquad r = \frac{\Delta t}{\Delta t_{\rm diff}}",
    r"p_K = (\rho K)\,\rho^{\gamma - 1}, \qquad p_E = (\gamma - 1)\left(E - \tfrac{1}{2}\rho v^2\right)",
]
REFERENCES = [
    "[Spitzer1962] Spitzer, L. (1962), Physics of Fully Ionized Gases, Interscience (book).",
    "[Cowie1977] Cowie, L. L. & McKee, C. F. (1977), The evaporation of spherical clouds in a hot gas. I. "
    "Classical and saturated mass loss rates, ApJ 211, 135. doi:10.1086/154911",
    "[Brueggen2023] Brüggen, M., Scannapieco, E. & Grete, P. (2023), The Launching of Cold Clouds by Galaxy "
    "Outflows. V. The Role of Anisotropic Thermal Conduction, ApJ 951, 113. doi:10.3847/1538-4357/acd63e",
    "[Townsend2009] Townsend, R. H. D. (2009), An Exact Integration Scheme for Radiative Cooling in "
    "Hydrodynamical Simulations, ApJS 181, 391. doi:10.1088/0067-0049/181/2/391",
    "[Meyer2014] Meyer, C. D., Balsara, D. S. & Aslam, T. D. (2014), "
    "A stabilized Runge-Kutta-Legendre method "
    "for explicit super-time-stepping of parabolic and mixed equations, J. Comput. Phys. 257, 594. "
    "doi:10.1016/j.jcp.2013.08.021",
    "[Bryan1995] Bryan, G. L., Norman, M. L., Stone, J. M., Cen, R. & Ostriker, J. P. (1995), A piecewise "
    "parabolic method for cosmological hydrodynamics, Comput. Phys. Commun. 89, 149. "
    "doi:10.1016/0010-4655(94)00191-4",
    "[Strang1968] Strang, G. (1968), On the Construction and Comparison of Difference Schemes, "
    "SIAM J. Numer. "
    "Anal. 5, 506. doi:10.1137/0705041",
]
SUB_FIGS = {"viscosity": ["F1", "F2"], "conduction": ["F3"], "cooling": ["F4"], "dual": ["F5"],
            "kolmogorov": ["F6"], "diffusion": ["F7"], "history": ["F8"]}


def fmt(v):
    #3 significant digits; integers and strings as they are
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "%.3g" % float(v)
    return str(v)


def md_escape(s):
    #a pipe inside a table cell would start a new column
    return str(s).replace("|", "\\|")


def variant_outdir(workdir, base, overrides):
    #the folder run_tests.run_variant writes to: '<base>__<last words>_out'
    tag = "_".join(v.split()[-1] for v in overrides)
    return os.path.join(workdir, f"{base}__{tag}_out")


def case_outdir(workdir, base):
    #the folder named by the 'outdir' line of the case file (run_case)
    out = None
    for line in open(os.path.join(CASES, base + ".txt")):
        parts = line.split("#")[0].split()
        if len(parts) == 2 and parts[0] == "outdir":
            out = os.path.join(workdir, parts[1])
    return out


def load_frames(outdir):
    #frames of a run, or None when the run is missing (the figure is then skipped)
    if outdir is None or not os.path.isfile(os.path.join(outdir, "grid.bin")):
        return None
    fr = rt.read_frames(os.path.join(outdir, "grid.bin"))
    return fr if fr else None


def need(figure, *frame_sets):
    #None if any needed run is missing, after a printed warning
    for fs in frame_sets:
        if fs is None:
            print(f"  warning: {figure} skipped, outputs missing (run the tests for its group first)")
            return False
    return True


def run_suite(exe_path, group, json_path, workdir, extra_args = None):
    #one run of tests/run_tests.py from the repository root; returns its return code and last lines
    cmd = [sys.executable, os.path.join(ROOT, "tests", "run_tests.py"), "--exe", exe_path,
           "--workdir", workdir, "--json", json_path]
    cmd += (["--group", group] if group else []) + (extra_args or [])
    print("running: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd = ROOT, capture_output = True, text = True)
    lines = (r.stdout + r.stderr).splitlines()
    print("\n".join(lines[-6:]))
    if r.returncode not in (0, 1) or not os.path.isfile(json_path):
        sys.exit(f"run_tests.py failed (exit code {r.returncode}), no results written")
    return r.returncode


def load_json(path):
    with open(path) as f:
        return json.load(f)


def add_legend(ax, size = 8):
    #a legend only where the panel has labelled curves (a panel can be empty in a partial run)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize = size)


def plt_mod():
    #matplotlib is imported here, not at module import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_fig(fig, figdir, key):
    plt = plt_mod()
    os.makedirs(figdir, exist_ok = True)
    base = os.path.join(figdir, FIG_NAMES[key])
    fig.savefig(base + ".png", dpi = 300)
    fig.savefig(base + ".pdf")
    plt.close(fig)
    print(f"  wrote {base}.png and .pdf")


def comp(test, label, value):
    #one consistency pair: the figure's own value, to be compared with the JSON check
    return {"test": test, "label": label, "value": float(value)}


def decay_series(frames, field, gamma = 1.4):
    #amplitude of a mode relative to its first snapshot, against time
    a0 = rt.mode_amplitude(frames[0], field, gamma)
    t = np.array([fr[0] for fr in frames])
    return t, np.array([rt.mode_amplitude(fr, field, gamma)/a0 for fr in frames])


def F1_decay(workdir, figdir):
    k2 = (2.0*np.pi)**2
    runs = [("visc", "visc_shear_decay", "u", 0.01, "explicit"),
            ("cond", "cond_entropy_mode", "s", 0.01, "explicit"),
            ("sts_u", "sts_shear_decay", "u", 0.4, "RKL2"),
            ("sts_s", "sts_entropy_mode", "s", 0.02, "RKL2")]
    data = {k: load_frames(case_outdir(workdir, b)) for k, b, *_ in runs}
    if all(v is None for v in data.values()):
        print("  warning: F1 skipped, no decay outputs in the work directory")
        return None
    for k, b, *_ in runs:
        if data[k] is None:
            print(f"  warning: F1 curve {b} skipped, outputs missing")
    plt = plt_mod()
    fig, axes = plt.subplots(1, 2, figsize = (10, 4.2))
    colors = {"visc": "C0", "sts_u": "C1", "cond": "C2", "sts_s": "C3"}
    sym = {"u": r"\nu", "s": r"\chi"}  # the coefficient of each field's decay law
    panels = ((axes[0], ("visc", "sts_u"), r"shear wave, $e^{-\nu k^2 t}$"),
              (axes[1], ("cond", "sts_s"), r"entropy mode, $e^{-\chi k^2 t}$"))
    comps = []
    for ax, group, title in panels:
        for key, base, field, coeff, integ in runs:
            if key not in group or data[key] is None:
                continue
            frames = data[key]
            col = colors[key]
            t, amp = decay_series(frames, field)
            ax.plot(t, np.exp(-coeff*k2*t), "-", lw = 1.0, color = col,
                    label = "exact " + r"$e^{-" + sym[field] + r" k^2 t}$" + f" ({integ})")
            ax.plot(t, amp, "o", ms = 3, color = col, label = f"numerical, {base}")
            rate = rt.decay_rate(frames, field, 1.4)
            err = abs(rate/(coeff*k2) - 1.0)
            if key == "visc":
                comps.append(comp("visc_shear_decay", "shear decay rate vs exp(-nu k^2 t)", err))
            elif key == "cond":
                comps.append(comp("cond_entropy_mode", "entropy-mode decay rate vs exp(-chi k^2 t)", err))
            else:
                comps.append(comp(base, "decay rate vs exact (rkl2)", err))
        ax.set_yscale("log")
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"$A(t)/A(0)$")
        ax.set_title(title)
        ax.grid(ls = ":", alpha = 0.5)
        add_legend(ax, 7)
    fig.suptitle("mode decay: markers numerical, solid lines exact")
    fig.tight_layout()
    save_fig(fig, figdir, "F1")
    return comps


def F2_convergence(workdir, figdir):
    k2d = 2.0*(2.0*np.pi)**2  # diagonal mode: k^2 = 2 (2 pi)^2
    ns = [16, 32, 64]
    # diffusive decay rate of the diagonal mode, inviscid run subtracted (as in the test)
    def diff_rate(base, key, c, field, n):
        fv = load_frames(variant_outdir(workdir, base, [f"Nx {n}", f"Ny {n}", f"{key} {c}"]))
        fi = load_frames(variant_outdir(workdir, base, [f"Nx {n}", f"Ny {n}", f"{key} 0.0"]))
        if fv is None or fi is None:
            return None
        return rt.decay_rate(fv, field, 1.4, 1, diag = True) - rt.decay_rate(fi, field, 1.4, 1, diag = True)
    series = {}
    for base, key, field in (("visc_convergence", "viscosity_nu", "u"),
                             ("cond_convergence", "conduction_chi", "s")):
        rates = [diff_rate(base, key, 0.01, field, n) for n in ns]
        if any(r is None for r in rates):
            print(f"  warning: F2 curve {base} skipped, outputs missing")
            continue
        series[base] = [abs(r/(0.01*k2d) - 1.0) for r in rates]
    # sts_time_convergence: decay-rate differences between successive cfl values
    sts = [load_frames(variant_outdir(workdir, "sts_time_convergence", [f"cfl {c}"]))
           for c in ("0.4", "0.2", "0.1")]
    if all(f is not None for f in sts):
        r = [rt.decay_rate(f, "u", 1.4) for f in sts]
        series["sts_time_convergence"] = [abs(r[0] - r[1]), abs(r[1] - r[2])]
    # scalar_advect: L1 error after one period
    sc = []
    for N in (32, 64, 128):
        fr = load_frames(variant_outdir(workdir, "scalar_advect", [f"Nx {N}", f"Ny {N//2}"]))
        if fr is None:
            sc = None
            break
        ex = rt.read_extra(variant_outdir(workdir, "scalar_advect", [f"Nx {N}", f"Ny {N//2}"]), fr)
        flat = lambda f, e: np.concatenate([a.ravel() for a in rt.scalar_fields(f, e)[0]])
        sc.append(float(np.mean(np.abs(flat(fr[-1], ex[-1]) - flat(fr[0], ex[0])))))
    if sc is not None:
        series["scalar_advect"] = sc
    if not series:
        print("  warning: F2 skipped, no convergence outputs")
        return None
    plt = plt_mod()
    fig, (axl, axr) = plt.subplots(1, 2, figsize = (10, 4.4))
    comps = []
    if "visc_convergence" in series:
        axl.loglog(ns, series["visc_convergence"], "o-", color = "C0",
                   label = r"$\nu$ (visc_convergence)")
        comps.append(comp("visc_convergence", "diffusive decay rate at N = 64 vs exact",
                          series["visc_convergence"][2]))
    if "cond_convergence" in series:
        axl.loglog(ns, series["cond_convergence"], "s-", color = "C1",
                   label = r"$\chi$ (cond_convergence)")
        comps.append(comp("cond_convergence", "diffusive decay rate at N = 64 vs exact",
                          series["cond_convergence"][2]))
    if "scalar_advect" in series:
        axl.loglog([32, 64, 128], series["scalar_advect"], "^-", color = "C2",
                   label = "scalar advection (scalar_advect)")
        comps.append(comp("scalar_advect", "L1 error after one period, N = 128", series["scalar_advect"][2]))
    # slope -2 guide, anchored at the first point of the first available N series
    first = next((series[k][0] for k in ("visc_convergence", "cond_convergence", "scalar_advect")
                  if k in series), None)
    if first is not None:
        ng = np.array([16.0, 128.0])
        axl.loglog(ng, first*(ng/16.0)**-2.0, "k:", label = "slope $-2$")
    axl.set_xlabel("$N$ (cells per direction)")
    axl.set_ylabel("error")
    axl.set_title("error vs $N$")
    axl.grid(ls = ":", alpha = 0.5)
    add_legend(axl, 7)
    if "sts_time_convergence" in series:
        d = series["sts_time_convergence"]
        axr.loglog([0.2, 0.1], d, "d-", color = "C3", label = "RKL2 (sts_time_convergence)")
        comps.append(comp("sts_time_convergence", "order in time of the decay rate (RKL2)",
                          float(np.log2(d[0]/d[1])) if d[0] > 0 and d[1] > 0 else 0.0))
        cf = np.array([0.1, 0.2])
        axr.loglog(cf, d[0]*(cf/0.2)**2.0, "k:", label = "slope $+2$")
    axr.set_xlabel("cfl")
    axr.set_ylabel(r"$|\Delta \mu|$ of the decay rate $\mu$")
    axr.set_title("RKL2 in time: difference vs cfl")
    axr.grid(ls = ":", alpha = 0.5)
    add_legend(axr, 7)
    fig.tight_layout()
    save_fig(fig, figdir, "F2")
    return comps


def steady_T_profile(frames, N, ftype):
    #T(y) of a steady run, x-averaged, with the exact comparison of the test
    x, y, Q = rt.stitch(frames[-1])
    rho, u, v, p = rt.primitives(Q, 1.4)
    T = (p/rho).mean(axis=0)
    return y, T


def F3_steady_conduction(workdir, figdir):
    pl = {N: load_frames(variant_outdir(workdir, "cond_pl_steady", [f"Ny {N}"])) for N in (32, 64, 128)}
    sat = {N: load_frames(variant_outdir(workdir, "cond_sat_steady", [f"Ny {N}"])) for N in (16, 32, 64)}
    if not need("F3", pl[64], sat[64]):
        return None
    plt = plt_mod()
    fig, axes = plt.subplots(1, 2, figsize = (10, 4.2))
    comps = []
    # power law: exact T(y) of the test (m = 3.5)
    y, T = steady_T_profile(pl[64], 64, "pl")
    dy, m = 1.0/64, 3.5
    exact = (1.0 + (2.0**m - 1.0)*(y + 0.5*dy)/(1.0 + dy))**(1.0/m)
    comps.append(comp("cond_pl_steady", "steady T vs exact (T^(n + 1) linear), Ny = 64",
                      float(np.max(np.abs(T - exact)))))
    axes[0].plot(y, exact, "-", label = "exact (power law)")
    axes[0].plot(y, T, "o", ms = 3, label = "Ny = 64")
    axes[0].set_title(r"cond_pl_steady: $\kappa T^{n}$, $n = 2.5$")
    # saturated: exact profile of saturated_steady_profile at the test's N = 64
    y, T = steady_T_profile(sat[64], 64, "sat")
    _, ys, Ts = rt.saturated_steady_profile(64)
    comps.append(comp("cond_sat_steady", "steady T vs exact saturated profile, Ny = 64",
                      float(np.max(np.abs(T - np.interp(y, ys, Ts))))))
    axes[1].plot(ys, Ts, "-", label = "exact (saturated)")
    axes[1].plot(y, T, "o", ms = 3, label = "Ny = 64")
    axes[1].set_title("cond_sat_steady: saturated flux")
    for ax in axes:
        ax.set_xlabel("y")
        ax.set_ylabel(r"$T$")
        ax.grid(ls = ":", alpha = 0.5)
        add_legend(ax, 8)
    fig.suptitle("steady conduction profiles")
    fig.tight_layout()
    save_fig(fig, figdir, "F3")
    return comps


COOL_CASES = [
    ("cool_powerlaw", [], "alpha 0.5", [(0.01, 79.05694150420949, 0.5)],
     "T after every step vs exact (alpha 0.5)"),
    ("cool_powerlaw", ["cool_alpha 1.0", "cool_lambda0 2500.0", "cool_tfloor 1e-10"], "alpha 1",
     [(1e-10, 2.5e-7, 1.0)], "T after every step vs exact (alpha 1)"),
    ("cool_powerlaw", ["cool_alpha -1.0", "cool_lambda0 6350.0"], "alpha -1",
     [(0.01, 635000.0, -1.0)], "T after every step vs exact (alpha -1)"),
    ("cool_broken", [], "broken", [(1.0, 40.0, 0.5), (0.01, 0.4, 1.0)],
     "T after every step vs exact (broken)"),
    ("cool_floor", [], "floor", [(0.01, 15.811388300841898, 0.5)], "T after every step vs exact (alpha 0.5)"),
]


TAG_TEX = {"alpha 0.5": r"$\alpha = 0.5$", "alpha 1": r"$\alpha = 1$", "alpha -1": r"$\alpha = -1$"}


def F4_cooling(workdir, figdir):
    runs = []
    for base, extra, tag, seg, label in COOL_CASES:
        fr_dir = variant_outdir(workdir, base, extra)
        if not os.path.isfile(os.path.join(fr_dir, "history.hst")):
            fr_dir = None
        runs.append((base, tag, seg, label, fr_dir))
    if all(r[4] is None for r in runs):
        print("  warning: F4 skipped, cooling outputs missing")
        return None
    plt = plt_mod()
    fig, axes = plt.subplots(1, 3, figsize = (12, 4.0), sharey = False)
    comps = []
    panels = {"cool_powerlaw": 0, "cool_broken": 1, "cool_floor": 2}
    for base, tag, seg, label, od in runs:
        if od is None:
            print(f"  warning: F4 curve {base} ({tag}) skipped, outputs missing")
            continue
        h = rt.read_hist(od)
        T = 0.4*h["Eint"]/h["mass"]
        Te = np.array([rt.cooling_temperature(t, 10.0, seg) for t in h["t"]])
        err = float(np.max(np.abs(T/Te - 1.0)))
        ax = axes[panels[base]]
        tt = np.linspace(0.0, h["t"][-1], 400)
        tex = TAG_TEX.get(tag, tag)
        ax.plot(tt, [rt.cooling_temperature(t, 10.0, seg) for t in tt], "-", lw = 1,
                label = f"exact, {tex}")
        ax.plot(h["t"], T, "o", ms = 2.5, label = f"numerical, {TAG_TEX.get(tag, tag)}")
        comps.append(comp(base, label, err))
    for ax, title in zip(axes, ["cool_powerlaw", "cool_broken", "cool_floor"]):
        ax.set_title(title)
        ax.set_xlabel("t")
        ax.set_ylabel(r"$T$")
        ax.grid(ls = ":", alpha = 0.5)
        add_legend(ax, 7)
    fig.suptitle("exact cooling: $T(t)$ vs the analytic solution")
    fig.tight_layout()
    save_fig(fig, figdir, "F4")
    return comps


def F5_dual_cold_compress(workdir, figdir):
    od = variant_outdir(workdir, "dual_cold_compress", [])
    fr = load_frames(od)
    if not need("F5", fr) or not os.path.isfile(os.path.join(od, "extra.bin")):
        return None
    ex = rt.read_extra(od, fr)
    dK = max(float(np.max(np.abs(pk/(1e-8*r**1.4) - 1))) for f, e in zip(fr, ex)
             for r, pk, pe, pu in rt.dual_fields(f, e))
    x, Q, K = rt.x_line(fr[-1], ex[-1])
    l1 = float(np.mean(np.abs(Q[:, 0]/rt.pressureless_rho(x, fr[-1][0]) - 1)))
    comps = [comp("dual_cold_compress", "max |K/K0 - 1| (all snapshots)", dK),
             comp("dual_cold_compress", "density vs exact pressureless collapse (L1, relative)", l1)]
    # midplane row of the final snapshot: pressure from K and from E (global cell order)
    extras = [np.stack([pk, pe], axis = -1) for r, pk, pe, pu in rt.dual_fields(fr[-1], ex[-1])]
    G = rt.global_cells(fr[-1], extras)
    b0, blocks = fr[-1][1][0], fr[-1][1]
    dx, dy = (b0[4] - b0[3])/b0[7], (b0[6] - b0[5])/b0[8]
    x0, y0 = min(b[3] for b in blocks), min(b[5] for b in blocks)
    j = G.shape[1]//2
    xs = x0 + (np.arange(G.shape[0]) + 0.5)*dx
    rho = G[:, j, 0]
    t_k = G[:, j, 4]/rho
    t_e = G[:, j, 5]/rho
    t_ex = 1e-8*rt.pressureless_rho(xs, fr[-1][0])**0.4
    plt = plt_mod()
    fig, ax = plt.subplots(figsize = (6.6, 4.4))
    good = t_e > 0
    ax.semilogy(xs, t_k, "o", ms = 2.5, color = "C0", zorder = 3, label = r"$T$ from $K$ (dual energy)")
    n_drop = int(np.sum(~good))
    ax.semilogy(xs[good], t_e[good], "x", ms = 3.5, color = "C1", zorder = 3,
                label = f"$T$ from $E$ (missing where $p_E \\leq 0$: {n_drop} of {good.size} cells)")
    ax.semilogy(xs, t_ex, "-", color = "k", lw = 0.9, zorder = 5,
                label = r"exact $10^{-8}\rho_{\rm exact}^{0.4}$")
    ax.set_xlabel("$x$ (midplane row)")
    ax.set_ylabel(r"$T = p/\rho$")
    ax.set_title(f"cold compression at $t = {fr[-1][0]:.3g}$")
    ax.grid(ls = ":", alpha = 0.5)
    add_legend(ax, 8)
    fig.tight_layout()
    save_fig(fig, figdir, "F5")
    return comps


def F6_kolmogorov_laminar(workdir, figdir):
    nu, al, f, k = 0.01, 0.1, 0.01, 2.0*np.pi
    lam = nu*k*k + al
    uinf = f/lam
    tr = load_frames(case_outdir(workdir, "kol_laminar_transient"))
    st = load_frames(case_outdir(workdir, "kol_laminar_steady"))
    if not need("F6", tr, st):
        return None
    worst = max(abs(rt.kol_amplitude(fr)/(uinf*(1.0 - np.exp(-lam*fr[0]))) - 1.0) for fr in tr[1:])
    err = abs(rt.kol_amplitude(st[-1])/uinf - 1.0)
    comps = [comp("kol_laminar_transient",
                  "amplitude vs U (1 - exp(-(nu k^2 + alpha) t)), all snapshots", worst),
             comp("kol_laminar_steady", "amplitude vs the laminar U = F/(nu k^2 + alpha)", err)]
    plt = plt_mod()
    fig, axes = plt.subplots(1, 2, figsize = (10, 4.2))
    t = np.array([fr[0] for fr in tr])
    amp = np.array([rt.kol_amplitude(fr) for fr in tr])
    tt = np.linspace(0.0, t[-1], 300)
    axes[0].plot(tt, uinf*(1.0 - np.exp(-lam*tt)), "-", label = r"$U(1 - e^{-(\nu k^2 + \alpha) t})$")
    axes[0].plot(t, amp, "o", ms = 3, label = "numerical amplitude")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel(r"amplitude of $\sin(k y)$ mode of $u$")
    axes[0].set_title("transient")
    x, y, Q = rt.stitch(st[-1])
    u = (Q[1]/Q[0]).mean(axis = 0)
    dy = y[1] - y[0]
    ph = 2.0*np.pi*(y - y[0] + 0.5*dy)/(y[-1] - y[0] + dy)
    axes[1].plot(y, uinf*np.sin(ph), "-", label = r"$U\sin(k y)$")
    axes[1].plot(y, u, "o", ms = 3, label = f"numerical, t = {st[-1][0]:.3g}")
    axes[1].set_xlabel("y")
    axes[1].set_ylabel("x-averaged u")
    axes[1].set_title("steady profile")
    for ax in axes:
        ax.grid(ls = ":", alpha = 0.5)
        add_legend(ax, 8)
    fig.suptitle("Kolmogorov flow, laminar regime")
    fig.tight_layout()
    save_fig(fig, figdir, "F6")
    return comps


def max_mach(frame, gamma = 1.4):
    #largest |v|/cs of a snapshot, the quantity the well-balancing tests report
    x, y, Q = rt.stitch(frame)
    rho, u, v, p = rt.primitives(Q, gamma)
    return float(np.max(np.hypot(u, v)/np.sqrt(gamma*p/rho)))


def F7_wellbalance_diffusion(workdir, figdir):
    cases = ["diffusion_wb_rest", "diffusion_wb_smr", "diffusion_wb_amr"]
    curves = []
    for c in cases:
        curves.append((c + " (explicit)", load_frames(case_outdir(workdir, c))))
        curves.append((c + " (rkl2)", load_frames(variant_outdir(workdir, c, ["diffusion_integrator rkl2"]))))
    if all(fr is None for _, fr in curves):
        print("  warning: F7 skipped, well-balancing outputs missing")
        return None
    plt = plt_mod()
    fig, ax = plt.subplots(figsize = (7.0, 4.6))
    comps = []
    for label, fr in curves:
        if fr is None:
            print(f"  warning: F7 curve {label} skipped, outputs missing")
            continue
        t = np.array([f[0] for f in fr])
        mach = np.array([max_mach(f) for f in fr])
        comps_last = mach[-1]
        keep = (t > 0) & (mach > 0)  # t = 0 is exactly zero: not drawn
        if np.any(keep):
            ax.semilogy(t[keep], mach[keep], "o-", ms = 3, lw = 0.8, label = label)
        if label == "diffusion_wb_rest (explicit)":
            comps.append(comp("diffusion_wb_rest", "max |v|/cs", comps_last))
        if label == "diffusion_wb_rest (rkl2)":
            comps.append(comp("sts_wb_rest", "diffusion_wb_rest: max |v|/cs", comps_last))
    ax.axhline(1e-12, color = "k", ls = "--", lw = 0.8, label = r"test limit $10^{-12}$")
    ax.set_xlabel("snapshot time $t$ (the $t = 0$ snapshot is exactly zero and not drawn)")
    ax.set_ylabel(r"$\max |v|/c_s$")
    ax.set_title("well-balancing with diffusion (at rest)")
    ax.grid(ls = ":", alpha = 0.5)
    add_legend(ax, 7)
    fig.tight_layout()
    save_fig(fig, figdir, "F7")
    return comps


def F8_history_budget(workdir, figdir):
    hs = load_hist_or_none(case_outdir(workdir, "hist_shear_decay"))
    hk = load_hist_or_none(case_outdir(workdir, "hist_kolmogorov_eps"))
    if not need("F8", hs, hk):
        return None
    dek = hs["Ekin"][-1] - hs["Ekin"][0]
    pred = (2.0*np.pi/64.0)**2/4.0
    e = abs(hs["eps_num"][-1]/dek)/pred
    m = hk["t"] >= 24.0
    ts = hk["t"][m]
    rate = (hk["eps_num"][m][-1] - hk["eps_num"][m][0])/(ts[-1] - ts[0])
    q = float(rate/float(np.mean(hk["P_force"][m])))
    comps = [comp("hist_shear_decay", "|eps_num/dE_kin| vs the stencil difference (k dy)^2/4", e),
             comp("hist_kolmogorov_eps", "settled state: eps_num rate / forcing power", q)]
    plt = plt_mod()
    fig, axes = plt.subplots(1, 2, figsize = (10, 4.2))
    ax = axes[0]
    ax.plot(hs["t"], -(hs["Ekin"] - hs["Ekin"][0]), "-", label = r"$-(E_{\rm kin}(t) - E_{\rm kin}(0))$")
    ax.plot(hs["t"], hs["int_D_visc"], "--", label = r"$\int D_{\rm visc}$")
    ax.plot(hs["t"], hs["eps_num"], ":", label = r"$\varepsilon_{\rm num}$")
    ax.set_title("hist_shear_decay")
    ax = axes[1]
    ax.plot(hk["t"], hk["int_P_force"], "-", label = r"injected $\int P_{\rm force}$")
    if "int_D_drag" in hk:
        ax.plot(hk["t"], hk["int_D_drag"], "-.", label = r"drag $\int D_{\rm drag}$")
    ax.plot(hk["t"], hk["int_D_visc"], "--", label = r"viscous $\int D_{\rm visc}$")
    ax.plot(hk["t"], hk["eps_num"], ":", label = r"$\varepsilon_{\rm num}$")
    ax.set_title("hist_kolmogorov_eps")
    for ax in axes:
        ax.set_xlabel("t")
        ax.set_ylabel("cumulative energy")
        ax.grid(ls = ":", alpha = 0.5)
        add_legend(ax, 8)
    fig.suptitle("kinetic-energy budget from history.hst")
    fig.tight_layout()
    save_fig(fig, figdir, "F8")
    return comps


def load_hist_or_none(outdir):
    if outdir is None or not os.path.isfile(os.path.join(outdir, "history.hst")):
        return None
    return rt.read_hist(outdir)


FIGURES = [("F1", F1_decay), ("F2", F2_convergence), ("F3", F3_steady_conduction), ("F4", F4_cooling),
           ("F5", F5_dual_cold_compress), ("F6", F6_kolmogorov_laminar),
           ("F7", F7_wellbalance_diffusion), ("F8", F8_history_budget)]


def matches(a, b):
    #relative 1e-10 against the JSON value, absolute 1e-14 when that value is below 1e-12
    if abs(b) < SMALL:
        return abs(a - b) <= ABS_TOL
    return abs(a - b) <= REL_TOL*abs(b)


def consistency(figure_comps, results):
    #compare every figure's recomputed scalar with the JSON check of the same test and label
    checks = {(c["test"], c["label"]): c["value"] for c in results["checks"]}
    rows = []
    for key, comps in figure_comps.items():
        for c in comps:
            jv = checks.get((c["test"], c["label"]))
            if jv is None:
                rows.append((key, c, None, "not run"))
                print(f"  {key}: {c['test']} / {c['label']}: not in the results, not compared")
                continue
            if not isinstance(jv, (int, float)) or not matches(c["value"], float(jv)):
                raise RuntimeError(f"consistency check failed: figure {key}, test {c['test']}, "
                                   f"label '{c['label']}': script {c['value']!r} vs JSON {jv!r}")
            rows.append((key, c, float(jv), "yes"))
            print(f"  {key}  {c['test']:24s} {c['label']:58s} script {c['value']:.6e}  "
                  f"JSON {float(jv):.6e}  ok")
    return rows


def sub_of(test):
    #the sub-group a test belongs to (invalid-input tests of the thermal modules form their own section)
    for sub in SUB_ORDER:
        if test in rt.GROUPS[sub]:
            return sub
    return "invalid" if test in rt.GROUPS["thermal"] else "other"


def rel_link(path, out_path):
    return os.path.relpath(path, os.path.dirname(out_path)).replace(os.sep, "/")


def write_report(out_path, results, rows, figs_ok, figdir, cmd_text):
    sections = SUB_ORDER + ["invalid", "other"]
    tests_by = {s: [] for s in sections}
    checks_by = {s: [] for s in sections}
    for t in results["tests"]:
        tests_by[sub_of(t["test"])].append(t)
    for c in results["checks"]:
        checks_by[sub_of(c["test"])].append(c)
    L = ["# Thermal validation report", ""]
    L += ["Szuchydro thermal test group: viscosity, diffusion, conduction, Kolmogorov flow, history output, "
          "RKL2 super-time-stepping, exact cooling, passive scalars and dual energy. Each check compares a "
          "numerical result with an exact or reference solution, or with a conservation law, and records the "
          "measured value and the limit it must meet. The figures are drawn from the same run "
          "outputs, and each "
          "figure's own scalar is compared with the test value (see the consistency table).", ""]
    L += ["Regenerate with:", "", "```", cmd_text, "```", ""]
    L += ["## Governing relations", ""]
    for k, eq in enumerate(EQUATIONS, 1):
        L += [f"$$ {eq} \\tag{{{k}}} $$", ""]
    L += ["## Summary", "", "| sub-group | tests | checks | passed |", "|---|---|---|---|"]
    tot = [0, 0, 0]
    for s in sections:
        if not tests_by[s]:
            continue
        n_c = len(checks_by[s])
        n_p = sum(1 for c in checks_by[s] if c["pass"])
        n_t = len(tests_by[s])
        tot = [tot[0] + n_t, tot[1] + n_c, tot[2] + n_p]
        L.append(f"| {s} | {n_t} | {n_c} | {n_p} |")
    L.append(f"| **total** | {tot[0]} | {tot[1]} | {tot[2]} |")
    L.append("")
    for s in sections:
        if not tests_by[s]:
            continue
        L += [f"## {s.capitalize()}", "", SUB_TEXT[s], ""]
        for key in SUB_FIGS.get(s, []):
            if figs_ok.get(key):
                png = rel_link(os.path.join(figdir, FIG_NAMES[key] + ".png"), out_path)
                L += [f"![{key}: {FIG_NAMES[key]}]({png})", ""]
        failed = [t["test"] for t in tests_by[s] if not t["pass"]]
        L += [f"Tests: {len(tests_by[s])}, failed: {', '.join(failed) if failed else 'none'}.", ""]
        L += ["| test | check | value | need | pass |", "|---|---|---|---|---|"]
        for c in checks_by[s]:
            L.append(f"| {md_escape(c['test'])} | {md_escape(c['label'])} | {fmt(c['value'])} | "
                     f"{md_escape(c['need'])} | {'yes' if c['pass'] else 'NO'} |")
        L.append("")
    L += ["## Figure consistency", "",
          "Each figure recomputes one scalar from its run outputs, with the formula of the test, and it must "
          "match the JSON value to 1e-10 relative (1e-14 absolute below 1e-12).", "",
          "| figure | test | check | script | JSON | match |", "|---|---|---|---|---|---|"]
    for key, c, jv, ok in rows:
        js = "not run" if jv is None else fmt(jv)
        L.append(f"| {key} | {md_escape(c['test'])} | {md_escape(c['label'])} | {c['value']:.6e} | "
                 f"{js} | {'yes' if ok == 'yes' else ok} |")
    L.append("")
    missing = [k for k, _ in FIGURES if not figs_ok.get(k)]
    if missing:
        L += ["Figures not drawn in this run (their outputs are not in the work directory): "
              + ", ".join(missing) + ".", ""]
    L += ["## References", ""]
    for ref in REFERENCES:
        L += [ref, ""]
    os.makedirs(os.path.dirname(out_path), exist_ok = True)
    with open(out_path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"report written to {out_path}")


def build(workdir, results, out_path, figdir, cmd_text):
    figs_ok, comps = {}, {}
    for key, fn in FIGURES:
        print(f"{key}:")
        c = fn(workdir, figdir)
        figs_ok[key] = c is not None and os.path.isfile(os.path.join(figdir, FIG_NAMES[key] + ".png"))
        if c:
            comps[key] = c
    print("consistency (figure scalar vs JSON check):")
    rows = consistency(comps, results)
    write_report(out_path, results, rows, figs_ok, figdir, cmd_text)
    return figs_ok, rows


def parse_check_rows(text):
    #check rows of the report: five cells, the last one yes or NO; '\|' inside a cell is a pipe
    out = []
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip().replace("\\|", "|") for c in
                 re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if len(cells) == 5 and cells[4] in ("yes", "NO"):
            out.append(tuple(cells))
    return out


def selftest_run(exe, tmp):
    #two quick tests into one work directory, merged results, then the same checks as a full run
    wd = os.path.join(tmp, "runs")
    os.makedirs(wd)
    j1, j2 = os.path.join(tmp, "part1.json"), os.path.join(tmp, "part2.json")
    run_suite(exe, None, j1, wd, ["-k", "cool_powerlaw"])
    run_suite(exe, None, j2, wd, ["-k", "visc_shear_decay"])
    a, b = load_json(j1), load_json(j2)
    merged = {"tests": a["tests"] + b["tests"], "checks": a["checks"] + b["checks"]}
    with open(os.path.join(wd, "results.json"), "w") as f:
        json.dump(merged, f, indent = 2)
    out = os.path.join(tmp, "validation_thermal.md")
    figdir = os.path.join(tmp, "figures")
    problems = []
    try:
        figs_ok, rows = build(wd, merged, out, figdir, "python3 scripts/validation_report.py --selftest")
    except RuntimeError as e:
        print("ERROR: " + str(e))
        return 1
    with open(out) as f:
        table = parse_check_rows(f.read())
    expect = sorted((c["test"], c["label"], fmt(c["value"]),
                     str(c["need"]), "yes" if c["pass"] else "NO") for c in merged["checks"])
    if sorted(table) != expect:
        problems.append(f"report table: {len(table)} rows, expected {len(expect)} identical rows")
    for key in ("F1", "F4"):
        for ext in ("png", "pdf"):
            p = os.path.join(figdir, FIG_NAMES[key] + "." + ext)
            if not os.path.isfile(p):
                problems.append(f"missing figure file {p}")
    if not any(r[3] == "yes" for r in rows):
        problems.append("no figure comparison was made")
    print(f"\nselftest: {len(table)} table rows checked against {len(expect)} JSON checks")
    print(f"selftest: figures drawn: {[k for k, v in figs_ok.items() if v]}")
    print(f"selftest: work directory {wd}, report {out}")
    if problems:
        print("SELFTEST FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("SELFTEST PASSED")
    return 0


def selftest(exe, keep = False):
    #the temporary directory is removed afterwards, pass or fail, unless keep is set
    tmp = tempfile.mkdtemp(prefix = "validation_selftest_")
    try:
        return selftest_run(exe, tmp)
    finally:
        if keep:
            print(f"selftest: temporary directory kept at {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors = True)


def main():
    ap = argparse.ArgumentParser(description = "Thermal validation report (Markdown and figures)")
    ap.add_argument("--exe", default = "build/szuchydro", help = "executable (repo-relative or absolute)")
    ap.add_argument("--group", default = "thermal", help = "test group for run_tests.py")
    ap.add_argument("--workdir", default = "validation_runs", help = "run outputs and results.json")
    ap.add_argument("--out", default = "docs/validation_thermal.md", help = "Markdown report")
    ap.add_argument("--figdir", default = "docs/figures/validation", help = "figure folder")
    ap.add_argument("--skip-run", action = "store_true", help = "reuse the work directory and results.json")
    ap.add_argument("--selftest", action = "store_true", help = "quick check of the whole pipeline")
    ap.add_argument("--keep", action = "store_true", help = "selftest: keep its temporary directory")
    a = ap.parse_args()

    def rp(p):
        return p if os.path.isabs(p) else os.path.join(ROOT, p)

    exe = rp(a.exe)
    if a.selftest:
        sys.exit(selftest(exe, a.keep))
    workdir, out, figdir = rp(a.workdir), rp(a.out), rp(a.figdir)
    os.makedirs(workdir, exist_ok = True)
    json_path = os.path.join(workdir, "results.json")
    if not a.skip_run:
        run_suite(exe, a.group, json_path, workdir)
    elif not os.path.isfile(json_path):
        sys.exit(f"--skip-run needs {json_path}")
    results = load_json(json_path)
    cmd = (f"python3 scripts/validation_report.py --group {a.group} --workdir {a.workdir} "
           f"--out {a.out} --figdir {a.figdir}")
    try:
        build(workdir, results, out, figdir, cmd)
    except RuntimeError as e:
        print("ERROR: " + str(e))
        sys.exit(1)
    bad = [t["test"] for t in results["tests"] if not t["pass"]]
    print(f"\ntests passed: {len(results['tests']) - len(bad)} of {len(results['tests'])}")
    if bad:
        print("failed tests: " + ", ".join(bad))
    sys.exit(0)


if __name__ == "__main__":
    main()
