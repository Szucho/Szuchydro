"""
Calibration of the dual energy thresholds (dual_eta1, dual_eta2, dual_shock) and of the eta1 test
(dual_select entropy or energy) on the test cases of tests/cases:

  compress      dual_cold_compress until t = 0.1 (caustic at 0.159; from t ~ 0.13 the resolved peak
                at x = 0 steepens into a shock, where resets are right): smooth and adiabatic, so K
                must keep its initial value K0 = 1e-8 everywhere and the pressure used must be
                K0 rho^gamma; measured: max |K/K0 - 1| and max |p_used/(K0 rho^gamma) - 1|
  compress_amr  the same with AMR (dual_amr)
  collide       dual_collide: cold gas against a wall; measured: max |T/T_RH - 1| on the plateau
  streams       dual_streams: a shocked slab moving at Mach ~ 6 of its own sound speed; measured:
                |T_slab/T_slab(pressure from E) - 1|, the run with dual_eta1 0 as reference
  khi           dual_khi: Kelvin-Helmholtz at shear Mach 100 (dual off fails there); measured: the
                smallest ratio of the thermal energy used to the thermal energy in E over the snapshots

Every combination of the --eta1, --eta2, --shock and --select values runs all cases (about 2 s
per combination on one CPU core). A combination passes when compress and compress_amr stay below
1e-6, collide below 1e-2, streams below 1e-2 and khi stays above 0.95. The table goes to stdout,
all numbers to <out>/dual_thresholds.json.

  python3 scripts/dual_thresholds.py --exe build/szuchydro --out dual_calibration

Needs numpy only (the readers of tests/run_tests.py).
"""
import argparse, itertools, json, os, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
import run_tests as rt  # noqa: E402

G = 1.4
LIMITS = {"compress": 1e-6, "compress_amr": 1e-6, "collide": 1e-2, "streams": 1e-2, "khi": 0.95}


def run(exe, case, extra, workdir, tag):
    """Run tests/cases/<case>.txt with extra lines; returns (frames, extra frames) or None."""
    with open(os.path.join(rt.CASES, case + ".txt")) as f:
        txt = f.read()
    out = f"{case}_{tag}_out"
    txt += "\n" + "\n".join(extra) + f"\noutdir {out}\n"
    path = os.path.join(workdir, f"{case}_{tag}.txt")
    with open(path, "w") as f:
        f.write(txt)
    r = subprocess.run([exe, os.path.basename(path)], cwd = workdir, capture_output = True, text = True)
    if r.returncode != 0:
        return None
    fr = rt.read_frames(os.path.join(workdir, out, "grid.bin"))
    return fr, rt.read_extra(os.path.join(workdir, out), fr)


def compress_error(out, eta1, select):
    """max |K/K0 - 1| and max |p_used/(K0 rho^gamma) - 1| over all snapshots and cells"""
    fr, ex = out
    dk = du = 0.0
    for f, e in zip(fr, ex):
        for rho, pk, pe, pu in rt.dual_fields(f, e, G, eta1, select):
            dk = max(dk, float(np.max(np.abs(pk/(1e-8*rho**G) - 1))))
            du = max(du, float(np.max(np.abs(pu/(1e-8*rho**G) - 1))))
    return dk, du


def line_used(out, eta1, select):
    """x, rho and the temperature used along the lowest row of blocks (last snapshot)"""
    fr, ex = out
    f, e = fr[-1], ex[-1]
    low = min(b[5] for b in f[1])
    rows = sorted([i for i, b in enumerate(f[1]) if b[5] == low], key = lambda i: f[1][i][3])
    x, Q, K = rt.x_line(f, e)
    d = rt.dual_fields(f, e, G, eta1, select)
    pu = np.concatenate([d[i][3][:, 0] for i in rows])
    return f[0], x, Q[:, 0], pu/Q[:, 0]


def main():
    ap = argparse.ArgumentParser(description = "dual energy threshold calibration")
    ap.add_argument("--exe", default = "build/szuchydro")
    ap.add_argument("--eta1", type = float, nargs = "+", default = [1e-4, 1e-3, 1e-2])
    ap.add_argument("--eta2", type = float, nargs = "+", default = [0.03, 0.1, 0.3, 1.0])
    ap.add_argument("--shock", type = float, nargs = "+", default = [0.0, 0.1, 0.5, 2.0])
    ap.add_argument("--select", nargs = "+", default = ["entropy", "energy"])
    ap.add_argument("--out", default = "dual_calibration")
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok = True)
    work = tempfile.mkdtemp(prefix = "dual_cal_")
    s, r2, p2 = rt.wall_shock(1e-6)
    ref = run(exe, "dual_streams", ["dual_eta1 0"], work, "ref")
    t, x, rho, T = line_used(ref, 0.0, "entropy")
    slab = np.abs(x - (0.5 + 4.0*t)) < 0.08
    T_ref = float(np.mean(T[slab]))
    rows = []
    print(f"{'select':8s} {'eta1':>7s} {'eta2':>5s} {'shock':>5s} | {'compress K':>10s} {'p_used':>9s} | "
          f"{'amr K':>9s} {'p_used':>9s} | {'collide':>9s} | {'streams':>9s} | {'khi':>6s} | pass")
    for sel, e1, e2, sh in itertools.product(a.select, a.eta1, a.eta2, a.shock):
        extra = [f"dual_eta1 {e1:g}", f"dual_eta2 {e2:g}", f"dual_shock {sh:g}", f"dual_select {sel}"]
        tag = f"{sel}_{e1:g}_{e2:g}_{sh:g}"
        r = {"select": sel, "eta1": e1, "eta2": e2, "shock": sh}
        for case, key in (("dual_cold_compress", "compress"), ("dual_amr", "compress_amr")):
            o = run(exe, case, extra, work, tag)
            r[key], r[key + "_used"] = compress_error(o, e1, sel) if o else (np.inf, np.inf)
        o = run(exe, "dual_collide", extra, work, tag)
        if o:
            t, x, rho, T = line_used(o, e1, sel)
            pl = (x > 0.1*s*t) & (x < 0.85*s*t)
            r["collide"] = float(np.max(np.abs(T[pl]/(p2/r2) - 1)))
        else:
            r["collide"] = np.inf
        o = run(exe, "dual_streams", extra, work, tag)
        if o:
            t, x, rho, T = line_used(o, e1, sel)
            r["streams"] = abs(float(np.mean(T[slab]))/T_ref - 1)
        else:
            r["streams"] = np.inf
        o = run(exe, "dual_khi", extra, work, tag)
        r["khi"] = 0.0
        if o:
            vals = []
            for f, e in zip(*o):
                d = rt.dual_fields(f, e, 5.0/3.0, e1, sel)
                v = [(b[4] - b[3])/b[7]*(b[6] - b[5])/b[8] for b in f[1]]
                vals.append(sum(float(np.sum(x[3]))*w for x, w in zip(d, v))
                            /sum(float(np.sum(x[2]))*w for x, w in zip(d, v)))
            r["khi"] = min(vals)
        r["pass"] = bool(r["khi"] > LIMITS["khi"] and r["compress_used"] < LIMITS["compress"]
                         and r["compress_amr_used"] < LIMITS["compress_amr"]
                         and r["collide"] < LIMITS["collide"] and r["streams"] < LIMITS["streams"])
        rows.append(r)
        print(f"{sel:8s} {e1:7.0e} {e2:5.2f} {sh:5.2f} | {r['compress']:10.2e} {r['compress_used']:9.2e} | "
              f"{r['compress_amr']:9.2e} {r['compress_amr_used']:9.2e} | {r['collide']:9.2e} | "
              f"{r['streams']:9.2e} | {r['khi']:6.3f} | {'yes' if r['pass'] else 'no'}", flush = True)
    with open(os.path.join(a.out, "dual_thresholds.json"), "w") as f:
        json.dump({"limits": LIMITS, "runs": rows}, f, indent = 1, default = float)


if __name__ == "__main__":
    main()
