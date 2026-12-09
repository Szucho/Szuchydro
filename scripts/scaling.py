"""
Single-device performance of Szuchydro for different problem sizes (no MPI: one GPU or one CPU).

  size sweep   fixed block size, growing root grid (N x N cells): time per cycle should grow like
               the number of cells once the device is busy; efficiency = speed / speed of the
               largest grid
  block sweep  fixed root grid, different block sizes: the cost of more, smaller blocks (ghost
               cells, kernel launches); efficiency = speed / speed of the largest blocks

Each run is the smooth advection problem (periodic, every cell active) for about --steps cycles;
time per cycle = RUNTIME / steps from the run's own log, speed = cell updates per second.
Several executables can be compared (e.g. before and after a change, CPU and GPU builds):

  python3 scripts/scaling.py --exe "old=../old/build/szuchydro" --exe "new=build/szuchydro" \\
      --exe "new + scalar=build/szuchydro|passive_scalars 1" --out docs/figures/scaling

Results go to <out>/scaling.json; figures (PDF and PNG at 300 dpi) to <out>/. With --plot-only
the figures are redrawn from an existing scaling.json. Measuring needs numpy only; matplotlib is
imported only for the figures.
"""
import argparse, json, os, re, subprocess, sys, tempfile
import numpy as np

CASE = """nx1_block {nb}
nx2_block {nb}
Nt 1000
t0 0.0
tf {tf}
xmin 0.0
xmax 1.0
ymin 0.0
ymax 1.0
gamma 1.4
cfl 0.4
n_frames 1
use_amr 0
max_blocks {maxb}
bc_left Periodic
bc_right Periodic
bc_bottom Periodic
bc_top Periodic
gas_profile advect
gas_rho0 1.0
gas_p0 1.0
gas_u0 1.0
gas_v0 1.0
adv_amp 0.1
adv_kx 1
adv_ky 1
Nx {n}
Ny {n}
{extra}outdir {outdir}
"""


def run_one(exe, n, nb, steps, extra, workdir):
    """one run of about `steps` cycles: (time per cycle [s], cell updates per second, steps)"""
    #dt ~ cfl dx/(|u| + |v| + 2 c), c = sqrt(1.4): about steps cycles up to tf
    tf = steps*0.4/(n*(2.0 + 2.0*np.sqrt(1.4)))
    outdir = os.path.join(workdir, f"run_{n}_{nb}")
    case = os.path.join(workdir, f"case_{n}_{nb}.txt")
    with open(case, "w") as f:
        f.write(CASE.format(nb = nb, tf = tf, maxb = (n//nb)**2, n = n, outdir = outdir,
                            extra = "".join(e + "\n" for e in extra)))
    p = subprocess.run([os.path.abspath(exe), case], capture_output = True, text = True,
                       cwd = workdir)
    log = p.stdout + p.stderr
    m_t = re.search(r"RUNTIME: ([0-9.eE+-]+) seconds", log)
    m_n = re.search(r"completed in (\d+) steps", log)
    if p.returncode != 0 or not m_t or not m_n:
        raise RuntimeError(f"{exe} failed for N = {n}, block {nb}:\n" + log[-800:])
    t, ns = float(m_t.group(1)), int(m_n.group(1))
    return t/ns, n*n*ns/t, ns


def measure(args):
    res = {"sizes": args.sizes, "block_sizes": args.block_sizes, "grid": args.grid, "runs": {}}
    with tempfile.TemporaryDirectory() as work:
        for spec in args.exe:
            label, rest = spec.split("=", 1)
            exe, *own = rest.split("|")
            extra = args.extra + own
            out = {"size": [], "block": []}
            for n in args.sizes:
                best = min((run_one(exe, n, args.block, args.steps, extra, work)
                            for _ in range(args.repeat)), key = lambda r: r[0])
                out["size"].append(best)
                print(f"{label}: N = {n:5d}  {best[0]:.3e} s/cycle  {best[1]:.3e} cells/s",
                      flush = True)
            for nb in args.block_sizes:
                best = min((run_one(exe, args.grid, nb, args.steps, extra, work)
                            for _ in range(args.repeat)), key = lambda r: r[0])
                out["block"].append(best)
                print(f"{label}: block {nb:4d}  {best[0]:.3e} s/cycle  {best[1]:.3e} cells/s",
                      flush = True)
            res["runs"][label] = out
    return res


STYLE = [dict(color = "#2c3e50", marker = "o", ls = "-"),
         dict(color = "#16a085", marker = "D", ls = "-"),
         dict(color = "#c0392b", marker = "v", ls = "--"),
         dict(color = "#2980b9", marker = "p", ls = "-")]


def save(fig, out, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches = "tight", **kw)


def plot(res, out, device = "GPU"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figsize = (0.6*8, 0.6*6)
    sizes = np.array(res["sizes"], dtype = float)
    blocks = np.array(res["block_sizes"], dtype = float)
    cells = sizes**2
    labels = list(res["runs"])
    ref_size = res["runs"][labels[0]]["size"][-1][1]
    ref_block = max(r[1] for r in res["runs"][labels[0]]["block"])

    def axes(xlabel, ylabel, logx = True, logy = False):
        fig, ax = plt.subplots(figsize = figsize)
        ax.grid(True, ls = ":", alpha = 0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        return fig, ax

    #size sweep
    for kind in ("efficiency", "speed", "time"):
        ylab = {"efficiency": "Efficiency",
                "speed": rf"Speed [cell updates / {device} / sec]$\cdot 10^{{-7}}$",
                "time": "Time per cycle [s]"}[kind]
        fig, ax = axes(r"Number of cells $N^2$", ylab, logy = kind == "time")
        for k, lab in enumerate(labels):
            r = np.array(res["runs"][lab]["size"])
            y = {"efficiency": r[:, 1]/ref_size, "speed": r[:, 1]*1e-7, "time": r[:, 0]}[kind]
            ymax = max(0, y.max())
            ax.plot(cells, y, label = lab, lw = 2.5, ms = 8, **STYLE[k%len(STYLE)])
        if kind == "efficiency":
            ax.axhline(1.0, color = "gray", ls = "--", label = "Ideal")
            ax.set_ylim(bottom=0.0)
        if kind == "speed":
            ax.set_ylim(bottom = 0.0)
        if kind == "time":
            r0 = np.array(res["runs"][labels[0]]["size"])
            ax.plot(cells, r0[-1, 0]*cells/cells[-1], color = "gray", ls = "--",
                    label = r"Ideal ($\propto N^2$)")
        ax.set_xticks(cells)
        ax.set_xticklabels([f"{int(n)}²" for n in sizes])
        ax.minorticks_off()
        ax.legend(fontsize = 9)
        save(fig, out, f"size_{kind}")
        plt.close(fig)

    #block sweep (fixed grid)
    for kind in ("efficiency", "time"):
        ylab = {"efficiency": "Efficiency", "time": "Time per cycle [s]"}[kind]
        fig, ax = axes(f"Block size (grid {res['grid']}²)", ylab)
        for k, lab in enumerate(labels):
            r = np.array(res["runs"][lab]["block"])
            y = r[:, 1]/ref_block if kind == "efficiency" else r[:, 0]
            ymax = max(0, y.max())
            ax.plot(blocks, y, label = lab, lw = 2.5, ms = 8, **STYLE[k%len(STYLE)])
        if kind == "efficiency":
            ax.axhline(1.0, color = "gray", ls = "--", label = "Ideal")
            ax.set_ylim(0.0, max(1.1, 1.05*max(0, y.max())))
        else:
            ax.set_ylim(0, 1.05*max(0, y.max()))
        ax.set_xscale("log", base = 2)
        ax.set_xticks(blocks)
        ax.set_xticklabels([f"{int(b)}²" for b in blocks])
        ax.minorticks_off()
        ax.legend(fontsize = 9)
        save(fig, out, f"block_{kind}")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description = __doc__,
                                 formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", action = "append", default = [],
                    help = "label=path[|param value|...]: own parameter lines after |, repeatable")
    ap.add_argument("--sizes", type = int, nargs = "+", default = [64, 128, 256, 512, 1024])
    ap.add_argument("--block", type = int, default = 32, help = "block size of the size sweep")
    ap.add_argument("--block-sizes", type = int, nargs = "+", default = [16, 32, 64, 128])
    ap.add_argument("--grid", type = int, default = 512, help = "root grid of the block sweep")
    ap.add_argument("--steps", type = int, default = 20, help = "cycles per run (about)")
    ap.add_argument("--repeat", type = int, default = 2, help = "repetitions, the fastest counts")
    ap.add_argument("--extra", nargs = "*", default = [],
                    help = "extra parameter lines for all runs, e.g. 'passive_scalars 1'")
    ap.add_argument("--out", default = "docs/figures/scaling")
    ap.add_argument("--plot-only", action = "store_true")
    ap.add_argument("--device", default = "GPU", help = "device name in the speed label (GPU, CPU)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok = True)
    path = os.path.join(args.out, "scaling.json")
    if args.plot_only:
        with open(path) as f:
            res = json.load(f)
    else:
        if not args.exe:
            sys.exit("give at least one --exe label=path")
        res = measure(args)
        with open(path, "w") as f:
            json.dump(res, f, indent = 1)
    plot(res, args.out, args.device)
    print(f"results and figures in {args.out}")


if __name__ == "__main__":
    main()
