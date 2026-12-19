#!/usr/bin/env python3
"""
Fig. 1-style simplified animation (Huang & Bai 2026) for Szuchydro grid.bin output:
line integral convolution (LIC) of the poloidal velocity, coloured by |v_p|/c_s
(or by density, or by azimuthal vorticity), x1 = R and x2 = z.

Needs numpy, scipy, matplotlib, numba and pillow (ffmpeg optional, for .mp4).
numba is required (pip install numba): the LIC kernel is compiled and runs on all cores.

Examples
  # annotated still of the last frame (axes + colorbar) to check the look
  python3 animate_lic.py disk_out --still -1 --annotate -o fig1_still.png

  # clean background animation, skipping the spin-up phase
  python3 animate_lic.py disk_out --tmin 80 --fps 20 -o disk_background.gif disk_background.mp4

  # vorticity version (red/blue = sense of rotation of the eddies)
  python3 animate_lic.py disk_out --field vort --tmin 80 -o disk_vorticity.mp4

  python3 animate_lic.py khi_out --box --field dye --still -1 --annotate -o khi_still.png
"""
import argparse, multiprocessing, os, struct, sys
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from numba import njit, prange

NVAR = 4
HDR, BLK = "<dQ", "<iqqddddQQ"   #frame header (t, nblocks), block header
HS, BS = struct.calcsize(HDR), struct.calcsize(BLK)
BLOCK_DTYPE = np.dtype([("i0", "<i4"), ("q1", "<i8"), ("q2", "<i8"), ("d3", "<f8"), ("d4", "<f8"),
                        ("d5", "<f8"), ("d6", "<f8"), ("nx", "<u8"), ("ny", "<u8")])
if BLOCK_DTYPE.itemsize != BS:
    raise RuntimeError("BLOCK_DTYPE does not match the BLK struct layout")
EXHDR = "<dQ"
EXHS = struct.calcsize(EXHDR)


#I/O
def read_meta(outdir):
    meta = {}
    with open(os.path.join(outdir, "meta.txt")) as f:
        for line in f:
            k, v = line.split()
            meta[k] = float(v)
    return meta


def index_frames(path):
    """Byte offset and time of every frame, without loading the data."""
    idx = []
    with open(path, "rb") as f:
        while True:
            pos = f.tell()
            h = f.read(HS)
            if len(h) < HS:
                break
            t, nb = struct.unpack(HDR, h)
            blocks = np.frombuffer(f.read(nb*BS), dtype=BLOCK_DTYPE)
            ncell = int((blocks["nx"]*blocks["ny"]).sum())
            f.seek(ncell*NVAR*8, 1)
            idx.append((pos, t, ncell))
    return idx


def index_extra_frames(path, ncell_per_frame):
    """Byte offset and time of every extra.bin frame, given the cell count of each grid.bin frame."""
    idx = []
    with open(path, "rb") as f:
        for ncell in ncell_per_frame:
            pos = f.tell()
            h = f.read(EXHS)
            if len(h) < EXHS:
                break
            t, n_extra = struct.unpack(EXHDR, h)
            f.seek(ncell * n_extra * 8, 1)
            idx.append((pos, t))
    return idx


def read_extra_blocks(path, pos, blocks, scalar):
    """Cell arrays (nx, ny, 1) of extra scalar number scalar, one per block of an extra.bin frame."""
    with open(path, "rb") as f:
        f.seek(pos)
        _, n_extra = struct.unpack(EXHDR, f.read(EXHS))
        return [np.frombuffer(f.read(b[7] * b[8] * n_extra * 8), dtype="<f8").reshape(b[7], b[8], n_extra)[:, :, scalar:scalar + 1]
                for b in blocks]


def stitch_blocks(blocks, arrs, dx, dy, x0, y0, nx, ny):
    """Place per-block cell arrays on the uniform canvas, repeating coarse cells to the finest level."""
    Q = np.empty((arrs[0].shape[2], nx, ny))
    for b, a in zip(blocks, arrs):
        r = int(round(((b[4] - b[3]) / b[7]) / dx))
        i0, j0 = int(round((b[3] - x0) / dx)), int(round((b[5] - y0) / dy))
        up = np.repeat(np.repeat(a, r, 0), r, 1) if r > 1 else a
        Q[:, i0:i0 + up.shape[0], j0:j0 + up.shape[1]] = np.moveaxis(up, 2, 0)
    return Q


def load_frame(path, pos, extra_path=None, extra_pos=None, scalar=0):
    """Stitch all blocks of one frame onto the finest uniform canvas.
    Returns t, x (cell centres), y, Q with shape (NVAR, nx, ny), and dye (nx, ny) = extra/rho
    when extra_path is given, else None."""
    with open(path, "rb") as f:
        f.seek(pos)
        t, nb = struct.unpack(HDR, f.read(HS))
        blocks = [struct.unpack(BLK, f.read(BS)) for _ in range(nb)]
        arrs = [np.frombuffer(f.read(b[7] * b[8] * NVAR * 8), dtype="<f8").reshape(b[7], b[8], NVAR)
                for b in blocks]
    dx = min((b[4] - b[3]) / b[7] for b in blocks)
    dy = min((b[6] - b[5]) / b[8] for b in blocks)
    x0, x1 = min(b[3] for b in blocks), max(b[4] for b in blocks)
    y0, y1 = min(b[5] for b in blocks), max(b[6] for b in blocks)
    nx, ny = int(round((x1 - x0) / dx)), int(round((y1 - y0) / dy))
    Q = stitch_blocks(blocks, arrs, dx, dy, x0, y0, nx, ny)
    x = x0 + (np.arange(nx) + 0.5) * dx
    y = y0 + (np.arange(ny) + 0.5) * dy
    dye = None
    if extra_path is not None:
        dye = stitch_blocks(blocks, read_extra_blocks(extra_path, extra_pos, blocks, scalar), dx, dy, x0, y0, nx, ny)[0] / Q[0]
    return t, x, y, Q, dye


def primitives(Q, gamma):
    rho = Q[0]
    u, v = Q[1] / rho, Q[2] / rho
    p = (gamma - 1.0) * (Q[3] - 0.5 * rho * (u * u + v * v))
    cs = np.sqrt(np.maximum(gamma * p / rho, 1e-300))
    return rho, u, v, p, cs


#LIC
def vorticity_over_omega(u, v, x, y):
    """Azimuthal vorticity omega_phi = dv_R/dz - dv_z/dR, divided by Omega_K = R^-1.5
    so eddies at all radii are comparable (raw omega scales with the orbital frequency)."""
    dudz = np.gradient(u, y, axis=1)
    dvdR = np.gradient(v, x, axis=0)
    return (dudz - dvdR) * x[:, None] ** 1.5


def vorticity_box(u, v, x, y):
    """Plain Cartesian vorticity dv/dx - du/dy on a (nx, ny) grid."""
    dudy = np.gradient(u, y, axis=1)
    dvdx = np.gradient(v, x, axis=0)
    return dvdx - dudy


def resample(field, x, y, X, Y):
    """Bilinear resample of a (nx, ny) cell-centred field onto pixel coords X, Y."""
    fi = (X - x[0]) / (x[1] - x[0])
    fj = (Y - y[0]) / (y[1] - y[0])
    return map_coordinates(field, [fi, fj], order=1, mode="nearest")


@njit(cache=True, inline="always")
def _nearest_index(coordinate, size, periodic):
    """Nearest pixel index along one axis (round half to even), wrapped or clipped to the image."""
    rounded = int(np.rint(coordinate))
    if periodic:
        return rounded % size
    return min(max(rounded, 0), size - 1)


@njit(cache=True, inline="always")
def _bilinear_sample(field, row, col, periodic):
    """Bilinear sample of a 2-D field at fractional (row, col) with the same edge rules as the numpy lic."""
    ny, nx = field.shape
    row_base = int(np.floor(row))
    col_base = int(np.floor(col))
    if periodic:
        weight_row = row - row_base
        weight_col = col - col_base
        row_next = (row_base + 1) % ny
        col_next = (col_base + 1) % nx
        row_base = row_base % ny
        col_base = col_base % nx
    else:
        row_base = min(max(row_base, 0), ny - 2)
        col_base = min(max(col_base, 0), nx - 2)
        weight_row = row - row_base
        weight_col = col - col_base
        row_next = row_base + 1
        col_next = col_base + 1
    return ((1 - weight_row)*((1 - weight_col)*field[row_base, col_base] + weight_col*field[row_base, col_next])
            + weight_row*((1 - weight_col)*field[row_next, col_base] + weight_col*field[row_next, col_next]))


@njit(parallel=True, cache=True)
def _lic_kernel(ux, uy, noise, hann, step, half_step, periodic):
    """Parallel LIC over pixel rows: streamline integration both ways with Hann-weighted noise sampling."""
    ny, nx = noise.shape
    length = hann.shape[0]
    directions = np.array([1.0, -1.0])
    result = np.empty((ny, nx))
    for row in prange(ny):
        for col in range(nx):
            accumulate = noise[row, col]
            weight_sum = 1.0
            for direction_index in range(2):
                direction = directions[direction_index]
                position_row = float(row)
                position_col = float(col)
                for k in range(length):
                    near_row = _nearest_index(position_row, ny, periodic)
                    near_col = _nearest_index(position_col, nx, periodic)
                    mid_row = position_row + direction*half_step*uy[near_row, near_col]
                    mid_col = position_col + direction*half_step*ux[near_row, near_col]
                    mid_near_row = _nearest_index(mid_row, ny, periodic)
                    mid_near_col = _nearest_index(mid_col, nx, periodic)
                    new_row = position_row + direction*step*uy[mid_near_row, mid_near_col]
                    new_col = position_col + direction*step*ux[mid_near_row, mid_near_col]
                    if periodic:
                        position_row = new_row % float(ny)
                        position_col = new_col % float(nx)
                    else:
                        position_row = min(max(new_row, 0.0), float(ny - 1))
                        position_col = min(max(new_col, 0.0), float(nx - 1))
                    accumulate += hann[k]*_bilinear_sample(noise, position_row, position_col, periodic)
                    weight_sum += hann[k]
            result[row, col] = accumulate/weight_sum
    return result


def lic(vx, vy, noise, length=30, step=0.6, periodic=False):
    """Line integral convolution on an image grid (rows = z, cols = R), run by the numba kernel _lic_kernel.
    vx, vy: velocity in pixel units (any magnitude), noise: same shape.
    Integrates `length` midpoint (RK2) steps forward and backward and averages the
    noise along the streamline with a Hann kernel. Velocity lookups are nearest-pixel
    (the flow is smooth on pixel scales), only the noise is sampled bilinearly.
    periodic: wrap around the image edges (modulo) instead of clamping to them."""
    mag = np.hypot(vx, vy) + 1e-30
    ux = np.ascontiguousarray(vx/mag, dtype=np.float64)
    uy = np.ascontiguousarray(vy/mag, dtype=np.float64)
    noise_grid = np.ascontiguousarray(noise, dtype=np.float64)
    hann = 0.5*(1 + np.cos(np.pi*np.arange(1, length + 1)/(length + 1)))
    half_step = 0.5*step
    return _lic_kernel(ux, uy, noise_grid, hann, float(step), float(half_step), bool(periodic))


#render
class Renderer:
    def __init__(self, x, y, width, args, gamma):
        self.args, self.gamma = args, gamma
        #crop (defaults to the full domain)
        self.xlo = args.xlim[0] if args.xlim else x[0] - 0.5 * (x[1] - x[0])
        self.xhi = args.xlim[1] if args.xlim else x[-1] + 0.5 * (x[1] - x[0])
        self.ylo = args.ylim[0] if args.ylim else y[0] - 0.5 * (y[1] - y[0])
        self.yhi = args.ylim[1] if args.ylim else y[-1] + 0.5 * (y[1] - y[0])
        self.W = width
        self.H = int(round(width * (self.yhi - self.ylo) / (self.xhi - self.xlo)))
        self.H += self.H % 2  #even size for video codecs
        px = (self.xhi - self.xlo) / self.W
        Xc = self.xlo + (np.arange(self.W) + 0.5) * px
        Yc = self.yhi - (np.arange(self.H) + 0.5) * (self.yhi - self.ylo) / self.H  #top row = +z
        self.X, self.Y = np.meshgrid(Xc, Yc)
        rng = np.random.default_rng(args.seed)
        noise = rng.random((self.H, self.W))
        #slightly blurred noise -> smoother, less sparkly streaks at video resolution
        self.noise = gaussian_filter(noise, args.noise_blur) if args.noise_blur > 0 else noise
        self.stretch = None  #fixed LIC contrast stretch, set on first frame (no flicker)
        if args.cmap is None:
            args.cmap = {"vort": "RdBu_r", "dye": "magma"}.get(args.field, "managua_r")
        self.cmap = plt.get_cmap(args.cmap)
        self.vlim = None  #fixed symmetric vorticity range, set on first frame

    def frame(self, x, y, Q, dye=None):
        a = self.args
        rho, u, v, p, cs = primitives(Q, self.gamma)
        U = resample(u, x, y, self.X, self.Y)
        V = resample(v, x, y, self.X, self.Y)
        if a.field == "vp":
            F = resample(np.hypot(u, v) / cs, x, y, self.X, self.Y)
            norm = LogNorm(a.vmin or 1e-2, a.vmax or 2.0, clip=True)
        elif a.field == "vort":
            vort = vorticity_box(u, v, x, y) if a.box else vorticity_over_omega(u, v, x, y)
            F = resample(vort, x, y, self.X, self.Y)
            if self.vlim is None:
                if a.box:
                    self.vlim = a.vmax or float(np.percentile(np.abs(F), 98))
                else:
                    #range from the disk interior only (|z|/R < 0.25); otherwise the strong
                    #disk-wind shear layers set the scale and the eddies look washed out
                    disk = np.abs(self.Y / self.X) < 0.25
                    self.vlim = a.vmax or float(np.percentile(np.abs(F[disk]), 98))
            norm = Normalize(-self.vlim, self.vlim, clip=True)
        elif a.field == "dye":
            F = resample(dye, x, y, self.X, self.Y)
            norm = Normalize(a.vmin or 0, a.vmax or 1, clip=True)
        else:  #density
            F = resample(rho, x, y, self.X, self.Y)
            norm = LogNorm(a.vmin or max(F.min(), F.max() * 1e-6), a.vmax or F.max(), clip=True)
        #image rows go downward, so flip the z velocity
        tex = lic(U, -V, self.noise, a.length, a.step, periodic=a.box)
        if self.stretch is None:
            lo, hi = np.percentile(tex, [1, 99])
            self.stretch = (lo, hi)
        lo, hi = self.stretch
        tex = np.clip((tex - lo) / (hi - lo), 0, 1)
        rgb = self.cmap(norm(F))[..., :3]
        shade = (1 - a.contrast) + a.contrast * tex  #LIC modulates brightness
        img = np.clip(rgb * shade[..., None], 0, 1)
        return img, norm

    def save_annotated(self, img, norm, t, path):
        a = self.args
        fig, ax = plt.subplots(figsize=(8, 8 * self.H / self.W + 0.6), dpi=150)
        ax.imshow(img, extent=[self.xlo, self.xhi, self.ylo, self.yhi], origin="upper",
                  interpolation="bilinear")
        ax.set_xlabel("x" if a.box else "R")
        ax.set_ylabel("y" if a.box else "z")
        ax.set_title(f"t = {t:.1f}")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=self.cmap)
        lbl = {"vp": r"$|v_\mathrm{p}|/c_\mathrm{s}$", "rho": r"$\rho$",
               "vort": r"$\omega_\phi/\Omega_\mathrm{K}$", "dye": "dye s"}[a.field]
        if a.box and a.field == "vort":
            lbl = r"$\omega_z$"
        fig.colorbar(sm, ax=ax, label=lbl, fraction=0.035, pad=0.02)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


WORKER_RENDERER = None
WORKER_PATH = None
WORKER_EXTRA_PATH = None
WORKER_SCALAR = 0


def get_pool_context():
    """Fork context where available (workers inherit the renderer), else the default context."""
    if "fork" in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("fork")
    return multiprocessing.get_context()


def init_worker(renderer, path, extra_path, scalar):
    """Pool initializer: keep the shared renderer and file paths in module globals."""
    global WORKER_RENDERER, WORKER_PATH, WORKER_EXTRA_PATH, WORKER_SCALAR
    WORKER_RENDERER, WORKER_PATH, WORKER_EXTRA_PATH, WORKER_SCALAR = renderer, path, extra_path, scalar


def render_one_frame(frame_index):
    """Load and render one frame from (byte position, extra.bin position); return the uint8 image."""
    pos, extra_pos = frame_index
    _, x, y, Q, dye = load_frame(WORKER_PATH, pos, WORKER_EXTRA_PATH, extra_pos, WORKER_SCALAR)
    img, norm = WORKER_RENDERER.frame(x, y, Q, dye)
    return (img*255).astype(np.uint8)


def render_frames_parallel(renderer, sel, path, extra_path, extra_pos, scalar, jobs):
    """Render the frames in sel: the first serially (fixes LIC stretch and vorticity range), the rest in a pool, in order."""
    first_pos = sel[0][0]
    t, x, y, Q, dye = load_frame(path, first_pos, extra_path, extra_pos.get(first_pos), scalar)
    img, norm = renderer.frame(x, y, Q, dye)
    frames = [(img*255).astype(np.uint8)]
    print(f"\r  frame 1/{len(sel)}  t={t:.1f}", end="", flush=True)
    frame_indexes = [(pos, extra_pos.get(pos)) for pos, _, _ in sel[1:]]
    with get_pool_context().Pool(jobs, initializer=init_worker, initargs=(renderer, path, extra_path, scalar)) as pool:
        for n, image in enumerate(pool.imap(render_one_frame, frame_indexes, chunksize=1), start=1):
            frames.append(image)
            print(f"\r  frame {n + 1}/{len(sel)}  t={sel[n][1]:.1f}", end="", flush=True)
    print()
    return frames


def main():
    ap = argparse.ArgumentParser(description="Fig.1-style LIC animation of Szuchydro output")
    ap.add_argument("outdir", help="simulation output dir (contains grid.bin, meta.txt)")
    ap.add_argument("-o", "--out", nargs="+", default=["disk_lic.gif"],
                    help="one or more of .gif / .mp4 (or one .png with --still); default disk_lic.gif")
    ap.add_argument("--field", choices=["vp", "rho", "vort", "dye"], default="vp",
                    help="colour: |v_p|/c_s, density, vorticity omega_phi/Omega_K, or dye (extra.bin scalar / rho)")
    ap.add_argument("--box", action="store_true", help="Cartesian box (x, y, plain vorticity, periodic LIC) instead of the disk R-z plane")
    ap.add_argument("--scalar", type=int, default=0, help="dye: index of the extra.bin scalar")
    ap.add_argument("--cmap", default=None, help="default: managua_r (vp, rho), RdBu_r (vort), magma (dye)")
    ap.add_argument("--vmin", type=float, default=None)
    ap.add_argument("--vmax", type=float, default=None, help="for vort: symmetric limit (default: 98th pct inside the disk)")
    ap.add_argument("--width", type=int, default=960, help="output width in pixels")
    ap.add_argument("--xlim", type=float, nargs=2, default=None, help="crop in R")
    ap.add_argument("--ylim", type=float, nargs=2, default=None, help="crop in z")
    ap.add_argument("--tmin", type=float, default=0.0, help="skip frames before this time")
    ap.add_argument("--tmax", type=float, default=np.inf)
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--still", type=int, default=None, help="render only this frame index (e.g. -1)")
    ap.add_argument("--annotate", action="store_true", help="axes, time, colorbar (for checking)")
    ap.add_argument("--length", type=int, default=40, help="LIC half-length in steps")
    ap.add_argument("--step", type=float, default=0.6, help="LIC step in pixels")
    ap.add_argument("--contrast", type=float, default=0.75, help="0 = flat colour, 1 = full LIC")
    ap.add_argument("--noise-blur", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes for the frames (output identical to --jobs 1); numba already uses all cores in lic, default stays 1")
    a = ap.parse_args()

    path = os.path.join(a.outdir, "grid.bin")
    gamma = read_meta(a.outdir).get("gamma", 1.4)
    idx = index_frames(path)
    if not idx:
        sys.exit("no frames in " + path)
    extra_path = os.path.join(a.outdir, "extra.bin") if a.field == "dye" else None
    extra_pos = {}
    if extra_path is not None:
        extra_idx = index_extra_frames(extra_path, [f[2] for f in idx])
        if len(extra_idx) != len(idx):
            sys.exit(f"{len(extra_idx)} frames in {extra_path}, {len(idx)} in {path}")
        extra_pos = {g[0]: e[0] for g, e in zip(idx, extra_idx)}
    if a.still is not None:
        sel = [idx[a.still]]
    else:
        sel = [f for f in idx if a.tmin <= f[1] <= a.tmax][::a.every]
    print(f"{len(idx)} frames in file, rendering {len(sel)}")

    t, x, y, Q, dye = load_frame(path, sel[0][0], extra_path, extra_pos.get(sel[0][0]), a.scalar)
    R = Renderer(x, y, a.width, a, gamma)

    if a.still is not None:
        img, norm = R.frame(x, y, Q, dye)
        if a.annotate:
            R.save_annotated(img, norm, t, a.out[0])
        else:
            plt.imsave(a.out[0], img)
        print("wrote", a.out[0])
        return

    frames = []
    if a.jobs > 1:
        frames = render_frames_parallel(R, sel, path, extra_path, extra_pos, a.scalar, a.jobs)
    else:
        for n, (pos, _, _) in enumerate(sel):
            t, x, y, Q, dye = load_frame(path, pos, extra_path, extra_pos.get(pos), a.scalar)
            img, norm = R.frame(x, y, Q, dye)
            frames.append((img * 255).astype(np.uint8))
            print(f"\r  frame {n + 1}/{len(sel)}  t={t:.1f}", end="", flush=True)
        print()

    for out in a.out:
        write_movie(out, frames, a.fps, R.W, R.H)


def write_movie(out, frames, fps, W, H):
    if out.lower().endswith(".gif"):
        from PIL import Image
        ims = [Image.fromarray(f) for f in frames]
        #one shared adaptive palette -> no palette flicker between frames
        pal = ims[len(ims) // 2].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        ims = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
        ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / fps),
                    loop=0, optimize=False)
    else:  #mp4 via ffmpeg (matplotlib writer)
        from matplotlib.animation import FFMpegWriter
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        im = ax.imshow(frames[0], interpolation="none")
        w = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                         extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
        with w.saving(fig, out, dpi=100):
            for f in frames:
                im.set_data(f); w.grab_frame()
        plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
