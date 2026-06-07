from __future__ import annotations
import argparse
import csv
import os
import sys
import numpy as np
import matplotlib
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

N_CURVES = 4

def name_to_boundaries(name: str, n_samples: int = 400, font: str | None = None):
    fp = FontProperties(family=font, weight="bold") if font \
        else FontProperties(weight="bold")
    tp = TextPath((0, 0), name, size=1.0, prop=fp)
    verts = tp.vertices
    if len(verts) == 0:
        raise ValueError("Could not render the name. Use plain ASCII letters.")
    xmin, xmax = verts[:, 0].min(), verts[:, 0].max()
    ymin, ymax = verts[:, 1].min(), verts[:, 1].max()
    width = (xmax - xmin) or 1.0
    height = (ymax - ymin) or 1.0
    ymid = 0.5 * (ymin + ymax)
    polys = [p for p in tp.to_polygons() if len(p) >= 2]
    x = np.linspace(0, 1, n_samples, endpoint=False)
    xq = xmin + x * width
    A = np.concatenate([p[:-1] for p in polys], axis=0)
    B = np.concatenate([p[1:] for p in polys], axis=0)
    ax_, ay = A[:, 0], A[:, 1]
    bx, by = B[:, 0], B[:, 1]
    lo = np.minimum(ax_, bx)
    hi = np.maximum(ax_, bx)
    dx = bx - ax_
    nz = dx != 0 
    ys = np.full((N_CURVES, n_samples), np.nan)
    for j in range(n_samples):
        xj = xq[j]
        m = nz & (xj >= lo) & (xj <= hi)
        if not m.any():
            continue
        t = (xj - ax_[m]) / dx[m]
        cross = ay[m] + t * (by[m] - ay[m])
        cross = np.sort(np.unique(np.round(cross, 6)))[::-1]  # high -> low
        c = len(cross)
        if c == 1:
            picks = [cross[0], np.nan, np.nan, cross[0]]
        elif c == 2:
            picks = [cross[0], np.nan, np.nan, cross[1]]
        elif c == 3:
            picks = [cross[0], cross[1], cross[1], cross[2]]
        else:
            picks = [cross[0], cross[1], cross[-2], cross[-1]]
        ys[:, j] = picks
    for c in (0, 3):
        row = ys[c]
        good = ~np.isnan(row)
        ys[c] = np.interp(np.arange(n_samples), np.flatnonzero(good),
                          row[good]) if good.any() else ymid
    for c in (1, 2):
        ys[c] = np.where(np.isnan(ys[c]), ymid, ys[c])
    ys = (ys - ymid) / height
    return x, ys

def fourier_series(y: np.ndarray):
    N = len(y)
    F = np.fft.rfft(y) / N
    a0 = F[0].real
    a = 2 * F[1:].real
    b = -2 * F[1:].imag
    return a0, a, b

def build_basis(x, y, n_terms):
    a0, a, b = fourier_series(y)
    K = n_terms + 1
    curves = np.empty((K, len(x)))
    amps = np.empty(K)
    curves[0] = a0
    amps[0] = abs(a0)
    if n_terms > 0:
        n = np.arange(1, n_terms + 1)[:, None]          
        ang = 2 * np.pi * n * x[None, :]               
        curves[1:] = a[:n_terms, None] * np.cos(ang) + \
            b[:n_terms, None] * np.sin(ang)
        amps[1:] = np.hypot(a[:n_terms], b[:n_terms])
    cumsum = np.cumsum(curves, axis=0)                  
    return curves, cumsum, amps
CURVE_INFO = [
    ("outer-top",    "Reds",   "darkred"),
    ("inner-top",    "Oranges", "darkorange"),
    ("inner-bottom", "GnBu",   "teal"),
    ("outer-bottom", "Blues",  "navy"),
]

def _basis_color(curve_idx, i, k):
    """Color for basis term i (of k) on curve `curve_idx`: a shade ramp within
    that curve's colormap so each curve keeps its hue family."""
    cmap = plt.get_cmap(CURVE_INFO[curve_idx][1])
    frac = 0.35 + 0.55 * (0 if k <= 1 else i / (k - 1))
    return cmap(frac)


def plot_basis(x, ys, bases, path, name, n_terms):
    K = n_terms + 1
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for c in range(N_CURVES):
        ax.plot(x, ys[c], color="0.7", lw=5, zorder=1)
    for c in range(N_CURVES):
        curves = bases[c][0]
        for i in range(K):
            ax.plot(x, curves[i], color=_basis_color(c, i, K),
                    lw=0.8, alpha=0.75, zorder=2)
    for c in range(N_CURVES):
        ax.plot(x, bases[c][1][-1], color=CURVE_INFO[c][2], lw=2.4, zorder=4,
                label=f"{CURVE_INFO[c][0]} sum")
    ax.plot([], [], color="0.7", lw=5, label="target boundaries")
    ax.set_title(f'"{name}"  -  4 boundary curves (warm = top pair, '
                 f'cool = bottom pair), {n_terms} harmonics each', fontsize=12)
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def make_gif(x, ys, bases, path, name, n_terms, hold=6):
    K = n_terms + 1

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for c in range(N_CURVES):
        ax.plot(x, ys[c], color="0.7", lw=5, zorder=1)
    ax.set_xlim(0, 1)
    allv = np.concatenate([bases[c][0].ravel() for c in range(N_CURVES)]
                          + [ys.ravel()])
    pad = 0.1 * (allv.max() - allv.min() + 1e-9)
    ax.set_ylim(allv.min() - pad, allv.max() + pad)
    ax.set_yticks([])

    basis_lines = [[ax.plot([], [], color=_basis_color(c, i, K), lw=0.8,
                            alpha=0.8, zorder=2)[0] for i in range(K)]
                   for c in range(N_CURVES)]
    sum_lines = [ax.plot([], [], color=CURVE_INFO[c][2], lw=2.6, zorder=5)[0]
                 for c in range(N_CURVES)]
    title = ax.set_title("", fontsize=12)

    frames = list(range(1, K + 1)) + [K] * hold

    def update(fi):
        k = frames[fi]
        artists = []
        for c in range(N_CURVES):
            curves, cum, _ = bases[c]
            for i in range(K):
                if i < k:
                    basis_lines[c][i].set_data(x, curves[i])
                else:
                    basis_lines[c][i].set_data([], [])
                artists.append(basis_lines[c][i])
            sum_lines[c].set_data(x, cum[k - 1])
            artists.append(sum_lines[c])
        title.set_text(f'"{name}"  -  {k - 1} harmonic(s) + DC   '
                       f'(4 boundary curves)')
        artists.append(title)
        return artists

    anim = FuncAnimation(fig, update, frames=len(frames), interval=550,
                         blit=True)
    anim.save(path, writer=PillowWriter(fps=2))
    plt.close(fig)


def write_csv(bases, path):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["boundary", "term", "harmonic_n", "amplitude"])
        for c in range(N_CURVES):
            amps = bases[c][2]
            for n in range(len(amps)):
                lbl = "DC" if n == 0 else f"n={n}"
                w.writerow([CURVE_INFO[c][0], lbl, n, f"{amps[n]:.6f}"])


def print_table(bases, name):
    print(f'\n"{name}" - basis amplitudes per boundary curve:\n')
    head = f"{'term':>6} " + " ".join(f"{CURVE_INFO[c][0]:>13}"
                                       for c in range(N_CURVES))
    print(head)
    print("-" * len(head))
    K = len(bases[0][2])
    for n in range(K):
        lbl = "DC" if n == 0 else f"n={n}"
        row = f"{lbl:>6} " + " ".join(f"{bases[c][2][n]:>13.5f}"
                                      for c in range(N_CURVES))
        print(row)
    print("-" * len(head))



def main():
    ap = argparse.ArgumentParser(
        description="Warm (top) + cool (bottom) sin/cos basis functions piling "
                    "into a name's outline, in one panel (rough, illustrative).")
    ap.add_argument("name", nargs="?", help="English name (ASCII letters).")
    ap.add_argument("--terms", "-n", type=int, default=8,
                    help="Harmonics per outline (small = SEE the sinusoids; "
                         "default 8).")
    ap.add_argument("--samples", type=int, default=400,
                    help="Outline sample points (default 400).")
    ap.add_argument("--outdir",
                    default=os.path.dirname(os.path.abspath(__file__)),
                    help="Output directory.")
    ap.add_argument("--no-gif", action="store_true", help="Skip the animation.")
    args = ap.parse_args()

    name = args.name or input("Enter an English name: ").strip()
    if not name:
        print("No name given.", file=sys.stderr)
        sys.exit(1)

    x, ys = name_to_boundaries(name, n_samples=args.samples)
    bases = [build_basis(x, ys[c], args.terms) for c in range(N_CURVES)]

    print_table(bases, name)

    safe = "".join(ch if ch.isalnum() else "_" for ch in name)
    os.makedirs(args.outdir, exist_ok=True)
    csv_path = os.path.join(args.outdir, f"{safe}_basis.csv")
    png_path = os.path.join(args.outdir, f"{safe}_basis.png")
    write_csv(bases, csv_path)
    plot_basis(x, ys, bases, png_path, name, args.terms)
    print(f"Wrote: {csv_path}")
    print(f"Wrote: {png_path}")

    if not args.no_gif:
        gif_path = os.path.join(args.outdir, f"{safe}_basis.gif")
        print("Rendering basis animation...")
        make_gif(x, ys, bases, gif_path, name, args.terms)
        print(f"Wrote: {gif_path}")


if __name__ == "__main__":
    main()
