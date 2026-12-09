"""Free-energy profile along one collective variable from umbrella windows (sample_windows.py output, or student / NPU
runs in the same format): every frame carries cv, cv_target, k_bias and T in atoms.info. 1D WHAM on histograms
(Kumar et al. 1992), iterated to self-consistency of the window free energies; periodic for the torsion (degrees, bias
in eV/rad^2), plain for distances (A, bias in eV/A^2). The first --skip-ps of every window are dropped. The error is
the spread over --blocks contiguous time blocks of all windows (WHAM per block).
Writes <out>.json (bins, F in eV relative to the minimum, block error) and prints the profile.
Usage: python scripts/peropyrene/wham.py --files 'runs/perop_dist_T500/tors_*.extxyz' --periodic --bins 72 \
           --out runs/perop_dist_T500/pmf_torsion
"""

import argparse
import glob
import json

import numpy as np
from ase.io import read

KB = 8.617333262e-5  # eV/K


def bias(s, s0, k, periodic):
    d = s - s0
    if periodic:
        d = np.radians((d + 180.0) % 360.0 - 180.0)
    return 0.5 * k * d * d


def wham(cvs, targets, ks, T, edges, periodic, tol=1e-7, it_max=100000):
    """cvs: one array of cv values per window. Returns the free energy per bin (eV; inf where unsampled)."""
    beta = 1.0 / (KB * T)
    centres = 0.5 * (edges[1:] + edges[:-1])
    H = np.array([np.histogram(c, edges)[0] for c in cvs], dtype=float)  # (windows, bins)
    N = H.sum(1)
    U = np.array([bias(centres, s0, k, periodic) for s0, k in zip(targets, ks)])  # (windows, bins)
    f = np.zeros(len(cvs))
    num = H.sum(0)
    for _ in range(it_max):
        den = (N[:, None] * np.exp(beta * (f[:, None] - U))).sum(0)
        P = np.where(num > 0, num / den, 0.0)
        f_new = -np.log((P[None] * np.exp(-beta * U)).sum(1)) / beta
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    with np.errstate(divide="ignore"):
        F = -np.log(P / P.sum()) / beta
    return F - F[np.isfinite(F)].min()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--periodic", action="store_true", help="cv in degrees, periodic (torsion)")
    ap.add_argument("--range", type=float, nargs=2, default=None, help="cv range (default: 0 360 or data range)")
    ap.add_argument("--bins", type=int, default=60)
    ap.add_argument("--skip-ps", type=float, default=0.0, help="drop the start of every window (ps)")
    ap.add_argument("--dt-fs", type=float, default=25.0, help="time between stored frames (fs)")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(f for p in args.files for f in glob.glob(p))
    windows = []
    for f in files:
        fr = read(f, ":")
        fr = fr[int(round(args.skip_ps * 1000 / args.dt_fs)):]
        if not fr or "k_bias" not in fr[0].info:
            continue
        windows.append(dict(file=f, cv=np.array([a.info["cv"] for a in fr]), s0=float(fr[0].info["cv_target"]),
                            k=float(fr[0].info["k_bias"]), T=float(fr[0].info["T"])))
    T = windows[0]["T"]
    if any(abs(w["T"] - T) > 1e-6 for w in windows):
        raise ValueError("windows at different temperatures")
    if args.range:
        lo, hi = args.range
    elif args.periodic:
        lo, hi = 0.0, 360.0
    else:
        allcv = np.concatenate([w["cv"] for w in windows])
        lo, hi = allcv.min(), allcv.max()
    edges = np.linspace(lo, hi, args.bins + 1)
    F = wham([w["cv"] for w in windows], [w["s0"] for w in windows], [w["k"] for w in windows], T, edges,
             args.periodic)
    Fb = []
    for b in range(args.blocks):
        cvs = [np.array_split(w["cv"], args.blocks)[b] for w in windows]
        Fb.append(wham(cvs, [w["s0"] for w in windows], [w["k"] for w in windows], T, edges, args.periodic))
    Fb = np.array(Fb)
    ok = np.all(np.isfinite(Fb), 0)
    err = np.full(len(F), np.nan)
    if ok.any():
        Fb_ok = Fb[:, ok] - Fb[:, ok].min(1, keepdims=True)
        err[ok] = Fb_ok.std(0, ddof=1) / np.sqrt(args.blocks)
    centres = 0.5 * (edges[1:] + edges[:-1])
    res = dict(files=files, T=T, n_frames=[len(w["cv"]) for w in windows], centres=centres.tolist(),
               F_eV=[float(x) if np.isfinite(x) else None for x in F],
               err_eV=[float(x) if np.isfinite(x) else None for x in err], args=vars(args))
    with open(args.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"{len(windows)} windows, {sum(res['n_frames'])} frames, T {T:.0f} K")
    for c, x, e in zip(centres, F, err):
        if np.isfinite(x):
            print(f"  {c:8.2f}  {x:7.3f} eV  +- {e:.3f}" if np.isfinite(e) else f"  {c:8.2f}  {x:7.3f} eV")


if __name__ == "__main__":
    main()
