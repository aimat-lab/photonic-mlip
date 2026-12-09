"""Free-energy profile from umbrella runs with independent seeds (2026-11-22). The torsion profile of the reaction beyond
150 deg is not converged in single 15-ps runs (the halves of one teacher run differ by up to 140 meV there), and the
block error of one run underestimates the spread between runs. Here: one profile per seed (wham.py, same windows,
bins and skip as pmf_compare.sh), the pooled profile (WHAM over the windows of all seeds) and its error from the spread
between seeds (standard deviation of the per-seed profiles after removing their mean offset over the bins below --fmax
sampled by all seeds, divided by sqrt(number of seeds)), in all bins sampled by every seed. Writes <out>.json in the
format of wham.py (centres, F_eV, err_eV) plus the per-seed profiles.
Usage: python scripts/peropyrene/pmf_seeds.py --cv torsion --dirs runs/a runs/b ... --out runs/x/pmf_torsion_seeds
"""

import argparse
import json
import pathlib
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wham import wham  # noqa: E402

CIS = ["dform_1.60", "dform_1.75", "dform_1.90", "dform_2.10"] + [f"gap_{d:.2f}" for d in (1.95, 2.05, 2.15, 2.25, 2.35,
                                                                                         2.45, 2.55)]
SET = {"torsion": dict(names=[f"tors_{t:03d}" for t in range(0, 181, 15)], periodic=True, range=(0.0, 360.0), bins=72),
       "dform_cis": dict(names=CIS, periodic=False, range=(1.45, 2.65), bins=48)}


def windows(d, cv, skip_ps=1.0, dt_fs=25.0):
    out = []
    for n in SET[cv]["names"]:
        f = pathlib.Path(d) / f"{n}.extxyz"
        if not f.exists():
            raise SystemExit(f"missing {f}")
        fr = read(f, ":")[int(round(skip_ps * 1000 / dt_fs)):]
        out.append(dict(cv=np.array([a.info["cv"] for a in fr]), s0=float(fr[0].info["cv_target"]),
                        k=float(fr[0].info["k_bias"]), T=float(fr[0].info["T"])))
    return out


def profile(ws, cv):
    s = SET[cv]
    edges = np.linspace(*s["range"], s["bins"] + 1)
    return wham([w["cv"] for w in ws], [w["s0"] for w in ws], [w["k"] for w in ws], ws[0]["T"], edges, s["periodic"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=list(SET), required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="one umbrella run directory per seed")
    ap.add_argument("--fmax", type=float, default=0.8, help="eV: bins used to align the per-seed profiles")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    s = SET[args.cv]
    per = [windows(d, args.cv) for d in args.dirs]
    Fs = np.array([profile(w, args.cv) for w in per])
    F = profile(sum(per, []), args.cv)
    fin_all = np.all(np.isfinite(Fs), 0) & np.isfinite(F)  # bins sampled by every seed
    ok = fin_all & (F < args.fmax)  # bins used to align the per-seed profiles
    A = Fs[:, fin_all] - (Fs[:, ok] - F[ok]).mean(1, keepdims=True)  # per-seed profiles aligned to the pooled one
    err = np.full(len(F), np.nan)
    if len(args.dirs) > 1:
        err[fin_all] = A.std(0, ddof=1) / np.sqrt(len(args.dirs))
    edges = np.linspace(*s["range"], s["bins"] + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    fin = lambda v: [float(x) if np.isfinite(x) else None for x in v]
    res = dict(dirs=args.dirs, n_seeds=len(args.dirs), T=per[0][0]["T"], centres=centres.tolist(), F_eV=fin(F),
               err_eV=fin(err), F_seeds_eV=[fin(x) for x in Fs], args=vars(args),
               n_frames=[[len(w["cv"]) for w in ws] for ws in per])
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"{args.cv}: {len(args.dirs)} seeds, {sum(map(sum, res['n_frames']))} frames")
    for c, x, e in zip(centres, F, err):
        if np.isfinite(x) and x < 1.0:
            print(f"  {c:8.2f}  {x:7.3f} eV" + (f"  +- {e:.3f}" if np.isfinite(e) else ""))


if __name__ == "__main__":
    main()
