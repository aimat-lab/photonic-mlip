"""Compare free-energy profiles (wham.py output) of umbrella runs against a reference run: rms and max difference of
the profile shapes (mean offset removed, bins below --fmax in the reference) against the combined block error.
Usage: python scripts/peropyrene/pmf_table.py runs/perop_dist_T500 runs/perop_us_<student> [...] [--cv torsion]"""
import argparse
import json

import numpy as np


def load(d, cv):
    r = json.load(open(f"{d}/pmf_{cv}.json"))
    f = lambda v: np.array([np.nan if x is None else x for x in v])
    return np.array(r["centres"]), f(r["F_eV"]), f(r["err_eV"])


ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("runs", nargs="+")
ap.add_argument("--cv", nargs="+", default=["torsion", "dform_cis"])
ap.add_argument("--fmax", type=float, default=0.8, help="eV: only bins below this in the reference")
ap.add_argument("--show", action="store_true", help="print the profiles side by side")
args = ap.parse_args()
for cv in args.cv:
    c, F0, e0 = load(args.ref, cv)
    print(f"== {cv} (reference {args.ref})")
    for d in args.runs:
        _, F, e = load(d, cv)
        ok = np.isfinite(F0) & np.isfinite(F) & (F0 < args.fmax) & np.isfinite(e0) & np.isfinite(e)
        diff = F[ok] - F0[ok]
        diff -= diff.mean()
        z = diff / np.sqrt(e0[ok] ** 2 + e[ok] ** 2)
        print(f"  {d}: rms {1000 * np.sqrt(np.mean(diff**2)):5.1f} meV, max {1000 * np.abs(diff).max():5.1f} meV, "
              f"median combined block error {1000 * np.median(np.sqrt(e0[ok]**2 + e[ok]**2)):5.1f} meV, "
              f"rms z {np.sqrt(np.mean(z**2)):.2f} ({ok.sum()} bins)")
        if args.show:
            for i in np.flatnonzero(ok):
                print(f"     {c[i]:7.2f}  {F0[i]:6.3f} +- {e0[i]:.3f}   {F[i]:6.3f} +- {e[i]:.3f}")
