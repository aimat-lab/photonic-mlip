"""Kinetic temperature of NPU runs against digital windows of the same length (scripts/npu_md.py output directories,
steps.npz). Per NPU run: mean T after --equil ps; the digital runs are cut into non-overlapping windows of that length
(after --equil), whose means give the spread a single run of that length has. Reports the excess over the digital mean,
its z-score against the window spread, and the fraction of digital windows at or above the NPU value.
Usage:
  python scripts/npu_T_windows.py --npu runs/npu_argy/argy_final_npu_H_T600 --ref 'runs/argy_md_check/cos2L_K512_ep300_T600/digital_s*'
"""

import argparse
import glob
import json
import pathlib

import numpy as np


def temps(d, equil_ps):
    d = pathlib.Path(d)
    dt = json.loads((d / "meta.json").read_text()).get("args", {}).get("dt", 1.0)
    T = np.load(d / "steps.npz")["T_kin"]
    return T[int(equil_ps * 1000 / dt):], dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True, help="digital run dirs (globs allowed)")
    ap.add_argument("--equil", type=float, default=2.0, help="ps skipped at the start of each run")
    args = ap.parse_args()
    refs = [temps(r, args.equil) for g in args.ref for r in sorted(glob.glob(g))]
    Tref = np.mean([T.mean() for T, _ in refs])
    print(f"digital: {len(refs)} runs, T {Tref:.2f} K")
    for run in args.npu:
        T, dt = temps(run, args.equil)
        n = len(T)
        w = np.array([Tr[k * n:(k + 1) * n].mean() for Tr, _ in refs for k in range(len(Tr) // n)])
        dT = T.mean() - Tref
        print(f"{pathlib.Path(run).name:40s} {n * dt / 1000:6.1f} ps  T {T.mean():7.2f}  excess {dT:+6.2f} K "
              f"({100 * dT / Tref:+.2f} %)  window sd {w.std(ddof=1):5.2f} (n {len(w)})  z {dT / w.std(ddof=1):+5.2f}  "
              f"windows >= NPU {np.mean(w >= T.mean()):.2f}")


if __name__ == "__main__":
    main()
