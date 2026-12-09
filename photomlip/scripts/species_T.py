"""Kinetic temperature per element of MD runs (scripts/npu_md.py output directories with momenta in traj.extxyz),
grouped by backend (NPU runs by placement, npu_H / npu_A), against the digital group: whether an error heats one
species (the argyrodite NPU runs in H have hot Li and a normal P/S/Cl framework). Per group: mean T per element over
runs (after --equil ps) with the standard error over runs, and the difference to digital.
Usage:
  python scripts/species_T.py runs/precision_argy_H_2L_K512/md/* [--equil 5] [--json out.json]
"""

import argparse
import json
import pathlib
from collections import defaultdict

import numpy as np
from ase import units
from ase.data import chemical_symbols
from ase.io import read


def run_T(d, equil_ps):
    d = pathlib.Path(d)
    meta = json.loads((d / "meta.json").read_text())
    a = meta.get("args", {})
    backend = meta.get("backend", a.get("backend"))
    if backend == "qant":
        backend = "npu_H" if a.get("proj") == "backend" else "npu_A"
    fr = read(d / "traj.extxyz", ":")
    fr = [x for x in fr if x.info["t_fs"] / 1000 >= equil_ps]
    m, Z = fr[0].get_masses(), fr[0].numbers
    ke = np.array([(x.get_momenta() ** 2).sum(-1) for x in fr]) / (2 * m)
    T = {chemical_symbols[z]: float(ke[:, Z == z].sum(1).mean() * 2 / (3 * (Z == z).sum() * units.kB))
         for z in np.unique(Z)}
    T["all"] = float(ke.sum(1).mean() * 2 / (3 * len(Z) * units.kB))
    return backend, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--equil", type=float, default=5.0)
    ap.add_argument("--json")
    args = ap.parse_args()
    groups = defaultdict(list)
    for d in args.runs:
        if (pathlib.Path(d) / "traj.extxyz").exists() and (pathlib.Path(d) / "meta.json").exists():
            b, T = run_T(d, args.equil)
            groups[b].append(T)
    keys = list(next(iter(groups.values()))[0])
    stat = {}
    for b, rs in groups.items():
        stat[b] = {k: (float(np.mean([r[k] for r in rs])),
                       float(np.std([r[k] for r in rs], ddof=1) / np.sqrt(len(rs))) if len(rs) > 1 else 0.0) for k in keys}
    print(f"{'backend':28s} {'runs':>4s} " + " ".join(f"{k:>16s}" for k in keys))
    for b in sorted(stat, key=lambda x: (x != "digital", x)):
        cells = []
        for k in keys:
            m, s = stat[b][k]
            dm = f" {m - stat['digital'][k][0]:+5.1f}" if "digital" in stat and b != "digital" else "      "
            cells.append(f"{m:6.1f}±{s:3.1f}{dm}")
        print(f"{str(b):28s} {len(groups[b]):4d} " + " ".join(f"{c:>16s}" for c in cells))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(groups=groups, stat=stat), indent=1))


if __name__ == "__main__":
    main()
