"""Time the two chosen teachers on one device (cost per force evaluation vs system size and dtype).

Carbon: MACE-MATPES-r2SCAN-0 on rattled diamond supercells scaled to 2.5 g/cm3 (64, 216, 512, 1000 atoms).
Cluster: MACE-OMOL-0 XL on H+(H2O)_n (n = 21, 64; 64 and 193 atoms).
Usage: python scripts/time_gpu.py --device cuda [--out results.json]
"""

import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import torch
from ase.build import bulk

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sample_cluster import build_cluster  # noqa: E402

from photomlip.teachers import get_teacher  # noqa: E402

warnings.filterwarnings("ignore")


def carbon(rep, density=2.5):
    a = bulk("C", "diamond", a=3.567, cubic=True).repeat(rep)
    a.set_cell(a.cell * (3.51 / density) ** (1 / 3), scale_atoms=True)
    a.rattle(0.25, seed=1)
    return a


def time_calc(calc, atoms, n):
    atoms = atoms.copy()
    atoms.calc = calc
    atoms.get_forces()  # warm-up (compilation, neighbour list, CUDA init)
    t = time.perf_counter()
    for k in range(n):
        atoms.rattle(0.01, seed=k)
        atoms.get_forces()
    return (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=20, help="force evaluations per point")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    info = dict(device=args.device, torch=torch.__version__)
    if args.device == "cuda":
        info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    print(info, flush=True)
    rows = []
    systems = [("matpes-r2scan-0", "carbon", rep, carbon(rep)) for rep in (2, 3, 4, 5)]
    rng = np.random.default_rng(0)
    systems += [("omol-0", "cluster", n, build_cluster(n, rng)) for n in (21, 64)]
    for dtype in ("float32", "float64"):
        calcs = {}
        for teacher, system, size, atoms in systems:
            if teacher not in calcs:
                calcs[teacher] = get_teacher(teacher, dtype=dtype, threads=args.threads, device=args.device)
            dt = time_calc(calcs[teacher], atoms, args.n)
            mem = torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else float("nan")
            rows.append(dict(teacher=teacher, system=system, size=size, natoms=len(atoms), dtype=dtype, s_per_eval=dt,
                             max_mem_gib=mem))
            print(f"{teacher:16s} {system:8s} {len(atoms):5d} atoms {dtype}  {1e3 * dt:8.1f} ms/eval  "
                  f"{1e6 * dt / len(atoms):7.1f} us/atom  max mem {mem:.1f} GiB", flush=True)
        del calcs
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(dict(info=info, rows=rows), indent=1))


if __name__ == "__main__":
    main()
