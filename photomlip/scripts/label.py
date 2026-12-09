"""Label frames with a teacher (energy, forces). Optionally keep only every k-th frame or a random subset, and skip
unphysical frames (atoms closer than --dmin, e.g. from a student that went off the rails; those are reported).
--fmax drops labelled frames whose largest teacher force exceeds it: in round 1 of H+(H2O)21, frames from collapsing
student MD (up to 70 eV/A, +1-3 eV/atom) dominated the fit and cost 5x in thermal force accuracy.
Usage: python scripts/label.py --teacher matpes-r2scan-0 --every 4 --out data/carbon_r1 frames1.extxyz ...
"""

import argparse
import pathlib

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

from photomlip.data import label, save
from photomlip.teachers import get_teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--dmin", type=float, default=0.6)
    ap.add_argument("--fmax", type=float, default=0.0, help="eV/A; skip frames with a larger teacher force (0 = off)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    calc = get_teacher(args.teacher, threads=args.threads, device=args.device)
    rng = np.random.default_rng(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in args.frames:
        frames = read(f, index=f"::{args.every}")
        if args.max and len(frames) > args.max:
            frames = [frames[i] for i in sorted(rng.choice(len(frames), args.max, replace=False))]
        fn = out / (pathlib.Path(f).stem + f"_{args.teacher}.extxyz")
        fn.unlink(missing_ok=True)
        bad = hot = 0
        for a in frames:
            d = neighbor_list("d", a, args.dmin)
            if len(d):
                bad += 1
                continue
            a.calc = calc
            F = a.get_forces()
            if args.fmax and np.linalg.norm(F, axis=1).max() > args.fmax:
                hot += 1
                continue
            save(fn, label(a, a.get_potential_energy(), F, **{**a.info, "teacher": args.teacher}))
        print(f"{f}: labelled {len(frames) - bad - hot}, skipped {bad} with atoms closer than {args.dmin} A"
              + (f" and {hot} with a teacher force above {args.fmax} eV/A" if args.fmax else ""), flush=True)


if __name__ == "__main__":
    main()
