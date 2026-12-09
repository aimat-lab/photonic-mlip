"""Stability of student MD: time to the first unphysical contact (any pair closer than --dmin) per trajectory, or
"blow-up" for a run that stopped because its integration diverged before any such contact was written.
Usage: python scripts/stability.py data/cluster_r2/raw/*.extxyz [--dmin 0.6] [--frame-fs 25]
"""

import argparse
import pathlib

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

ap = argparse.ArgumentParser()
ap.add_argument("frames", nargs="+")
ap.add_argument("--dmin", type=float, default=0.6)
ap.add_argument("--frame-fs", type=float, default=25.0, help="time between frames (stride x dt)")
args = ap.parse_args()
for f in args.frames:
    fr = read(f, ":")
    bad = np.array([len(neighbor_list("d", a, args.dmin)) > 0 for a in fr])
    first = f"{np.argmax(bad) * args.frame_fs / 1000:.2f} ps" if bad.any() else "never"
    blowup = pathlib.Path(f).with_suffix(".blowup")
    if blowup.exists() and not bad.any():
        first = "blow-up"  # the run stopped where its integration diverged (scripts/student_md.py)
    print(f"{f.split('/')[-1]:45s} {len(fr) * args.frame_fs / 1000:5.1f} ps  first contact < {args.dmin} A: {first:>8s}"
          f"  bad frames {bad.mean():5.1%}", flush=True)
