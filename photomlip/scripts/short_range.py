"""Short-range configurations for the teacher to label: the repulsive wall that thermal teacher MD never visits.

Without them a student has no repulsion below the shortest thermally sampled distance, and its MD collapses (atoms
fuse; seen in round 1 of H+(H2O)21). Each output frame is a teacher frame in which one random nearest pair of the
given kind is moved together (both atoms by half the change) to a distance drawn uniformly from [r_min, r_max].
An optional carry radius moves each partner's neighbours along (e.g. O with its own H for O-O). Frames where this
creates another contact below --dmin are rejected. Writes unlabelled frames for scripts/label.py.
Usage: python scripts/short_range.py data/cluster/*.extxyz --pairs O-H:0.6:0.85 H-H:0.7:1.4 O-O:1.9:2.4:1.15 --n 100 \
           --out data/cluster_sr/raw/short_range.extxyz
"""

import argparse
import pathlib

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

from photomlip.data import KEY_E, KEY_F, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--pairs", nargs="+", required=True, help="A-B:r_min:r_max[:carry] (A)")
    ap.add_argument("--dmin", type=float, default=0.6, help="reject frames with any other contact below this (A)")
    ap.add_argument("--n", type=int, default=100, help="frames per pair kind")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    pool = [a for f in args.frames for a in read(f, ":")]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    for spec in args.pairs:
        kinds, r_min, r_max, *carry = spec.split(":")
        A, B = kinds.split("-")
        r_min, r_max, carry = float(r_min), float(r_max), float(carry[0]) if carry else 0.0
        done = tries = 0
        while done < args.n and tries < 100 * args.n:
            tries += 1
            a = pool[rng.integers(len(pool))].copy()
            sym = np.array(a.get_chemical_symbols())
            i, j, d, D = neighbor_list("ijdD", a, r_max + 1.5)
            ok = (sym[i] == A) & (sym[j] == B) & (d > r_max) & (i != j)
            if not ok.any():
                continue
            k = rng.choice(np.flatnonzero(ok))
            r = rng.uniform(r_min, r_max)
            u = D[k] / d[k]
            pos = a.get_positions()
            group_i, group_j = [i[k]], [j[k]]
            if carry:
                group_i += list(j[(i == i[k]) & (d < carry) & (j != j[k])])
                group_j += list(j[(i == j[k]) & (d < carry) & (j != i[k])])
                if set(group_i) & set(group_j):
                    continue
            pos[group_i] += 0.5 * (d[k] - r) * u
            pos[group_j] -= 0.5 * (d[k] - r) * u
            a.set_positions(pos)
            moved = set(group_i) | set(group_j)
            i2, j2, d2 = neighbor_list("ijd", a, args.dmin)
            if len(d2) and any(x in moved or y in moved for x, y in zip(i2, j2)):
                continue
            a.calc = None
            a.info.pop(KEY_E, None)
            a.arrays.pop(KEY_F, None)
            a.info.update(source=f"short_range_{A}{B}", r_pair=float(r))
            save(out, [a])
            done += 1
        print(f"{spec}: {done} frames ({tries} tries)", flush=True)


if __name__ == "__main__":
    main()
