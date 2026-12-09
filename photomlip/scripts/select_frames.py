"""Query-by-committee selection of student-MD frames for teacher labelling (active learning).

A committee of students trained with different seeds predicts forces on every frame of a trajectory; their
disagreement sigma_F = sqrt(mean over atoms and members of |F_m - mean F|^2) flags configurations the training data
do not pin down. Per trajectory, the --top frames with the largest sigma_F (at least --gap frames apart, so not one
event many times) are kept, plus --random others for coverage. Writes unlabelled frames (with sigma_F in info) for
scripts/label.py, and prints per-trajectory sigma_F statistics, which should fall from round to round.
--sharing N adds, per trajectory, the N frames with the largest sigma_F among those whose hydronium shares a proton
(sharing coordinate delta below --delta-max, H+(H2O)n only; scripts/cluster_hop_diagnosis.py), the configurations that
set the proton hop rate.
Usage: python scripts/select_frames.py traj.extxyz --models al/r0/m*/model.pt --top 15 --random 5 --out sel.extxyz
"""

import argparse
import pathlib
import sys

import numpy as np
import torch
from ase.io import read

from photomlip.data import collate, prepare, save
from photomlip.models import Potential

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


def committee_sigma(models, frames, batch=8):
    """sigma_F (eV/A) and the committee spread of the energy per atom (eV) for each frame."""
    sF, sE = [], []
    m0 = models[0]
    for s in range(0, len(frames), batch):
        items = [prepare(a, m0.elements, m0.descriptor.r_cut) for a in frames[s:s + batch]]
        Es, Fs = [], []
        for m in models:
            b = collate(items)
            E, F = m(b)
            Es.append((E.detach().double() + m.e_ref_total(b)) / b["n_atoms"].double())
            Fs.append(F.detach().double())
        Es, Fs = torch.stack(Es), torch.stack(Fs)  # (M, n_cfg), (M, n_atoms_total, 3)
        dF2 = ((Fs - Fs.mean(0)) ** 2).sum(-1).mean(0)  # per atom
        b = collate(items)
        n = b["n_atoms"].double()
        sF += torch.sqrt(torch.zeros(b["n_cfg"], dtype=torch.float64).index_add_(0, b["cfg"], dF2) / n).tolist()
        sE += Es.std(0).tolist()
    return np.array(sF), np.array(sE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--random", type=int, default=5)
    ap.add_argument("--gap", type=int, default=4, help="minimum index distance between selected frames")
    ap.add_argument("--skip", type=int, default=0, help="ignore the first frames of each trajectory (equilibration)")
    ap.add_argument("--every", type=int, default=1, help="read every k-th frame (--skip and --gap count read frames)")
    ap.add_argument("--sharing", type=int, default=0, help="extra frames per trajectory with a shared proton, by sigma_F")
    ap.add_argument("--delta-max", type=float, default=0.1, help="A, sharing coordinate threshold for --sharing")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    models = [Potential.load(m)[0].eval() for m in args.models]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    for f in args.frames:
        frames = read(f, f"::{args.every}")[args.skip:]
        if not frames:
            continue
        sF, sE = committee_sigma(models, frames)
        chosen = []

        def pick(order, n):
            m = len(chosen) + n
            for k in order:
                if len(chosen) == m:
                    break
                if all(abs(k - c) >= args.gap for c in chosen):
                    chosen.append(int(k))

        pick(np.argsort(-sF), args.top)
        n_shared = 0
        if args.sharing:
            from cluster_hop_diagnosis import delta_min
            dl = np.array([delta_min(a)[0] for a in frames])
            shared = np.flatnonzero(dl < args.delta_max)
            n_shared = len(shared)
            pick(shared[np.argsort(-sF[shared])], args.sharing)
        rest = np.setdiff1d(np.arange(len(frames)), chosen)
        chosen += rng.choice(rest, min(args.random, len(rest)), replace=False).tolist()
        for k in sorted(chosen):
            a = frames[k]
            a.info.update(sigma_F=float(sF[k]), sigma_E=float(sE[k]), frame=(k + args.skip) * args.every)
            save(out, [a])
        print(f"{f}: {len(frames)} frames, sigma_F median {1e3 * np.median(sF):.0f} "
              f"p90 {1e3 * np.percentile(sF, 90):.0f} max {1e3 * sF.max():.0f} meV/A"
              + (f"; {n_shared} with a shared proton" if args.sharing else "") + f"; selected {len(chosen)}", flush=True)


if __name__ == "__main__":
    main()
