"""Errors of students on labelled frames, per file: energy per atom and force RMSE, and the force RMSE relative to
the teacher's rms force on the same frames (the % numbers: 10 % = errors a tenth of a typical force).
In active learning this is the on-policy error: the students of round r on the frames their own MD visited, labelled
after the fact, before any student trained on them.
Usage: python scripts/eval_frames.py --models runs/a/model.pt runs/b/model.pt -- data/x/*.extxyz [--json out.json]
"""

import argparse
import json
import pathlib

import numpy as np
import torch

from photomlip.data import KEY_F, expand, load, prepare
from photomlip.models import Potential
from photomlip.train import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+", help="files or globs, optionally with an ASE slice (file@::5)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    models = {m: Potential.load(m)[0].eval() for m in args.models}
    res = {}
    for f, idx in expand(args.frames):
        frames = load([(f, idx)])
        if not frames:
            continue
        F_rms = float(1e3 * np.sqrt(np.mean(np.concatenate([a.arrays[KEY_F].ravel() for a in frames]) ** 2)))
        res[f] = dict(n=len(frames), F_rms_teacher=F_rms, models={})
        line = f"{pathlib.Path(f).name[:44]:44s} n={len(frames):4d} teacher F rms {F_rms:5.0f} |"
        for name, m in models.items():
            e = evaluate(m, [prepare(a, m.elements, m.descriptor.r_cut) for a in frames])
            e["F_rel"] = e["F_rmse"] / F_rms
            res[f]["models"][name] = e
            line += f" E {e['E_rmse']:6.1f} F {e['F_rmse']:5.0f} ({100 * e['F_rel']:3.0f}%)"
        print(line, flush=True)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
