"""Bias vs variance of a trained student: errors on its own train / val / test split, and per source on the test set.

Train error close to test error means the model cannot fit even the data it has seen (capacity or descriptor
limit); train error far below test error means it needs more (or more diverse) data.
Usage: python scripts/diagnose.py runs/r0_cluster_cos [runs/...]
"""

import json
import pathlib
import sys

import numpy as np
import torch

from photomlip.data import expand, load, prepare
from photomlip.models import Potential
from photomlip.train import block_split, evaluate

torch.set_num_threads(2)
for run in sys.argv[1:]:
    run = pathlib.Path(run)
    model, _ = Potential.load(run / "model.pt")
    hp = model.hparams
    if (run / "result.json").exists():
        args = json.loads((run / "result.json").read_text())["args"]
    else:  # still training (model.pt is the best checkpoint so far): assume the default split of the given data
        sysname = "carbon" if hp["elements"] == [6] else "cluster"
        args = dict(data=[f"data/{sysname}/*.extxyz"], block=50, val_frac=0.1, test_frac=0.1, seed=0, max_train=0)
        print(f"{run}: no result.json yet, assuming the default split of {args['data']}")
    frames = load(expand(args["data"]))
    split = block_split(frames, args["block"], (args["val_frac"], args["test_frac"]), args["seed"])
    if args["max_train"]:
        rng = np.random.default_rng(args["seed"])
        split["train"] = sorted(rng.choice(split["train"], min(args["max_train"], len(split["train"])), replace=False))
    print(f"== {run}  ({hp['kind']}, h={hp['h']}, K={hp['K']})")
    for name, idx in split.items():
        r = evaluate(model, [prepare(frames[i], hp["elements"], hp["descriptor"]["r_cut"]) for i in idx])
        print(f"  {name:5s} n={r['n']:4d}  E {r['E_rmse']:6.2f} meV/atom  F {r['F_rmse']:6.1f} meV/A")
    by_src = {}
    for i in split["test"]:
        by_src.setdefault(frames[i].info.get("source", "?"), []).append(i)
    for src, idx in sorted(by_src.items()):
        F = np.concatenate([frames[i].arrays["F_teacher"].ravel() for i in idx])
        r = evaluate(model, [prepare(frames[i], hp["elements"], hp["descriptor"]["r_cut"]) for i in idx])
        print(f"  test {src:38s} n={r['n']:4d}  F {r['F_rmse']:6.1f} meV/A of rms {1e3 * F.std():5.0f}"
              f"  ({100 * r['F_rmse'] / (1e3 * F.std()):4.1f} %)")
