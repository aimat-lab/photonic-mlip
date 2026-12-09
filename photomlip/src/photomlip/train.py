"""Train a student potential on teacher-labelled configurations (energy + force matching).

Consecutive MD frames are correlated, so configurations are split into train/val/test by contiguous blocks of each
trajectory (`source`), not frame by frame.
Usage: python -m photomlip.train --data 'data/carbon/*.extxyz' --elements 6 --out runs/carbon_cos
"""

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from ase.neighborlist import neighbor_list

from .data import collate, expand, load, prepare
from .descriptors import PowerSpectrum
from .models import Potential, fit_e_ref


def block_split(frames, block, fracs, seed):
    """Assign contiguous blocks of `block` frames of each source to train / val / test."""
    rng = np.random.default_rng(seed)
    by_src = {}
    for k, a in enumerate(frames):
        by_src.setdefault(a.info.get("source", "?"), []).append(k)
    split = {"train": [], "val": [], "test": []}
    for idx in by_src.values():
        for s in range(0, len(idx), block):
            r = rng.random()
            name = "test" if r < fracs[1] else "val" if r < fracs[0] + fracs[1] else "train"
            split[name] += idx[s:s + block]
    return split


def min_distances(frames, elements, r_max=3.0):
    """Shortest distance per element pair over the frames (0 if never within r_max): the core radii."""
    idx = {z: k for k, z in enumerate(elements)}
    out = np.full((len(elements), len(elements)), np.inf)
    for a in frames:
        i, j, d = neighbor_list("ijd", a, r_max)
        s = np.array([idx[z] for z in a.numbers])
        np.minimum.at(out, (s[i], s[j]), d)
    return np.where(np.isinf(out), 0.0, out)


def evaluate(model, items, batch=8):
    """RMSE / MAE of energy per atom (meV/atom) and force components (meV/A)."""
    if not items:
        return dict(E_rmse=float("nan"), E_mae=float("nan"), F_rmse=float("nan"), F_mae=float("nan"), n=0)
    dE, dF, src_E = [], [], {}
    for s in range(0, len(items), batch):
        b = collate(items[s:s + batch], device=model.e_ref.device)
        E, F = model(b)
        e = ((E.detach().double() + model.e_ref_total(b) - b["E"]) / b["n_atoms"].double()).cpu().numpy()
        dE.append(e)
        dF.append((F.detach() - b["F"]).cpu().numpy().ravel())
    dE, dF = np.concatenate(dE), np.concatenate(dF)
    return dict(E_rmse=1e3 * float(np.sqrt(np.mean(dE**2))), E_mae=1e3 * float(np.mean(np.abs(dE))),
                F_rmse=1e3 * float(np.sqrt(np.mean(dF**2))), F_mae=1e3 * float(np.mean(np.abs(dF))), n=len(dE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True,
                    help="extxyz files or globs, optionally with an ASE slice: 'data/ref/*.extxyz@::5'")
    ap.add_argument("--train-only", nargs="*", default=[],
                    help="files used for training only, never in val/test (e.g. short-range wall data)")
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="files never trained on (whole trajectories), evaluated per file at the end")
    ap.add_argument("--elements", type=int, nargs="+", required=True)
    ap.add_argument("--r-cut", type=float, default=5.0)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--l-max", type=int, default=6)
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--kind", default="cos", choices=["cos", "cosR", "cos2L", "mlp"])
    ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--sigma-w", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-a", type=float, default=1.0,
                    help="learning-rate factor for the cosine readout a: with Adam every a_k moves by ~lr per step, so "
                         "the output moves ~h times that; ~1024/h keeps wider nets on the h = 1024 footing")
    ap.add_argument("--lr-w", type=float, default=1.0,
                    help="learning-rate factor for the cosine frequencies W: with Adam every W_jk moves by ~lr per step "
                         "and the inputs are whitened, so each phase moves ~K times that; ~256/K keeps wider inputs on "
                         "the K = 256 footing")
    ap.add_argument("--h2", type=int, default=None, help="cos2L: width of the second cosine layer (default h)")
    ap.add_argument("--sigma-w2", type=float, default=None,
                    help="cos2L: std of the second-layer phases at the start (default sigma_w); small values start the "
                         "second layer nearly linear in the first cosines")
    ap.add_argument("--skip", action="store_true",
                    help="cos2L: also read out the first cosines (a1 . cos(W1 x + b1)), so the start contains the "
                         "one-layer net")
    ap.add_argument("--lr-w2", type=float, default=None,
                    help="cos2L: learning-rate factor for W2; its h inputs move each phase by ~h times the step, so the "
                         "default lr_w * K / h moves W2's phases as fast as W's")
    ap.add_argument("--lin", action="store_true",
                    help="cos, cos2L: extra linear readout c . x of the preconditioned descriptor")
    ap.add_argument("--pc-power", type=float, default=1.0,
                    help="preconditioner whitening exponent: 1 = unit variance per principal component, 0.5 = variances "
                         "~ sqrt(lam), 0 = plain PCA (rescaled to a mean variance of 1)")
    ap.add_argument("--pc-raw", action="store_true",
                    help="preconditioner: PCA of the centred raw descriptor, without per-feature standardization")
    ap.add_argument("--wE", type=float, default=100.0, help="weight of (eV/atom)^2")
    ap.add_argument("--wF", type=float, default=1.0, help="weight of (eV/A)^2")
    ap.add_argument("--f-scale", type=float, default=0.0,
                    help="eV/A; configurations whose rms teacher force exceeds it get weight (f_scale/rms)^2, "
                         "i.e. a relative error tolerance (as GAP's per-configuration sigmas); 0 = off")
    ap.add_argument("--core", action="store_true",
                    help="learned repulsive pair core below the shortest distance per element pair in the --data "
                         "frames (models.PairCore); fitted mainly by --train-only short-range frames")
    ap.add_argument("--core-alphas", type=float, nargs="+", default=[2.0, 4.0, 8.0, 16.0],
                    help="exponents of the core terms (models.PairCore); the largest sets the steepest allowed wall")
    ap.add_argument("--clip", type=float, default=0.0,
                    help="clip the gradient norm to this (0 = off); the log shows the median and max norm per epoch")
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-train", type=int, default=0, help="subsample the training set (learning curves)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", help="cpu or cuda[:n]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = expand(args.data)
    frames = load(files)
    split = block_split(frames, args.block, (args.val_frac, args.test_frac), args.seed)
    rng = np.random.default_rng(args.seed)
    if args.max_train:
        split["train"] = sorted(rng.choice(split["train"], min(args.max_train, len(split["train"])), replace=False))
    r_core = min_distances(frames, args.elements) if args.core else None
    if args.train_only:
        extra = expand(args.train_only)
        new = load(extra)
        split["train"] += list(range(len(frames), len(frames) + len(new)))
        frames += new
        files += extra
    items = {k: [prepare(frames[i], args.elements, args.r_cut) for i in v] for k, v in split.items()}
    print({k: len(v) for k, v in items.items()}, "configurations from", len(files), "files", flush=True)

    desc = PowerSpectrum(args.elements, args.r_cut, args.n_max, args.l_max)
    net_kw = dict(h2=args.h2, sigma_w2=args.sigma_w2, skip=args.skip) if args.kind == "cos2L" else {}
    if args.lin:
        net_kw["lin"] = True
    net_kw = net_kw or None
    model = Potential(desc, args.elements, args.K, args.kind, args.h, args.sigma_w, core=args.core,
                      core_alphas=args.core_alphas, net_kw=net_kw)
    if args.core:
        model.core.r_c.copy_(torch.tensor(r_core))
        print("core radii (A):", {f"{a}-{b}": round(float(r_core[x, y]), 3) for x, a in enumerate(args.elements)
                                  for y, b in enumerate(args.elements) if x <= y}, flush=True)
    counts = [[int((it["s_idx"] == k).sum()) for k in range(len(args.elements))] for it in items["train"]]
    model.e_ref.copy_(torch.tensor(fit_e_ref(counts, [it["E"] for it in items["train"]])))
    with torch.no_grad():  # preconditioner from the descriptors of (up to) 400 training configurations
        sub = [items["train"][i] for i in rng.permutation(len(items["train"]))[:400]]
        X = torch.cat([model.descriptors(collate(sub[s:s + 20])) for s in range(0, len(sub), 20)])
        S = torch.cat([collate(sub[s:s + 20])["s_idx"] for s in range(0, len(sub), 20)])
        kept = [model.precond[k].fit(X[S == k], power=args.pc_power, standardize=not args.pc_raw) for k in range(len(args.elements))]
    print(f"descriptor dim {desc.dim} -> K {args.K}; variance kept {kept}", flush=True)
    dev = torch.device(args.device)
    model.to(dev)

    params = [p for p in model.parameters() if p.requires_grad]
    def named(*suffixes):
        return [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("nets.")
                and n.rsplit(".", 1)[-1] in suffixes and args.kind.startswith("cos")]
    readout, freqs, freqs2 = named("a", "a1"), named("W"), named("W2")
    lr_w2 = args.lr_w * args.K / args.h if args.lr_w2 is None else args.lr_w2
    rest = [p for p in params if all(p is not q for q in readout + freqs + freqs2)]
    groups = ([dict(params=rest, lr=args.lr)] + ([dict(params=readout, lr=args.lr * args.lr_a)] if readout else [])
              + ([dict(params=freqs, lr=args.lr * args.lr_w)] if freqs else [])
              + ([dict(params=freqs2, lr=args.lr * lr_w2)] if freqs2 else []))
    opt = torch.optim.Adam(groups)
    n_steps = args.epochs * math.ceil(len(items["train"]) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=n_steps,
                                                pct_start=0.05)
    best, log, t0 = float("inf"), [], time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(len(items["train"]))
        tot, gnorms = 0.0, []
        for s in range(0, len(perm), args.batch):
            b = collate([items["train"][i] for i in perm[s:s + args.batch]], device=dev)
            E, F = model(b, create_graph=True)
            target = ((b["E"] - model.e_ref_total(b)) / b["n_atoms"].double()).float()
            w = torch.ones(b["n_cfg"], device=dev)
            if args.f_scale:
                rms = torch.sqrt(torch.zeros(b["n_cfg"], device=dev).index_add_(0, b["cfg"], (b["F"] ** 2).sum(1))
                                 / (3 * b["n_atoms"]))
                w = torch.clamp(rms / args.f_scale, min=1.0) ** -2
            loss = (args.wE * torch.mean(w * (E / b["n_atoms"] - target) ** 2)
                    + args.wF * torch.mean(w[b["cfg"]][:, None] * (F - b["F"]) ** 2))
            opt.zero_grad()
            loss.backward()
            gnorms.append(float(torch.nn.utils.clip_grad_norm_(params, args.clip or float("inf"))))
            opt.step()
            sched.step()
            tot += float(loss.detach()) * b["n_cfg"]
        val = evaluate(model, items["val"])
        score = val["E_rmse"] / 1.0 + val["F_rmse"] / 50.0  # meV/atom and meV/A on comparable footing
        log.append(dict(epoch=ep, loss=tot / len(perm), lr=sched.get_last_lr()[0], time_s=time.time() - t0, **{f"val_{k}": v for k, v in val.items()}))
        print(f"ep {ep:4d} loss {tot / len(perm):.4e} val E {val['E_rmse']:.2f} meV/at F {val['F_rmse']:.1f} meV/A "
              f"({time.time() - t0:.0f} s) gnorm med {np.median(gnorms):.3g} max {max(gnorms):.3g}", flush=True)
        if score < best:
            best = score
            model.save(out / "model.pt", extra=dict(args=vars(args), epoch=ep))
    model = Potential.load(out / "model.pt")[0].to(dev)
    holdout = {f"{f}@{i}": evaluate(model, [prepare(a, args.elements, args.r_cut) for a in load([(f, i)])])
               for f, i in expand(args.holdout)}
    result = dict(args=vars(args), files=[f"{f}@{i}" for f, i in files], n={k: len(v) for k, v in items.items()},
                  val=evaluate(model, items["val"]), test=evaluate(model, items["test"]), holdout=holdout, log=log,
                  n_params=sum(p.numel() for p in model.nets.parameters()))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("test", result["test"], flush=True)
    for f, r in holdout.items():
        print(f"holdout {f}: E {r['E_rmse']:.2f} meV/atom, F {r['F_rmse']:.1f} meV/A ({r['n']} frames)", flush=True)


if __name__ == "__main__":
    main()
