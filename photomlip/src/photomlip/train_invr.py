"""Train a 1/r student (photomlip.invr) on teacher-labelled frames of one molecule (energy + force matching), with the
recipe of photomlip.train: Adam with per-group learning rates (readout, W, W2), one-cycle schedule, contiguous blocks
of each trajectory file for train / val / test, the best epoch on val E + F / 50 kept. The preconditioner defaults to
plain PCA of the raw descriptor (--pc-power 0, no per-feature standardization), the choice of 2026-11-08: more
accurate cosine students and no amplification of the NPU's error in P^T.
Usage: python -m photomlip.train_invr --data 'runs/perop_dist_T500/*.extxyz' --kind cos --out runs/invr_cos
"""

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from ase.io import read

from .data import KEY_E, KEY_F, expand
from .invr import InvRPotential, n_mac


def load_frames(patterns):
    """Positions (n, N, 3), energies (n,), forces (n, N, 3), source file per frame, atomic numbers."""
    pos, E, F, src, numbers = [], [], [], [], None
    for f, index in expand(patterns):
        for a in read(f, index=index):
            if numbers is None:
                numbers = a.numbers.tolist()
            elif a.numbers.tolist() != numbers:
                raise ValueError(f"{f}: atom order differs")
            pos.append(a.positions)
            E.append(a.info[KEY_E])
            F.append(a.arrays[KEY_F])
            src.append(f)
    return np.array(pos), np.array(E), np.array(F), src, numbers


def block_split(src, block, fracs, seed):
    """Contiguous blocks of `block` frames of each source file to train / val / test (as photomlip.train)."""
    rng = np.random.default_rng(seed)
    by_src = {}
    for k, s in enumerate(src):
        by_src.setdefault(s, []).append(k)
    split = {"train": [], "val": [], "test": []}
    for idx in by_src.values():
        for s in range(0, len(idx), block):
            r = rng.random()
            name = "test" if r < fracs[1] else "val" if r < fracs[0] + fracs[1] else "train"
            split[name] += idx[s:s + block]
    return {k: np.array(v, dtype=int) for k, v in split.items()}


def evaluate(model, pos, E, F, batch=256):
    """RMSE of the energy (meV per molecule) and force components (meV/A)."""
    if not len(pos):
        return dict(E_rmse=float("nan"), F_rmse=float("nan"), n=0)
    dE, dF = [], []
    for s in range(0, len(pos), batch):
        e, f = model(pos[s:s + batch])
        dE.append((e.detach().double() + model.e_shift - E[s:s + batch]).cpu().numpy())
        dF.append((f.detach().double() - F[s:s + batch]).cpu().numpy().ravel())
    dE, dF = np.concatenate(dE), np.concatenate(dF)
    return dict(E_rmse=1e3 * float(np.sqrt(np.mean(dE**2))), F_rmse=1e3 * float(np.sqrt(np.mean(dF**2))), n=len(dE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="extxyz files or globs, optionally with '@slice'")
    ap.add_argument("--holdout", nargs="*", default=[], help="files never trained on, evaluated per file at the end")
    ap.add_argument("--K", type=int, default=256)
    ap.add_argument("--kind", default="cos", choices=["cos", "cos2L", "mlp"])
    ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--sigma-w", type=float, default=1.0)
    ap.add_argument("--h2", type=int, default=None)
    ap.add_argument("--sigma-w2", type=float, default=None)
    ap.add_argument("--skip", action="store_true")
    ap.add_argument("--pc-power", type=float, default=0.0)
    ap.add_argument("--pc-standardize", type=float, default=0.0,
                    help="divide each 1/r feature by std^q before the PCA (0 = raw, 1 = standardized); on the NPU the "
                         "projection's error scales with the whole input vector, so q > 0 keeps the stiff bonds, which "
                         "move 1/r least, from drowning in it")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32, help="molecules per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-a", type=float, default=1.0)
    ap.add_argument("--lr-w", type=float, default=1.0)
    ap.add_argument("--lr-w2", type=float, default=None)
    ap.add_argument("--wE", type=float, default=100.0, help="weight of (eV/atom)^2")
    ap.add_argument("--wF", type=float, default=1.0, help="weight of (eV/A)^2")
    ap.add_argument("--clip", type=float, default=50.0)
    ap.add_argument("--block", type=int, default=40, help="frames per contiguous split block (1 ps at 25 fs)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-train", type=int, default=0, help="subsample the training set (learning curves)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    pos, E, F, src, numbers = load_frames(args.data)
    split = block_split(src, args.block, (args.val_frac, args.test_frac), args.seed)
    rng = np.random.default_rng(args.seed)
    if args.max_train:
        split["train"] = np.sort(rng.choice(split["train"], min(args.max_train, len(split["train"])), replace=False))
    print({k: len(v) for k, v in split.items()}, f"frames of {len(numbers)} atoms from {len(set(src))} files", flush=True)
    net_kw = {k: v for k, v in dict(h2=args.h2, sigma_w2=args.sigma_w2, skip=args.skip or None).items()
              if v is not None} if args.kind == "cos2L" else None
    model = InvRPotential(numbers, args.K, args.kind, args.h, args.sigma_w, net_kw)
    tr = split["train"]
    model.e_shift.fill_(float(E[tr].mean()))
    with torch.no_grad():
        X = model.descriptors(torch.tensor(pos[tr[rng.permutation(len(tr))[:20000]]], dtype=torch.float32))
        kept = model.precond.fit(X, power=args.pc_power, standardize=args.pc_standardize)
        model.feat_scale.copy_(X.double().std(0).clamp_min(1e-8) ** args.pc_standardize)
    print(f"descriptor dim {model.dim} -> K {args.K}; variance kept {kept:.6f}", flush=True)
    model.to(dev)
    T = {k: (torch.tensor(pos[v], dtype=torch.float32, device=dev), torch.tensor(E[v], device=dev),
             torch.tensor(F[v], dtype=torch.float32, device=dev)) for k, v in split.items()}
    n_atoms = len(numbers)

    params = [p for p in model.parameters() if p.requires_grad]
    readout, freqs, freqs2 = [], [], []
    if args.kind.startswith("cos"):
        net = model.net
        readout = [net.a] + ([net.a1] if net.a1 is not None else [])
        freqs = [net.W]
        freqs2 = [net.W2] if net.W2 is not None else []
    lr_w2 = args.lr_w * args.K / args.h if args.lr_w2 is None else args.lr_w2
    rest = [p for p in params if all(p is not q for q in readout + freqs + freqs2)]
    groups = ([dict(params=rest, lr=args.lr)] + ([dict(params=readout, lr=args.lr * args.lr_a)] if readout else [])
              + ([dict(params=freqs, lr=args.lr * args.lr_w)] if freqs else [])
              + ([dict(params=freqs2, lr=args.lr * lr_w2)] if freqs2 else []))
    opt = torch.optim.Adam(groups)
    n_train = len(tr)
    n_steps = args.epochs * math.ceil(n_train / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=n_steps,
                                                pct_start=0.05)
    Pt, Et, Ft = T["train"]
    best, log, t0 = float("inf"), [], time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        tot, gnorms = 0.0, []
        for s in range(0, n_train, args.batch):
            b = perm[s:s + args.batch]
            e, f = model(Pt[b], create_graph=True)
            target = ((Et[b] - model.e_shift) / n_atoms).float()
            loss = args.wE * torch.mean((e / n_atoms - target) ** 2) + args.wF * torch.mean((f - Ft[b]) ** 2)
            opt.zero_grad()
            loss.backward()
            gnorms.append(float(torch.nn.utils.clip_grad_norm_(params, args.clip or float("inf"))))
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
        model.eval()
        val = evaluate(model, *T["val"])
        score = val["E_rmse"] / n_atoms + val["F_rmse"] / 50.0  # meV/atom and meV/A as in photomlip.train
        log.append(dict(epoch=ep, loss=tot / n_train, lr=sched.get_last_lr()[0], time_s=time.time() - t0,
                        **{f"val_{k}": v for k, v in val.items()}))
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"ep {ep:4d} loss {tot / n_train:.4e} val E {val['E_rmse']:.1f} meV F {val['F_rmse']:.1f} meV/A "
                  f"({time.time() - t0:.0f} s) gnorm med {np.median(gnorms):.3g} max {max(gnorms):.3g}", flush=True)
        if score < best:
            best = score
            model.save(out / "model.pt", extra=dict(args=vars(args), epoch=ep))
    model = InvRPotential.load(out / "model.pt")[0].to(dev).eval()
    holdout = {}
    for f, i in expand(args.holdout):
        p, e, fo, _, num = load_frames([f"{f}@{i}"])
        model.check(num)
        holdout[f"{f}@{i}"] = evaluate(model, torch.tensor(p, dtype=torch.float32, device=dev),
                                       torch.tensor(e, device=dev), torch.tensor(fo, dtype=torch.float32, device=dev))
    result = dict(args=vars(args), n={k: len(v) for k, v in split.items()}, val=evaluate(model, *T["val"]),
                  test=evaluate(model, *T["test"]), holdout=holdout, log=log, variance_kept=kept,
                  n_params=sum(p.numel() for p in model.net.parameters()), mac_per_molecule=n_mac(model))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("val", result["val"], "test", result["test"], flush=True)
    for f, r in holdout.items():
        print(f"holdout {f}: E {r['E_rmse']:.1f} meV, F {r['F_rmse']:.1f} meV/A ({r['n']} frames)", flush=True)


if __name__ == "__main__":
    main()
