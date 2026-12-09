"""Re-express a cosine student with (partially) whitened inputs for the analog matmuls, at no change of the function:
per element, with C the covariance of x~ = (x - mean) P on frames, x~' = x~ T and W1' = W1 T^-1 for T = C^(-q/2)
(symmetric; eps * mean eigenvalue added to the eigenvalues, as in the training whitening), so W1' x~' = W1 x~ in every
matmul of placement A (forward, and the backward W1^T one). Training wants plain PCA (the cosine nets fit better),
the hardware wants whitened inputs: its error scales with |x~| |w| per output
(photomlip.inject, noise and per-row fixed point), and directions of x~ with small variance otherwise drown in it.
q 1 gives C' = 1 (fully whitened); q 0 leaves the model as it is. Writes a model with P' = P T and W1' (and, for a
linear readout, c' = T^-1 c) and prints the digital force change on the frames (float32 round-off only).
Result 2026-11-08 (static, photomlip.inject): the opposite holds. The plain-PCA students add 1.2-1.9x LESS force
error per noise / weight / bit level than the whitened ones, and re-whitening them (q 1) costs 1.5-2x; not used.
Usage: python scripts/rebalance.py runs/imp2_cluster_pcp0/model.pt --frames 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' \
           --q 1 --out npu_inputs/cluster_2L_pcp0_rb1.pt
"""

import argparse

import numpy as np
import torch

from photomlip.data import collate, expand, load, prepare
from photomlip.models import Potential


def forces(model, items):
    return torch.cat([model(collate(items[s:s + 20]))[1].detach() for s in range(0, len(items), 20)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--frames", nargs="+", required=True, help="frames for the covariance of x~ (training-like)")
    ap.add_argument("--n", type=int, default=400, help="at most this many frames")
    ap.add_argument("--q", type=float, default=1.0, help="whitening power: T = C^(-q/2)")
    ap.add_argument("--eps", type=float, default=0.01,
                    help="added to the eigenvalues of C, relative to their mean (as in the training whitening)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    model, extra = Potential.load(args.model)
    model.eval()
    frames = load(expand(args.frames))
    rng = np.random.default_rng(0)
    frames = [frames[i] for i in sorted(rng.permutation(len(frames))[:args.n])]
    items = [prepare(a, model.elements, model.descriptor.r_cut) for a in frames]
    F0 = forces(model, items)
    with torch.no_grad():
        X = torch.cat([model.descriptors(collate(items[s:s + 20])) for s in range(0, len(items), 20)]).double()
        S = torch.cat([collate(items[s:s + 20])["s_idx"] for s in range(0, len(items), 20)])
        for k, (pre, net) in enumerate(zip(model.precond, model.nets)):
            Xt = (X[S == k] - pre.mean.double()) @ pre.P.double()
            Xt = Xt - Xt.mean(0)
            lam, U = torch.linalg.eigh(Xt.T @ Xt / len(Xt))
            lam = lam.clamp_min(0) + args.eps * lam.mean()
            T = U @ torch.diag(lam ** (-args.q / 2)) @ U.T
            Tinv = U @ torch.diag(lam ** (args.q / 2)) @ U.T
            pre.P.copy_((pre.P.double() @ T).float())
            net.W.copy_((net.W.double() @ Tinv).float())
            if getattr(net, "c", None) is not None:
                net.c.copy_((Tinv @ net.c.double()).float())
            print(f"element {model.elements[k]}: {len(Xt)} atoms, eigenvalues of C {lam.min():.3g} .. {lam.max():.3g}, "
                  f"|W1| {net.W.norm():.3g}", flush=True)
    F1 = forces(model, items)
    print(f"digital force change {1000 * (F1 - F0).pow(2).mean().sqrt():.4f} meV/A "
          f"(rms force {1000 * F0.pow(2).mean().sqrt():.0f} meV/A)")
    model.save(args.out, {**extra, "rebalanced": dict(source=args.model, q=args.q)})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
