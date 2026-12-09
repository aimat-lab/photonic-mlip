"""The reference: one MD step of a cosine student entirely on a digital device (CPU or GPU, torch float32), split into
the part the NPU can take over (the network: W x~ + b, cos, readout, and its backward sin, W^T g) and the rest
(neighbor list, descriptor, preconditioner, descriptor Jacobian, core, integrator). R replicas can be batched into
one call (the replicas are copies of one frame; only the cost matters here). --h-mult and --layers swap in a wider
or deeper cosine network with random weights (e.g. a committee of M students sharing one descriptor is h x M wide), to
see how the split moves when the network grows and the descriptor does not.
Usage: python scripts/step_breakdown.py --model npu_inputs/cluster.pt --frames npu_inputs/s12.extxyz --device cpu \
           --threads 1 8 --replicas 1
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # small matrices: threads only cost
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch
from ase import units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read
from ase.md.verlet import VelocityVerlet

from photomlip.data import collate, prepare
from photomlip.models import CosNet, Potential


def step(model, frames, dev, T, sync):
    def tick(key, t0):
        sync()
        t1 = time.perf_counter()
        T[key] += t1 - t0
        return t1

    t = time.perf_counter()
    items = [prepare(a, model.elements, model.descriptor.r_cut) for a in frames]
    t = tick("rest: neighbor list", t)
    b = collate(items, device=dev)
    b["pos"].requires_grad_(True)
    t = tick("rest: batching, transfer", t)
    x = model.descriptors(b)
    t = tick("rest: descriptor", t)
    xts, leaves, E = [], [], 0.0
    for k, pre in enumerate(model.precond):
        sel = (b["s_idx"] == k).nonzero().squeeze(1)
        xt = pre(x[sel])
        xts.append(xt)
        leaves.append(xt.detach().requires_grad_(True))
    t = tick("rest: preconditioner", t)
    for k, net in enumerate(model.nets):
        E = E + net(leaves[k]).sum()
    t = tick("NPU-able: network forward (W x + b, cos, readout)", t)
    g = torch.autograd.grad(E, leaves)
    t = tick("NPU-able: network backward (sin, W^T g)", t)
    outs, gouts = list(xts), list(g)
    if model.core is not None:
        e_core = model.core(b["pos"], b["s_idx"], b["i"], b["j"], b["shift"])
        if e_core.requires_grad:
            outs.append(e_core.sum())
            gouts.append(torch.ones((), dtype=e_core.dtype, device=dev))
    t = tick("rest: core", t)
    (dE,) = torch.autograd.grad(outs, b["pos"], grad_outputs=gouts)
    F = -dE.detach().cpu().numpy()
    tick("rest: descriptor Jacobian (forces), to host", t)
    return F


def step_fast(fs, atoms, T):
    """The same split for photomlip.fast.FastStudent (Numba + float32 BLAS, no torch)."""
    from photomlip.fast import _density, _density_back, _power, _power_back  # noqa: F401

    d = fs.desc
    t = time.perf_counter()

    def tick(key, t0):
        t1 = time.perf_counter()
        T[key] += t1 - t0
        return t1

    pos = np.ascontiguousarray(atoms.positions, dtype=np.float64)
    s = np.array([d.elements.index(z) for z in atoms.numbers], dtype=np.int64)
    i, j, shift = d.nlist(pos, atoms.cell.array, atoms.pbc)
    t = tick("rest: neighbor list", t)
    floor = d.r_floor[s[i], s[j]] if d.r_floor is not None else np.zeros(len(i))
    c = np.zeros((len(pos), d.n_species * d.n_max, (d.l_max + 1) ** 2), dtype=d.ctype)
    _density(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut, d.norm, d.rec, c)
    x = np.empty((len(pos), d.dim), dtype=d.ctype)
    _power(c, d.l_max, x)
    state = (pos, s, i, j, shift, floor, c)
    t = tick("rest: descriptor", t)
    gx = np.zeros_like(x)
    parts = []
    for k, p in enumerate(fs.nets):
        sel = np.flatnonzero(s == k)
        parts.append((sel, (x[sel] - p["mean"]) @ p["P"]))
    t = tick("rest: preconditioner", t)
    zs = []
    for (sel, xt), p in zip(parts, fs.nets):
        z = xt @ p["W"].T + p["b"]
        float((np.cos(z) @ p["a"]).sum())
        zs.append(z)
    t = tick("NPU-able: network forward (W x + b, cos, readout)", t)
    gts = []
    for z, p in zip(zs, fs.nets):
        gts.append((-p["a"] * np.sin(z)) @ p["W"])
    t = tick("NPU-able: network backward (sin, W^T g)", t)
    for (sel, _), gt, p in zip(parts, gts, fs.nets):
        gx[sel] = gt @ p["P"].T
    t = tick("rest: preconditioner", t)
    F = d.forces(state, gx)
    t = tick("rest: descriptor Jacobian (forces), to host", t)
    d.core(state)
    tick("rest: core", t)
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--replicas", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--h-mult", type=int, nargs="+", default=[1], help="network width h x this (cost only)")
    ap.add_argument("--layers", type=int, default=1, help="2: two cosine layers (cos2L, cost only)")
    ap.add_argument("--fast", action="store_true", help="time photomlip.fast.FastStudent instead of the torch path")
    ap.add_argument("--skin", type=float, default=0.0, help="Verlet skin of the fast neighbor list (A)")
    ap.add_argument("--json")
    args = ap.parse_args()

    dev = torch.device(args.device)
    model = Potential.load(args.model)[0].eval().to(dev)
    atoms = read(args.frames, 0)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    # the integrator: ASE velocity Verlet with forces given (its cost without any force evaluation)
    a = atoms.copy()
    a.calc = SinglePointCalculator(a, energy=0.0, forces=np.zeros((len(a), 3)))
    md = VelocityVerlet(a, 0.5 * units.fs)
    t = time.perf_counter()
    for _ in range(args.steps):
        md.step(np.zeros((len(a), 3)))
    t_int = 1e3 * (time.perf_counter() - t) / args.steps
    res = {}
    nets0 = model.nets
    for mult in args.h_mult:
      if mult != 1 or args.layers != 1:
          hp = model.hparams
          model.nets = torch.nn.ModuleList(CosNet(hp["K"], hp["h"] * mult, hp["sigma_w"], layers=args.layers)
                                           for _ in model.elements).to(dev)
          for net in model.nets:
              torch.nn.init.normal_(net.a, std=1e-3)
      else:
          model.nets = nets0
      macs = 2 * len(atoms) * sum(p.numel() for n, p in model.nets[0].named_parameters() if n.startswith("W"))
      print(f"network: h {model.hparams['h'] * mult}, layers {args.layers}: {macs / 1e6:.1f} M MAC per step (fwd + bwd)")
      for th in args.threads:
        torch.set_num_threads(th)
        for R in args.replicas:
            frames = [atoms] * R
            if args.fast:
                from photomlip.fast import FastStudent

                fs = FastStudent(model.cpu(), skin=args.skin)
                rng = np.random.default_rng(0)
                traj = [atoms.copy() for _ in range(args.steps)]
                for k, a in enumerate(traj):  # small random walk, so a skinned list is rebuilt now and then
                    a.positions = atoms.positions + 0.002 * k * rng.standard_normal((len(a), 3))
                run = lambda T, k: step_fast(fs, traj[k], T)  # noqa: E731
            else:
                run = lambda T, k: step(model, frames, dev, T, sync)  # noqa: E731
            for k in range(5):
                run(defaultdict(float), k)
            T = defaultdict(float)
            t0 = time.perf_counter()
            for k in range(args.steps):
                run(T, k)
            total = 1e3 * (time.perf_counter() - t0) / args.steps + t_int
            row = {k: 1e3 * v / args.steps for k, v in T.items()}
            row["rest: integrator (ASE velocity Verlet)"] = t_int
            npu = sum(v for k, v in row.items() if k.startswith("NPU-able"))
            row.update(total=total, npu_able=npu, rest=total - npu)
            res[f"{args.device}_threads{th}_R{R}_hx{mult}_L{args.layers}"] = row
            print(f"{args.device}, {th} thread(s), {R} replica(s): {total:.2f} ms per step "
                  f"({total / R:.2f} ms per replica-step); NPU-able {npu:.2f} ms ({100 * npu / total:.0f} %), "
                  f"rest {total - npu:.2f} ms")
            for k, v in sorted(row.items(), key=lambda kv: -kv[1]):
                if ":" in k:
                    print(f"   {k:52s} {v:7.3f} ms")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
