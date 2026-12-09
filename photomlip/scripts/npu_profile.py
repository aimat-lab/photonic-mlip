"""Time breakdown of one MD step of a cosine student on a backend: the stages of photomlip.engine.Engine.batch timed
one by one (neighbor list, descriptor, preconditioner, NPU/backend calls, host cos/sin, Jacobian backprop, core) plus
the ASE Langevin step around it, for one configuration per call or for R replicas batched into each call. Also the
digital student (torch on the host) for comparison.
Usage: python scripts/npu_profile.py --model npu_inputs/cluster.pt --frames npu_inputs/s12.extxyz --backend qant \
           --steps 50 --replicas 1 4 16 --threads 8
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # small matrices: threads only cost
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import json
import time
from collections import defaultdict

import numpy as np
import torch
from ase.io import read

from photomlip.data import collate, prepare
from photomlip.fast import _density, _power
from photomlip.engine import Engine, KeepCoresWarm, get_backend
from photomlip.models import Potential


def profiled_batch(eng, frames, T):
    """Engine.batch with a timer around each stage; adds the seconds to T."""
    d = eng.desc

    def tick(key, t0):
        t1 = time.perf_counter()
        T[key] += t1 - t0
        return t1

    t = time.perf_counter()
    xs, states = [], []
    for a in frames:
        pos = np.ascontiguousarray(a.positions, dtype=np.float64)
        s = np.array([d.elements.index(z) for z in a.numbers], dtype=np.int64)
        i, j, shift = d.nlist(pos, a.cell.array, a.pbc)
        t = tick("host: neighbor list", t)
        floor = d.r_floor[s[i], s[j]] if d.r_floor is not None else np.zeros(len(i))
        c = np.zeros((len(pos), d.n_species * d.n_max, (d.l_max + 1) ** 2), dtype=d.ctype)
        _density(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut, d.norm, d.rec, c)
        x = np.empty((len(pos), d.dim), dtype=d.ctype)
        _power(c, d.l_max, x)
        xs.append(x)
        states.append((pos, s, i, j, shift, floor, c))
        t = tick("host: descriptor", t)
    gxs = [np.zeros_like(x) for x in xs]
    for k in range(len(eng.W)):
        sels = [np.flatnonzero(st[1] == k) for st in states]
        xt = (np.concatenate([x[sel] for x, sel in zip(xs, sels)]) - eng.mean[k]) @ eng.P[k]
        t = tick("host: preconditioner", t)
        z = eng.be.linear(xt, eng.W[k])
        t = tick("NPU: forward matmul", t)
        z = z + eng.b[k]
        c_, s_ = eng._cos(z), eng._sin(z)
        float((c_ @ eng.a[k]).sum())
        g = -eng.a[k] * s_
        t = tick("host: cos, sin, readout", t)
        gt = eng.be.linear(g, eng.Wt[k])
        t = tick("NPU: backward matmul", t)
        gx = gt.astype(np.float32) @ eng.P[k].T
        off = np.cumsum([0] + [len(sel) for sel in sels])
        for f, sel in enumerate(sels):
            gxs[f][sel] = gx[off[f]:off[f + 1]]
        t = tick("host: preconditioner", t)
    for f, st in enumerate(states):
        d.core(st)
        t = tick("host: core", t)
        d.forces(st, gxs[f])
        t = tick("host: Jacobian (forces)", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--backend", default="reference")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--replicas", type=int, nargs="+", default=[1])
    ap.add_argument("--threads", type=int, nargs="+", default=[8])
    ap.add_argument("--warm", type=int, nargs="+", default=[0],
                    help="0: as is; n > 0: pin to n cores with busy loops beside (engine.KeepCoresWarm)")
    ap.add_argument("--json")
    args = ap.parse_args()

    model = Potential.load(args.model)[0].eval()
    frames = read(args.frames, ":")
    res = {}
    with get_backend(args.backend) as be:
        eng = Engine(model, be, "A", host="fast")
        for th in args.threads:
            torch.set_num_threads(th)
            for warm in args.warm:
                with KeepCoresWarm(warm) if warm else contextlib.nullcontext():
                    for R in args.replicas:
                        res[f"threads{th}_warm{warm}_R{R}"] = profile(eng, frames[:R], args.steps, th, warm)
                    res[f"threads{th}_warm{warm}_digital"] = digital(model, frames[0], args.steps, th, warm)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


def profile(eng, batch, steps, th, warm):
    profiled_batch(eng, batch, defaultdict(float))  # warm-up
    T = defaultdict(float)
    t0 = time.perf_counter()
    for _ in range(steps):
        profiled_batch(eng, batch, T)
    wall = (time.perf_counter() - t0) / steps
    row = {k: 1e3 * v / steps for k, v in T.items()}
    row["total"] = 1e3 * wall
    print(f"threads {th}, warm {warm}, {len(batch)} replica(s) per call: {1e3 * wall:.1f} ms per step "
          f"({1e3 * wall / len(batch):.1f} ms per replica-step)")
    for k, v in sorted(row.items(), key=lambda kv: -kv[1]):
        if k != "total":
            print(f"   {k:28s} {v:7.2f} ms")
    return row


def digital(model, frame, steps, th, warm):
    """The digital student, whole step on the host."""
    b = collate([prepare(frame, model.elements, model.descriptor.r_cut)])
    model(b)
    t0 = time.perf_counter()
    for _ in range(steps):
        b = collate([prepare(frame, model.elements, model.descriptor.r_cut)])
        model(b)
    ms = 1e3 * (time.perf_counter() - t0) / steps
    print(f"threads {th}, warm {warm}: digital student (torch, host only) {ms:.1f} ms per step")
    return ms


if __name__ == "__main__":
    main()
