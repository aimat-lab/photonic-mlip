"""CPU step split of two cosine students on one core (fast.py path, no neighbor skin): descriptor, preconditioner
projection, network, Jacobian, core; plus atoms, neighbors, MACs per step and NPU calls per step on path A.
Argyrodite cells are repeats of the 52-atom frame (x1, x2, x8).
Usage: python scripts/step_compare.py <cluster frames> <cluster model> <argyrodite frames> <argyrodite model> <out.json>
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time
import numpy as np
from ase.io import read
from photomlip.models import Potential
from photomlip.fast import FastStudent, _power_back, _density_back

def timeit(fn, n):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3

def run(name, model_path, atoms, n=60):
    m = Potential.load(model_path)[0]
    st = FastStudent(m)
    d = st.desc
    x, state = d.forward(atoms)
    pos, s, i, j, shift, floor, c = state
    N = len(atoms)
    hp = m.hparams
    D, K, h = d.dim, hp["K"], hp["h"]
    T = {}
    T["nlist+descriptor"] = timeit(lambda: d.forward(atoms), n)
    def proj():
        out = []
        for k, p in enumerate(st.nets):
            sel = np.flatnonzero(s == k)
            out.append((x[sel] - p["mean"]) @ p["P"])
        return out
    xts = proj()
    T["projection fwd"] = timeit(proj, n)
    def net():
        gs = []
        for k, p in enumerate(st.nets):
            z = xts[k] @ p["W"].T + p["b"]
            e = np.cos(z) @ p["a"]
            g = (-p["a"] * np.sin(z)) @ p["W"]
            gs.append(g)
        return gs
    gs = net()
    T["network (W, cos, sin, W^T)"] = timeit(net, n)
    def projb():
        for k, p in enumerate(st.nets):
            _ = gs[k] @ p["P"].T
    T["projection bwd"] = timeit(projb, n)
    gx = np.zeros_like(x)
    for k, p in enumerate(st.nets):
        gx[np.flatnonzero(s == k)] = gs[k] @ p["P"].T
    T["Jacobian"] = timeit(lambda: d.forces(state, gx), n)
    T["core"] = timeit(lambda: d.core(state), n)
    T["full step (FastStudent)"] = timeit(lambda: st(atoms), n)
    rows = [int((s == k).sum()) for k in range(len(st.nets))]
    res = dict(name=name, N=N, elements=hp["elements"], rows=rows, D=D, K=K, h=h, r_cut=d.r_cut,
               nbrs=2 * len(i) / N, net_MAC=2 * N * K * h, proj_MAC=2 * N * D * K, fused_MAC=2 * N * D * h,
               calls=2 * sum(r > 0 for r in rows), T=T)
    print(name, {k: v for k, v in res.items() if k != "T"})
    for k, v in T.items():
        print(f"   {k:30s} {v:7.3f} ms")
    return res

if __name__ == "__main__":
    import json
    out = []
    cl = read(sys.argv[1], 0)
    out.append(run("cluster", sys.argv[2], cl))
    a52 = read(sys.argv[3], 0)
    for rep in [(1, 1, 1), (2, 1, 1), (2, 2, 2)]:
        out.append(run(f"argyrodite x{np.prod(rep)}", sys.argv[4], a52.repeat(rep), n=60 if np.prod(rep) < 8 else 20))
    json.dump(out, open(sys.argv[5], "w"), indent=1)
