"""Split the host part of one CPU MD step (fast.py) into its kernels, single core.
Usage: python host_profile.py <model.pt> <frames.extxyz> [repeat]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time
import numpy as np
from ase.io import read
from photomlip.models import Potential
from photomlip.fast import FastStudent, NeighborCache, _density, _power, _power_back, _density_back, _core


def t(fn, n=200):
    fn()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1e3


m = Potential.load(sys.argv[1])[0]
atoms = read(sys.argv[2], 0)
rep = int(sys.argv[3]) if len(sys.argv) > 3 else 1
if rep > 1:
    atoms = atoms.repeat((rep, rep, rep) if rep in (2,) else (rep, 1, 1))
st = FastStudent(m)
d = st.desc
N = len(atoms)
pos = np.ascontiguousarray(atoms.positions, dtype=np.float64)
s = np.array([d.elements.index(z) for z in atoms.numbers], dtype=np.int64)
nl = NeighborCache(d.r_cut, 0.0)
i, j, shift = nl(pos, atoms.cell.array, atoms.pbc)
floor = d.r_floor[s[i], s[j]] if d.r_floor is not None else np.zeros(len(i))
L = (d.l_max + 1) ** 2
nch = d.n_species * d.n_max
c = np.zeros((N, nch, L), dtype=np.float32)
_density(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut, d.norm, d.rec, c)
x = np.empty((N, d.dim), dtype=np.float32)
_power(c, d.l_max, x)
gx = np.random.default_rng(0).standard_normal(x.shape).astype(np.float32)

T = {}
T["neighbor list (vesin, rebuilt)"] = t(lambda: NeighborCache(d.r_cut, 0.0)(pos, atoms.cell.array, atoms.pbc))
nl_skin = NeighborCache(d.r_cut, 1.0)
nl_skin(pos, atoms.cell.array, atoms.pbc)
T["neighbor list (skin 1 A, reused)"] = t(lambda: nl_skin(pos, atoms.cell.array, atoms.pbc))
T["species index + floor (python)"] = t(lambda: (np.array([d.elements.index(z) for z in atoms.numbers], dtype=np.int64),
                                                   d.r_floor[s[i], s[j]]))


def dens():
    cc = np.zeros((N, nch, L), dtype=np.float32)
    _density(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut, d.norm, d.rec, cc)


T["density c (per pair)"] = t(dens)
T["power spectrum (per atom)"] = t(lambda: _power(c, d.l_max, np.empty((N, d.dim), dtype=np.float32)))
T["forward() total"] = t(lambda: d.forward(atoms))


def pb():
    G = np.zeros_like(c)
    _power_back(c, gx, d.l_max, G)
    return G


G = pb()
T["power spectrum backward"] = t(pb)
T["density backward (per pair)"] = t(lambda: _density_back(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut, d.norm,
                                                           d.rec, G, np.zeros((N, 3))))
T["forces() total"] = t(lambda: d.forces((pos, s, i, j, shift, floor, c), gx))
T["core"] = t(lambda: d.core((pos, s, i, j, shift, floor, c)))
T["full step"] = t(lambda: st(atoms), 50)

pairs = len(i)
ops = {"density c (per pair)": pairs * 2 * d.n_max * L * 2,
       "power spectrum (per atom)": N * (nch * (nch + 1) // 2) * L * 2,
       "power spectrum backward": N * (nch * (nch + 1) // 2) * L * 4,
       "density backward (per pair)": pairs * d.n_max * L * 6}
print(f"N {N}, pairs (half list) {pairs}, neighbors/atom {2 * pairs / N:.1f}, channels {nch}, L {L}, D {d.dim}")
for k, v in T.items():
    extra = f"   {ops[k] / (v * 1e-3) / 1e9:5.2f} GFLOP/s ({ops[k] / N / 1e3:.0f} kFLOP/atom)" if k in ops else ""
    print(f"  {k:36s} {v:8.3f} ms  {v / N * 1e3:7.2f} us/atom{extra}")
