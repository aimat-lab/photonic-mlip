"""As step_compare.py, but for the optimized CPU path (fast2.Fast2Student, C kernels, Verlet list with a 1 A skin):
the full step is the mean over a short MD (velocity Verlet, Maxwell-Boltzmann start; cluster 300 K / 0.5 fs, argyrodite
600 K / 1 fs), so Verlet-list rebuilds are included as they occur; the per-part times come from the same steps.
Output: the step_compare.py JSON (breakeven.py reads T["full step (FastStudent)"]) with the parts under "T_parts".
Usage: python scripts/step_compare2.py <cluster frames> <cluster model> <argyrodite frames> <argyrodite model> <out.json>
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from ase import units  # noqa: E402
from ase.io import read  # noqa: E402
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution  # noqa: E402

from photomlip.fast2 import Fast2Student  # noqa: E402
from photomlip.models import Potential  # noqa: E402


def md_time(m, atoms, T_K, dt_fs, steps, warm=20):
    a = atoms.copy()
    MaxwellBoltzmannDistribution(a, temperature_K=T_K, rng=np.random.default_rng(0))
    mass = a.get_masses()[:, None]
    v, x = a.get_velocities(), a.positions.copy()
    cell, pbc, dt = a.cell.array, a.pbc, dt_fs * units.fs
    st = Fast2Student(m, skin=1.0)
    st._setup(a.numbers)
    E, F = st.energy_forces(x, cell, pbc)

    def step():
        nonlocal v, x, E, F
        v += 0.5 * dt * F / mass
        x += dt * v
        E, F = st.energy_forces(x, cell, pbc)
        v += 0.5 * dt * F / mass

    for _ in range(warm):
        step()
    b0 = st.vl.builds
    st.timers = {}
    t = time.perf_counter()
    for _ in range(steps):
        step()
    T = (time.perf_counter() - t) / steps
    parts = {k: v_ / steps * 1e3 for k, v_ in st.timers.items()}
    return T * 1e3, parts, steps / max(st.vl.builds - b0, 1), st


def run(name, model_path, atoms, T_K, dt_fs, steps):
    m = Potential.load(model_path)[0].eval()
    T_ms, parts, interval, st = md_time(m, atoms, T_K, dt_fs, steps)
    d, hp = m.descriptor, m.hparams
    N = len(atoms)
    s = np.array([list(m.elements).index(z) for z in atoms.numbers])
    rows = [int((s == k).sum()) for k in range(len(m.elements))]
    pairs = int(st.geo[:len(st.vl.i), 0].sum())
    D, K, h = d.dim, hp["K"], hp["h"]
    res = dict(name=name, N=N, elements=hp["elements"], rows=rows, D=D, K=K, h=h, r_cut=d.r_cut, nbrs=2 * pairs / N,
               net_MAC=2 * N * K * h, proj_MAC=2 * N * D * K, fused_MAC=2 * N * D * h,
               calls=2 * sum(r > 0 for r in rows), T={"full step (FastStudent)": T_ms}, T_parts=parts,
               cpu_path="fast2.Fast2Student (C kernels, block %d, %s backend), skin 1 A, MD %g K / %g fs, %d steps, "
                        "Verlet list rebuilt every %.1f steps" % (st.block, st.backend, T_K, dt_fs, steps, interval))
    print(name, f"N {N}: {T_ms:.3f} ms per MD step ({T_ms / N * 1e3:.2f} us/atom), list rebuilt every {interval:.1f} steps")
    for k, v in parts.items():
        print(f"   {k:38s} {v:8.3f} ms")
    return res


if __name__ == "__main__":
    out = []
    cl = read(sys.argv[1], 0)
    out.append(run("cluster", sys.argv[2], cl, 300, 0.5, 400))
    a52 = read(sys.argv[3], 0)
    for rep in [(1, 1, 1), (2, 1, 1), (2, 2, 2)]:
        n = int(np.prod(rep))
        out.append(run(f"argyrodite x{n}", sys.argv[4], a52.repeat(rep), 600, 1.0, 400 if n < 8 else 200))
    json.dump(out, open(sys.argv[5], "w"), indent=1)
