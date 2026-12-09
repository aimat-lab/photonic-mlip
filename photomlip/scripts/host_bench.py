"""CPU step of a cosine student on one core, before (fast.FastStudent) and after (fast2.Fast2Student) the host
optimization, split into the same parts, in us per atom. The new neighbor-list cost is measured in a short MD
(velocity Verlet with the student's forces, Maxwell-Boltzmann start), which also gives the Verlet-list rebuild interval
and the integrator cost.
Usage: python scripts/host_bench.py <model.pt> <frames.extxyz> <name> <repeat> <T_K> <dt_fs> <out.json>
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

from photomlip.fast import FastStudent, NeighborCache, _density, _density_back, _power, _power_back  # noqa: E402
from photomlip.fast2 import Fast2Student  # noqa: E402
from photomlip.models import Potential  # noqa: E402


def best(fn, n, reps=5):
    fn()
    out = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(n):
            fn()
        out = min(out, (time.perf_counter() - t) / n)
    return out


def old_parts(m, atoms, n):
    st = FastStudent(m)
    d = st.desc
    N = len(atoms)
    pos = np.ascontiguousarray(atoms.positions, dtype=np.float64)
    s = np.array([d.elements.index(z) for z in atoms.numbers], dtype=np.int64)
    i, j, shift = NeighborCache(d.r_cut, 0.0)(pos, atoms.cell.array, atoms.pbc)
    floor = d.r_floor[s[i], s[j]] if d.r_floor is not None else np.zeros(len(i))
    x, state = d.forward(atoms)
    c = state[-1]
    gx = np.zeros_like(x)
    for k, p in enumerate(st.nets):
        sel = np.flatnonzero(s == k)
        z = ((x[sel] - p["mean"]) @ p["P"]) @ p["W"].T + p["b"]
        gx[sel] = ((-p["a"] * np.sin(z)) @ p["W"]) @ p["P"].T
    G = np.zeros_like(c)
    _power_back(c, gx, d.l_max, G)
    nl = NeighborCache(d.r_cut, 0.0)
    T = {}
    T["neighbor list"] = best(lambda: nl(pos, atoms.cell.array, atoms.pbc), n)

    def dens():
        cc = np.zeros_like(c)
        _density(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut, d.norm, d.rec, cc)

    T["density"] = best(dens, n)
    T["power spectrum"] = best(lambda: _power(c, d.l_max, np.empty_like(x)), n)

    def net():
        for k, p in enumerate(st.nets):
            sel = np.flatnonzero(s == k)
            xt = (x[sel] - p["mean"]) @ p["P"]
            z = xt @ p["W"].T + p["b"]
            _ = float((np.cos(z) @ p["a"]).sum())
            _ = ((-p["a"] * np.sin(z)) @ p["W"]) @ p["P"].T

    T["network (P, W, cos, sin, W^T, P^T)"] = best(net, n)
    T["power spectrum backward"] = best(lambda: _power_back(c, gx, d.l_max, np.zeros_like(c)), n)
    T["density backward + core"] = best(lambda: (_density_back(pos, s, i, j, shift, floor, d.n_max, d.l_max, d.r_cut,
                                                               d.norm, d.rec, G, np.zeros((N, 3))),
                                                 d.core(state)), n)
    T["total"] = best(lambda: st(atoms), n)
    return {k: v / N * 1e6 for k, v in T.items()}


def new_parts(m, atoms, n, T_K, dt_fs, md_steps):
    N = len(atoms)
    st = Fast2Student(m, skin=1.0)
    st(atoms)
    # static frame: the Verlet list is reused, so 'neighbor list' is the displacement check only
    st.timers = {}
    reps = 5
    best_tot, best_tm = 1e9, None
    for _ in range(reps):
        st.timers = {}
        for _ in range(n):
            st(atoms)
        if st.timers["total"] < best_tot:
            best_tot, best_tm = st.timers["total"], dict(st.timers)
    T = {k: v / n / N * 1e6 for k, v in best_tm.items()}
    st.timers = None
    pos0 = atoms.positions.copy()

    def rebuild():
        st.vl.ref = None
        st.energy_forces(pos0, atoms.cell.array, atoms.pbc)

    t_rebuild_step = best(rebuild, max(n // 4, 3)) / N * 1e6
    t_static_step = best(lambda: st.energy_forces(pos0, atoms.cell.array, atoms.pbc), n) / N * 1e6
    # short MD: rebuild interval and the real per-step cost including the integrator
    a = atoms.copy()
    MaxwellBoltzmannDistribution(a, temperature_K=T_K, rng=np.random.default_rng(0))
    mass = a.get_masses()[:, None]
    v = a.get_velocities()
    x = a.positions.copy()
    cell, pbc = a.cell.array, a.pbc
    dt = dt_fs * units.fs
    md = Fast2Student(m, skin=1.0)
    md._setup(a.numbers)
    E, F = md.energy_forces(x, cell, pbc)
    for _ in range(20):  # warm-up (pair cache sized, BLAS warm)
        v += 0.5 * dt * F / mass
        x += dt * v
        E, F = md.energy_forces(x, cell, pbc)
        v += 0.5 * dt * F / mass
    b0 = md.vl.builds
    md.timers = {}
    t = time.perf_counter()
    for _ in range(md_steps):
        v += 0.5 * dt * F / mass
        x += dt * v
        E, F = md.energy_forces(x, cell, pbc)
        v += 0.5 * dt * F / mass
    t_md = (time.perf_counter() - t) / md_steps / N * 1e6
    builds = md.vl.builds - b0
    T_md = {k: v_ / md_steps / N * 1e6 for k, v_ in md.timers.items()}
    # integrator alone (same numpy operations on the same arrays)
    Fz = F.copy()

    def integ():
        nonlocal v, x
        v += 0.5 * dt * Fz / mass
        x += dt * v
        v += 0.5 * dt * Fz / mass

    t_int = best(integ, 200) / N * 1e6
    interval = md_steps / max(builds, 1)
    T["neighbor list"] = T["neighbor list"] + (t_rebuild_step - t_static_step) / interval
    T["total"] = T["total"] + (t_rebuild_step - t_static_step) / interval
    return T, dict(parts=T_md, md_us_per_atom_step=t_md, integrator_us_per_atom=t_int, rebuild_interval=interval,
                   rebuild_extra_us_per_atom=t_rebuild_step - t_static_step, md_steps=md_steps, builds=builds,
                   T_K=T_K, dt_fs=dt_fs)


def main():
    model, frames, name, rep, T_K, dt_fs, out = sys.argv[1:8]
    m = Potential.load(model)[0].eval()
    atoms = read(frames, 0)
    rep = int(rep)
    if rep > 1:
        atoms = atoms.repeat((2, 2, 2) if rep == 8 else (rep, 1, 1))
    N = len(atoms)
    n = 200 if N < 100 else (40 if N < 1000 else 8)
    old = old_parts(m, atoms, n)
    new, md = new_parts(m, atoms, n, float(T_K), float(dt_fs), 400 if N < 1000 else 100)
    old["host total"] = old["total"] - old["network (P, W, cos, sin, W^T, P^T)"]
    new["host total"] = new["total"] - new["network (P, W, cos, sin, W^T, P^T)"]
    mdp = md["parts"]
    mdp["host total"] = mdp["total"] - mdp["network (P, W, cos, sin, W^T, P^T)"]
    print(f"{name}: N {N}; us per atom: old (static frame, list rebuilt every step) -> new (static frame) | new (MD)")
    for k in old:
        print(f"  {k:38s} {old[k]:8.2f} -> {new.get(k, float('nan')):8.2f}   ({old[k] / new.get(k, np.nan):5.1f}x)"
              f" | {mdp.get(k, float('nan')):8.2f} ({old[k] / mdp.get(k, np.nan):5.1f}x)")
    print(f"  MD with the new path: {md['md_us_per_atom_step']:.2f} us/atom/step incl. integrator "
          f"({md['integrator_us_per_atom']:.2f}); Verlet list rebuilt every {md['rebuild_interval']:.1f} steps")
    res = dict(name=name, N=N, old=old, new=new, md=md)
    if os.path.exists(out):
        allr = json.load(open(out))
        allr = [r for r in allr if r["name"] != name] + [res]
    else:
        allr = [res]
    json.dump(allr, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
