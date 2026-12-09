"""Teacher MD for the protonated water cluster H+(H2O)_n (default n = 21, 64 atoms, charge +1, singlet).

The excess proton hops between waters (Grotthuss mechanism, Eigen <-> Zundel) on the sub-ps to ps time scale, so
reactive events are frequent in short MD. Start: random packing of n waters at liquid density with one hydronium,
pre-relaxed with the teacher, or a frame of an earlier run (--start file@index, e.g. an equilibrated reference frame);
then Langevin MD (BAOAB, friction 0.01/fs) at T (dt 0.5 fs). Every `stride` steps the configuration is written with
the teacher's energy and forces.
Usage: python scripts/sample_cluster.py --teacher omol-0 --T 300 --ps 10 --seed 0 --out data/cluster
"""

import argparse
import pathlib
import time

import numpy as np
from ase import Atoms, units
from ase.io import read
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import BFGS

from photomlip.data import label, save
from photomlip.teachers import get_teacher


def random_orientation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


WATER_H = 0.957 * np.array([[np.sin(0.912), 0, np.cos(0.912)], [-np.sin(0.912), 0, np.cos(0.912)]])  # HOH 104.5 deg
HYDRONIUM_H = 0.98 * np.array([[0.943, 0, 0.333], [-0.471, 0.816, 0.333], [-0.471, -0.816, 0.333]])  # pyramidal


def build_cluster(n, rng):
    R = (n * 30.0 * 3 / (4 * np.pi)) ** (1 / 3)  # ~30 A^3 per water
    while True:
        O = []
        for _ in range(100000):
            p = rng.uniform(-R, R, 3)
            if np.linalg.norm(p) < R and all(np.linalg.norm(p - q) > 2.65 for q in O):
                O.append(p)
                if len(O) == n:
                    break
        if len(O) == n:
            break
    O = np.array(O)
    ion = int(np.argmin(np.linalg.norm(O, axis=1)))  # hydronium near the centre
    pos, sym = [], []
    for k, o in enumerate(O):
        Hloc = HYDRONIUM_H if k == ion else WATER_H
        for _ in range(200):
            H = o + Hloc @ random_orientation(rng).T
            others = np.array(pos) if pos else np.zeros((0, 3))
            if len(others) == 0 or np.min(np.linalg.norm(others[None] - H[:, None], axis=2)) > 1.4:
                break
        pos += [o, *H]
        sym += ["O"] + ["H"] * len(H)
    a = Atoms(sym, positions=pos)
    a.info.update(charge=1, spin=1)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="omol-0")
    ap.add_argument("--n", type=int, default=21)
    ap.add_argument("--T", type=float, default=300)
    ap.add_argument("--ps", type=float, default=10)
    ap.add_argument("--dt", type=float, default=0.5, help="fs")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/cluster")
    ap.add_argument("--start", help="file@index: start from this frame (no build, no relaxation)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    calc = get_teacher(args.teacher, threads=args.threads, device=args.device)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"hw{args.n}_T{args.T:.0f}_s{args.seed}"
    fn = out / f"{tag}_{args.teacher}.extxyz"
    fn.unlink(missing_ok=True)
    if args.start:
        f, k = args.start.rsplit("@", 1)
        a0 = read(f, int(k))
        atoms = Atoms(a0.get_chemical_symbols(), positions=a0.positions)
        atoms.info.update(charge=1, spin=1)
        atoms.calc = calc
        save(fn, label(atoms, atoms.get_potential_energy(), atoms.get_forces(), source=tag + "_start", T_target=0.0,
                       t_fs=0.0, teacher=args.teacher, charge=1, spin=1))
    else:
        atoms = build_cluster(args.n, rng)
        atoms.calc = calc
        BFGS(atoms, logfile=None).run(fmax=0.1, steps=150)
        save(fn, label(atoms, atoms.get_potential_energy(), atoms.get_forces(), source=tag + "_relaxed", T_target=0.0,
                       t_fs=0.0, teacher=args.teacher, charge=1, spin=1))
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.T, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)
    md = LangevinBAOAB(atoms, args.dt * units.fs, temperature_K=args.T, T_tau=100 * units.fs, rng=rng)
    n_steps = int(round(args.ps * 1000 / args.dt))
    t0 = time.time()
    for step in range(args.stride, n_steps + 1, args.stride):
        md.run(args.stride)
        save(fn, label(atoms, atoms.get_potential_energy(), atoms.get_forces(), source=tag, T_target=args.T,
                       T_kin=atoms.get_temperature(), t_fs=step * args.dt, teacher=args.teacher, charge=1, spin=1))
        if step % (args.stride * 50) == 0 or step == args.stride:
            print(f"{tag}: {step * args.dt / 1000:.2f} ps, T_kin {atoms.get_temperature():.0f} K, "
                  f"{(time.time() - t0) / step:.3f} s/step", flush=True)


if __name__ == "__main__":
    main()
