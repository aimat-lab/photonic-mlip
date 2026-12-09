"""Teacher MD for the argyrodite Li6PS5Cl (distillation data).

Starting cell: the cubic F-43m cell of scripts/argyrodite_check.py (Li24 P4 S20 Cl4, ordered Cl 4a / S2 4c, Li one of
each 48h doublet), scaled to --a (default: the MATPES-r2SCAN-0 lattice parameter, 9.871 A), optionally:
- --supercell 2 1 1 etc.;
- --strain s: isotropic strain (volume x (1+s)^3), for the equation of state around the equilibrium;
- --swap n: exchange n Cl(4a) <-> S2(4c) pairs (the anion site disorder of real argyrodites);
- --seed: which Li of each doublet is kept, and the velocities.
Langevin NVT (BAOAB, friction 0.01/fs) at --T for --ps; every --stride steps the configuration is written with the teacher's energy and
forces (already computed by the MD). Usage:
  python scripts/sample_argyrodite.py --teacher matpes-r2scan-0 --T 600 --ps 20 --threads 4 --seed 1 --out data/ref_argy
"""

import argparse
import pathlib
import sys
import time

import numpy as np
from ase import units
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from argyrodite_check import A_EXP, build  # noqa: E402

from photomlip.data import label, save  # noqa: E402
from photomlip.teachers import get_teacher  # noqa: E402

A_MATPES = 9.8714


def make_cell(a, supercell, strain, swap, seed):
    atoms = build(seed)
    atoms.set_cell(atoms.cell * (a / A_EXP), scale_atoms=True)
    atoms = atoms * tuple(supercell)
    rng = np.random.default_rng(seed)
    if swap:
        frac = atoms.get_scaled_positions() * np.array(supercell)
        Cl = [k for k in np.flatnonzero(atoms.numbers == 17)]
        S2 = [k for k in np.flatnonzero(atoms.numbers == 16)
              if np.allclose((frac[k] % 1.0 * 4) % 1.0, 0.0, atol=1e-3) and np.allclose(frac[k] % 0.5, 0.25, atol=1e-3)]
        for c, s in zip(rng.choice(Cl, swap, replace=False), rng.choice(S2, swap, replace=False)):
            atoms.numbers[c], atoms.numbers[s] = 16, 17
    if strain:
        atoms.set_cell(atoms.cell * (1 + strain), scale_atoms=True)
    return atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="matpes-r2scan-0")
    ap.add_argument("--a", type=float, default=A_MATPES)
    ap.add_argument("--supercell", type=int, nargs=3, default=[1, 1, 1])
    ap.add_argument("--strain", type=float, default=0.0)
    ap.add_argument("--swap", type=int, default=0)
    ap.add_argument("--T", type=float, default=600.0)
    ap.add_argument("--ps", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    atoms = make_cell(args.a, args.supercell, args.strain, args.swap, args.seed)
    n = len(atoms)
    tag = (f"argy_n{n}_T{args.T:.0f}_strain{args.strain:+.3f}_swap{args.swap}_s{args.seed}")
    fn = pathlib.Path(args.out) / f"{tag}_{args.teacher}.extxyz"
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.unlink(missing_ok=True)
    atoms.calc = get_teacher(args.teacher, threads=args.threads, device=args.device)
    rng = np.random.default_rng(args.seed)
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.T, rng=rng)
    Stationary(atoms)
    md = LangevinBAOAB(atoms, args.dt * units.fs, temperature_K=args.T, T_tau=100 * units.fs, rng=rng)
    steps = int(round(args.ps * 1000 / args.dt))
    t0 = time.time()
    for s in range(args.stride, steps + 1, args.stride):
        md.run(args.stride)
        save(fn, [label(atoms, atoms.get_potential_energy(), atoms.get_forces(), source=tag, T=args.T,
                        T_kin=atoms.get_temperature(), t_fs=s * args.dt, strain=args.strain, swap=args.swap,
                        teacher=args.teacher)])
        if s % (args.stride * 100) == 0:
            print(f"{tag}: {s * args.dt / 1000:.1f} ps, T {atoms.get_temperature():.0f} K, "
                  f"{(time.time() - t0) / s:.3f} s/step", flush=True)
    print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
