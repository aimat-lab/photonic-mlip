"""Teacher check for the argyrodite Li6PS5Cl: build the cubic cell (F-43m), relax it with the teacher(s) and compare
the lattice parameter with experiment, then short NVT MD of a 2x2x2 supercell at a few temperatures: stability
(PS4 units intact, no contacts) and the Li mean-squared displacement / diffusion coefficient.

Structure: F-43m, a = 9.8495 A; P 4b (1/2, 1/2, 1/2); S1 16e (x, x, x) x = 0.6204; S2 4c (1/4, 1/4, 1/4);
Cl 4a (0, 0, 0); Li 48h (x, x, z) x = 0.1989, z = 0.0025 at about half occupancy: the 48h sites come in pairs 1.42 A
apart (the Li doublets), one of each pair is kept -> Li24 P4 S20 Cl4 (Rietveld table in Nanomaterials 15, 512 (2025),
doi:10.3390/nano15070512; ordered Cl/S2 model; real argyrodites show some Cl/S2 site disorder).
Usage: python scripts/argyrodite_check.py --teachers matpes-r2scan-0 mpa-0 --md-teacher matpes-r2scan-0 \
           --T 600 900 --ps 5 --device cuda --out runs/argyrodite_check
"""

import argparse
import json
import pathlib
import time

import numpy as np
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import write
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from ase.spacegroup import crystal

from photomlip.teachers import get_teacher

A_EXP = 9.8495


def build(seed=0):
    atoms = crystal(["Li", "P", "S", "S", "Cl"],
                    basis=[(0.1989, 0.1989, 0.0025), (0.5, 0.5, 0.5), (0.6204, 0.6204, 0.6204), (0.25, 0.25, 0.25),
                           (0.0, 0.0, 0.0)],
                    spacegroup=216, cellpar=[A_EXP] * 3 + [90] * 3)
    Li = np.flatnonzero(atoms.numbers == 3)
    i, j, d = neighbor_list("ijd", atoms, 1.6)
    rng = np.random.default_rng(seed)
    drop = set()
    for a, b in zip(i, j):
        if a < b and atoms.numbers[a] == 3 and atoms.numbers[b] == 3 and a not in drop and b not in drop:
            drop.add(int(rng.choice([a, b])))
    keep = [k for k in range(len(atoms)) if k not in drop]
    atoms = atoms[keep]
    assert len(Li) == 48 and (atoms.numbers == 3).sum() == 24, ((atoms.numbers == 3).sum(), len(Li))
    return atoms


def min_dist(atoms):
    i, j, d = neighbor_list("ijd", atoms, 4.0)
    out = {}
    sym = np.array(atoms.get_chemical_symbols())
    for a, b, x in zip(sym[i], sym[j], d):
        key = "-".join(sorted((a, b)))
        out[key] = min(out.get(key, 9.0), float(x))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", default=["matpes-r2scan-0"])
    ap.add_argument("--md-teacher", default="matpes-r2scan-0")
    ap.add_argument("--T", type=float, nargs="+", default=[600.0, 900.0])
    ap.add_argument("--ps", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    atoms0 = build()
    print("built", atoms0.get_chemical_formula(), len(atoms0), "atoms; shortest distances:", min_dist(atoms0), flush=True)
    write(out / "Li6PS5Cl_built.extxyz", atoms0)
    relaxed = {}
    for t in args.teachers:
        a = atoms0.copy()
        a.calc = get_teacher(t, dtype="float64", device=args.device)
        t0 = time.time()
        opt = FIRE(FrechetCellFilter(a), logfile=None)
        opt.run(fmax=0.01, steps=500)
        lat = float(np.cbrt(a.get_volume()))
        res[t] = dict(a_relaxed=lat, a_exp=A_EXP, rel_err=(lat - A_EXP) / A_EXP, steps=opt.get_number_of_steps(),
                      E_per_atom=a.get_potential_energy() / len(a), min_dist=min_dist(a), seconds=time.time() - t0)
        print(t, json.dumps(res[t]), flush=True)
        write(out / f"Li6PS5Cl_relaxed_{t}.extxyz", a)
        relaxed[t] = a
    calc = get_teacher(args.md_teacher, dtype="float32", device=args.device)
    base = relaxed.get(args.md_teacher, atoms0).copy() * (2, 2, 2)
    for T in args.T:
        a = base.copy()
        a.calc = calc
        rng = np.random.default_rng(int(T))
        MaxwellBoltzmannDistribution(a, temperature_K=T, rng=rng)
        Stationary(a)
        md = LangevinBAOAB(a, args.dt * units.fs, temperature_K=T, T_tau=100 * units.fs, rng=rng)
        Li = np.flatnonzero(a.numbers == 3)
        P = np.flatnonzero(a.numbers == 15)
        x0 = a.positions.copy()
        n = int(args.ps * 1000 / args.dt)
        stride = 50
        msd, tt, ps_min, dmin = [], [], [], []
        t0 = time.time()
        fn = out / f"md_{args.md_teacher}_T{T:.0f}.extxyz"
        fn.unlink(missing_ok=True)
        for s in range(0, n, stride):
            md.run(stride)
            d = a.positions - x0
            msd.append(float(np.mean(np.sum(d[Li] ** 2, axis=1))))
            tt.append((s + stride) * args.dt / 1000)
            i, j, dd = neighbor_list("ijd", a, 3.0)
            ps = dd[np.isin(i, P) & (a.numbers[j] == 16)]
            ps_min.append(int(np.sum(ps < 2.4)))  # S within 2.4 A of P: 4 per intact PS4
            dmin.append(float(dd.min()))
            b = a.copy()
            b.calc = None
            b.info.update(T_kin=a.get_temperature(), t_ps=tt[-1])
            write(fn, b, append=True)
        tt, msd = np.array(tt), np.array(msd)
        half = tt > tt[-1] / 2
        D = float(np.polyfit(tt[half], msd[half], 1)[0] / 6) * 1e-4  # A^2/ps -> cm^2/s
        res[f"md_T{T:.0f}"] = dict(teacher=args.md_teacher, atoms=len(a), ps=float(tt[-1]),
                                   s_per_step=(time.time() - t0) / n, T_mean=float(a.get_temperature()),
                                   msd_Li_final_A2=float(msd[-1]), D_Li_cm2_s=D,
                                   PS_bonds_min=min(ps_min), PS_bonds_expected=4 * len(P), d_min=min(dmin))
        print(f"MD {T:.0f} K", json.dumps(res[f"md_T{T:.0f}"]), flush=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
