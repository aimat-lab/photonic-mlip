"""Training geometries for the biphenalenylidene -> dihydroperopyrene reaction: umbrella-window MD with the
MACE-OMOL-0 teacher (500 K, Langevin BAOAB, float32) along the two reaction coordinates,
- the central C=C torsion (dihedral a-c1-c2-b, E 180 -> Z 0 deg; a window every 15 deg, each started from the nearest
  point of the relaxed torsion scan of mace_paths.py), and
- the forming C-C distance of the ring closure Z -> cis (windows 2.9 ... 1.6 A in two chains: one pulled down from the
  last NEB image before the bond forms, one up from the first image after it; each window starts from the end of the
  previous one).
Harmonic bias 0.5 k (s - s0)^2 with k 3 eV/rad^2 and 10 eV/A^2 (about two thermal widths per window spacing at 500 K).
Each window: 0.3 ps equilibration, then 3 ps with a frame every 75 fs (40 frames), stored with the unbiased MACE energy
and forces (E_teacher, F_teacher) for the ab initio labels of dft_check.py. One file per window, skipped if it exists
(a job cut by the time limit resumes). --worker i/n: with n > 2, workers 0 and 1 run the two distance chains (four
windows each) and the others share the torsion windows. runs/.../DONE marks a complete set.
--tasks dscan, then --tasks gap: the bond-forming region of the cis path, which the two chains miss (the chain from Z
stays trans-like above 2.3 A, the one from cis cannot stretch the bond beyond 1.9 A at 10 eV/A^2): a relaxed scan of
the forming distance from the cis minimum outward (1.6 ... 3.0 A, MACE float64, labeled like mace_paths.py), then
windows at 1.95 ... 2.75 A started from it, with a stiffer bias (60 eV/A^2) and a frame every 150 fs (20 frames).
--model: MD with another MACE model (round 2: the fine-tuned teacher) instead of MACE-OMOL-0.
--student: MD with a 1/r student (photomlip.invr) on a backend instead (--backend, e.g. inject:noise:0 for the exact
digital student, inject:noise:0.01, qant; --proj backend puts P and P^T on it too), in the same windows, from the same
starts and with the same Langevin seeds; frames then carry E_student / F_student. The gap windows start from the
teacher's distance scan (--dscan-from).
Usage: python scripts/peropyrene/sample_windows.py --mace runs/perop_mace --out runs/perop_samp --device cuda --worker 0/6"""

import argparse
import hashlib
import pathlib
import time

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixInternals
from ase.io import read
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from mace_paths import START, Teacher, describe, label, relax, roles, write_atomic

TORSIONS = list(range(180, -1, -15))
DOWN, UP = (2.9, 2.7, 2.5, 2.3), (1.6, 1.75, 1.9, 2.1)
GAP = tuple(round(1.95 + 0.1 * i, 2) for i in range(9))


def dihedral(p, i, j, k, l):
    """Dihedral i-j-k-l in rad (ASE's sign convention, in (-pi, pi]) and its gradient (n, 3)."""
    F, G, H = p[i] - p[j], p[j] - p[k], p[l] - p[k]
    A, B = np.cross(F, G), np.cross(H, G)
    gn, a2, b2 = np.linalg.norm(G), A @ A, B @ B
    phi = np.arctan2(np.cross(B, A) @ G / gn, A @ B)
    g = np.zeros_like(p)
    g[i] = -gn / a2 * A
    g[l] = gn / b2 * B
    fg, hg = F @ G / (a2 * gn), H @ G / (b2 * gn)
    g[j] = gn / a2 * A + fg * A - hg * B
    g[k] = -gn / b2 * B - fg * A + hg * B
    return phi, g


def circmean(deg):
    z = np.exp(1j * np.radians(deg)).mean()
    return float(np.degrees(np.angle(z)) % 360)


def distance(p, i, j):
    d = p[i] - p[j]
    r = np.linalg.norm(d)
    g = np.zeros_like(p)
    g[i], g[j] = d / r, -d / r
    return r, g


class Biased(Calculator):
    """MACE plus a harmonic bias on one collective variable; keeps the unbiased energy and forces."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, base, cv, s0, k, periodic):
        super().__init__()
        self.base, self.cv, self.s0, self.k, self.periodic = base, cv, s0, k, periodic

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.e0 = float(self.base.get_potential_energy(atoms))
        self.f0 = self.base.get_forces(atoms).copy()
        self.s, g = self.cv(atoms.positions)
        d = self.s - self.s0
        if self.periodic:
            d = (d + np.pi) % (2 * np.pi) - np.pi
        self.results = dict(energy=self.e0 + 0.5 * self.k * d * d, forces=self.f0 - self.k * d * g)


class Student:
    """A 1/r student on a backend, in the role of the MD model (`.calc`, `.key`)."""

    def __init__(self, args, seed=0):
        from photomlip.engine import get_backend
        from photomlip.invr import InvRCalculator, InvREngine, InvRPotential

        model = InvRPotential.load(args.student)[0]
        self.calc = InvRCalculator(InvREngine(model, get_backend(args.backend, seed=seed), proj=args.proj))
        self.key, self.desc = "student", f"{args.student} on {args.backend} (proj {args.proj})"


def md_model(args, seed=0):
    if args.student:
        return Student(args, seed)
    T = Teacher(args.device, "float32", args.model)
    T.key, T.desc = "teacher", f"{pathlib.Path(args.model).parent.name if args.model else 'omol-0'} float32"
    return T


def window(T, start, cv, s0, k, periodic, name, r, args):
    a = start.copy()
    a.set_constraint()
    a.info = dict(charge=0, spin=1)  # drop the start structure's labels
    for key in ("F_teacher", "F_student", "momenta"):
        a.arrays.pop(key, None)
    calc = Biased(T.calc, cv, s0, k, periodic)
    a.calc = calc
    h = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([h, args.seed] if args.seed else h)  # seed 0: the streams of the teacher runs
    MaxwellBoltzmannDistribution(a, temperature_K=args.T, rng=rng)
    dyn = LangevinBAOAB(a, 0.5 * units.fs, temperature_K=args.T, T_tau=100 * units.fs, rng=rng)
    dyn.run(int(round(args.eq_ps * 2000)))
    frames, n = [], int(round(args.every_fs / 0.5))
    for i in range(int(round(args.prod_ps * 1000 / args.every_fs))):
        dyn.run(n)
        a.get_forces()
        b = a.copy()
        b.calc = None
        b.info.update({f"E_{T.key}": calc.e0, T.key: T.desc}, name=f"{name}_{i:03d}", charge=0, spin=1,
                      cv=float(np.degrees(calc.s) % 360 if periodic else calc.s),
                      cv_target=float(np.degrees(s0) if periodic else s0), k_bias=k, T=args.T, **describe(b, r))
        b.arrays[f"F_{T.key}"] = calc.f0
        frames.append(b)
    return frames


def dscan(mace, out, r, args):
    """Relaxed scan of the forming C-C distance from the cis minimum outward (the cis path read backwards)."""
    f = out / "dscan_cis.extxyz"
    if f.exists():
        return read(f, ":")
    T, t0 = Teacher(args.device, "float64", args.model), time.time()
    cur, frames = read(mace / "min_cis.extxyz"), []
    for d in np.round(np.arange(1.6, args.dscan_to + 0.001, 0.1), 2):
        cur.set_distance(r["f1"], r["f2"], d, fix=0.5)
        cur, conv, n = relax(cur, T, 0.03, 2000, constraint=FixInternals(bonds=[[float(d), [r["f1"], r["f2"]]]]))
        b = label(cur, T, r, f"dscan_{d:.2f}")
        b.info.update(dscan_target=float(d), converged=conv)
        frames.append(b)
        print(f"dscan {d:.2f}: E {b.info['E_teacher'] - frames[0].info['E_teacher']:.3f} eV rel. 1.6 A, torsion "
              f"{b.info['torsion']:.0f}, hcch {b.info['hcch']:.0f}, conv {conv} ({n}, {time.time() - t0:.0f} s)", flush=True)
    write_atomic(f, frames)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mace", default="runs/perop_mace", help="output of mace_paths.py (scan, NEB, minima)")
    ap.add_argument("--out", default="runs/perop_samp")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--worker", default="0/1")
    ap.add_argument("--T", type=float, default=500.0)
    ap.add_argument("--eq-ps", type=float, default=0.3)
    ap.add_argument("--prod-ps", type=float, default=3.0)
    ap.add_argument("--every-fs", type=float, default=75.0)
    ap.add_argument("--k-tors", type=float, default=3.0, help="eV/rad^2")
    ap.add_argument("--k-dist", type=float, default=10.0, help="eV/A^2")
    ap.add_argument("--tasks", default="main", choices=["main", "dscan", "gap"])
    ap.add_argument("--k-gap", type=float, default=60.0, help="eV/A^2")
    ap.add_argument("--gap-every-fs", type=float, default=150.0)
    ap.add_argument("--dscan-to", type=float, default=3.0, help="A, end of the relaxed distance scan")
    ap.add_argument("--model", help="MACE model file for the MD (default: the MACE-OMOL-0 foundation model)")
    ap.add_argument("--student", help="1/r student (photomlip.invr) for the MD instead of MACE")
    ap.add_argument("--backend", default="inject:noise:0", help="--student: compute backend (photomlip.engine)")
    ap.add_argument("--proj", choices=["host", "backend"], default="backend", help="--student: where P and P^T run")
    ap.add_argument("--seed", type=int, default=0,
                    help="Langevin seed offset; 0 (default) gives the same random streams per window as the teacher runs, "
                         "so a student run at seed 0 is a common-random-number comparison")
    ap.add_argument("--dscan-from", help="directory with dscan_cis.extxyz for the gap windows (default --out)")
    args = ap.parse_args()
    out, mace = pathlib.Path(args.out), pathlib.Path(args.mace)
    out.mkdir(parents=True, exist_ok=True)
    wi, wn = map(int, args.worker.split("/"))
    r = roles(read(START / "reactant_E.xyz"), read(START / "product_trans.xyz"))
    tors_cv = lambda p: dihedral(p, r["a"], r["c1"], r["c2"], r["b"])
    dist_cv = lambda p: distance(p, r["f1"], r["f2"])
    if args.tasks == "dscan":
        if args.student:
            raise SystemExit("the distance scan needs MACE; give the student runs --dscan-from")
        dscan(mace, out, r, args)
        return
    if args.tasks == "gap":
        ds, t0 = read(pathlib.Path(args.dscan_from or out) / "dscan_cis.extxyz", ":"), time.time()
        g_args = argparse.Namespace(**{**vars(args), "every_fs": args.gap_every_fs})
        T = None
        for d0 in GAP[wi::wn]:
            f = out / f"gap_{d0:.2f}.extxyz"
            if f.exists():
                continue
            T = T or md_model(args, seed=100 + wi)
            s = min(ds, key=lambda a: abs(a.info["dscan_target"] - d0))
            fr = window(T, s, dist_cv, d0, args.k_gap, False, f"gap{d0:.2f}", r, g_args)
            write_atomic(f, fr)
            cv = np.array([b.info["cv"] for b in fr])
            print(f"gap {d0:.2f}: {cv.min():.2f}-{cv.max():.2f} A, torsion "
                  f"{min(b.info['torsion'] for b in fr):.0f}-{max(b.info['torsion'] for b in fr):.0f}, hcch "
                  f"{circmean([b.info['hcch'] for b in fr]):.0f} ({time.time() - t0:.0f} s)", flush=True)
        return
    scan, neb = read(mace / "scan.extxyz", ":"), read(mace / "neb_cis.extxyz", ":")
    tors_starts = [read(mace / "min_E.extxyz")] + scan
    tasks = [("down", DOWN, [a for a in neb if a.info["d_form"] >= 2.8][-1]),
             ("up", UP, [a for a in neb if a.info["d_form"] <= 1.7][0])]
    tasks += [("tors", t, None) for t in TORSIONS]
    mine = tasks[wi::wn] if wn <= 2 else (tasks[wi:wi + 1] if wi < 2 else tasks[2 + wi - 2::wn - 2])
    T, t0 = None, time.time()
    for kind, targets, start in mine:
        if kind == "tors":
            f = out / f"tors_{targets:03d}.extxyz"
            if f.exists():
                continue
            T = T or md_model(args, seed=wi)
            s = min(tors_starts, key=lambda a: abs((a.info["torsion"] - targets + 180) % 360 - 180))
            fr = window(T, s, tors_cv, np.radians(targets), args.k_tors, True, f"tors{targets:03d}", r, args)
            write_atomic(f, fr)
            cv = np.array([b.info["cv"] for b in fr])
            print(f"torsion {targets:3d}: {cv.min():.0f}-{cv.max():.0f} deg, d_form "
                  f"{min(b.info['d_form'] for b in fr):.2f}-{max(b.info['d_form'] for b in fr):.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            continue
        cur = start
        for d0 in targets:
            f = out / f"dform_{d0:.2f}.extxyz"
            if f.exists():
                cur = read(f, index=-1)
                continue
            T = T or md_model(args, seed=wi)
            fr = window(T, cur, dist_cv, d0, args.k_dist, False, f"dform{d0:.2f}", r, args)
            write_atomic(f, fr)
            cur = fr[-1]
            cv = np.array([b.info["cv"] for b in fr])
            print(f"d_form {d0:.2f} ({kind}): {cv.min():.2f}-{cv.max():.2f} A, torsion "
                  f"{min(b.info['torsion'] for b in fr):.0f}-{max(b.info['torsion'] for b in fr):.0f}, hcch "
                  f"{circmean([b.info['hcch'] for b in fr]):.0f} ({time.time() - t0:.0f} s)", flush=True)
    names = [f"tors_{t:03d}.extxyz" for t in TORSIONS] + [f"dform_{d:.2f}.extxyz" for d in DOWN + UP]
    missing = [n for n in names if not (out / n).exists()]
    if not missing:
        (out / "DONE").touch()
    print(f"worker {wi}/{wn} done ({time.time() - t0:.0f} s); {len(missing)} windows missing overall", flush=True)


if __name__ == "__main__":
    main()
