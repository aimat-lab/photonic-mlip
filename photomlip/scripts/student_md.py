"""On-policy sampling: run MD with a student under the target protocols and write (unlabelled) frames, which
scripts/label.py then labels with the teacher. This covers configurations the student visits but the teacher MD did
not (DAgger-style distillation). --force-noise adds Gaussian noise of that size relative to the rms force, to mimic
the analog hardware and sample the configurations a noisy NPU student would visit.
A run whose integration diverges stops there and leaves a <name>.blowup file with the time.
--start begins from a random frame of the given file(s) (e.g. equilibrated teacher MD, or quenched a-C) and runs at
--T for --ps; without it, carbon runs a melt-quench from a random cell, the cluster starts from a fresh build and the
argyrodite from the ideal cell of scripts/sample_argyrodite.py (with --strain and --swap).
Usage: python scripts/student_md.py --model runs/carbon/model.pt --system carbon --density 2.5 --natoms 216 --out ...
"""

import argparse
import glob
import pathlib
import sys

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator
from ase.io import read
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sample_carbon import random_cell  # noqa: E402
from sample_cluster import build_cluster  # noqa: E402

from photomlip.calculator import StudentCalculator  # noqa: E402
from photomlip.data import save  # noqa: E402


class NoisyForces(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, calc, rel, rng):
        super().__init__()
        self.calc, self.rel, self.rng = calc, rel, rng

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        super().calculate(atoms, properties, system_changes)
        F = self.calc.get_forces(atoms)
        noise = self.rel * np.sqrt(np.mean(F**2)) * self.rng.standard_normal(F.shape)
        self.results = {"energy": self.calc.get_potential_energy(atoms), "forces": F + noise}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", choices=["carbon", "cluster", "argyrodite"], required=True)
    ap.add_argument("--density", type=float, default=2.5)
    ap.add_argument("--natoms", type=int, default=216)
    ap.add_argument("--T", type=float, default=300)
    ap.add_argument("--ps", type=float, default=5)
    ap.add_argument("--strain", type=float, default=0.0, help="argyrodite: isotropic strain of the start cell")
    ap.add_argument("--swap", type=int, default=0, help="argyrodite without --start: Cl/S2 site swaps")
    ap.add_argument("--force-noise", type=float, default=0.0)
    ap.add_argument("--start", nargs="+", help="files or globs; begin from a random frame of them")
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    calc = StudentCalculator(args.model)
    if args.force_noise > 0:
        calc = NoisyForces(calc, args.force_noise, rng)
    if args.start:
        files = sorted(f for pat in args.start for f in glob.glob(pat))
        f = files[rng.integers(len(files))]
        frames = read(f, ":")
        atoms = frames[rng.integers(len(frames))]
        src = atoms.info.get("source", pathlib.Path(f).stem)
        atoms.info, atoms.calc = {}, None
        dt = 0.5 if args.system == "cluster" else 1.0
        stages = [(args.T, args.T, args.ps)]
        if args.strain:  # rescale a periodic start frame (equation-of-state coverage)
            atoms.set_cell(atoms.cell * (1 + args.strain), scale_atoms=True)
            src += f"_strain{args.strain:+.3f}"
        tag = f"student_from_{src}_T{args.T:.0f}_noise{args.force_noise}_s{args.seed}"
    elif args.system == "carbon":
        atoms, dt = random_cell(args.natoms, args.density, rng), 1.0
        stages = [(6000, 6000, 1.0), (5000, 5000, 1.0), (5000, 300, 0.6 * args.ps), (300, 300, 0.4 * args.ps)]
        tag = f"student_meltquench_rho{args.density:.2f}_n{args.natoms}_noise{args.force_noise}_s{args.seed}"
    elif args.system == "argyrodite":
        from sample_argyrodite import A_MATPES, make_cell

        atoms, dt = make_cell(A_MATPES, (1, 1, 1), args.strain, args.swap, args.seed), 1.0
        stages = [(args.T, args.T, args.ps)]
        tag = (f"student_argy_n{len(atoms)}_T{args.T:.0f}_strain{args.strain:+.3f}_swap{args.swap}"
               f"_noise{args.force_noise}_s{args.seed}")
    else:
        atoms, dt = build_cluster(21, rng), 0.5
        stages = [(args.T, args.T, args.ps)]
        tag = f"student_hw21_T{args.T:.0f}_noise{args.force_noise}_s{args.seed}"
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=stages[0][0], rng=rng)
    if not atoms.pbc.any():
        Stationary(atoms)
        ZeroRotation(atoms)
    md = LangevinBAOAB(atoms, dt * units.fs, temperature_K=stages[0][0], T_tau=100 * units.fs, rng=rng)
    fn = pathlib.Path(args.out) / f"{tag}.extxyz"
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.unlink(missing_ok=True)
    blowup = fn.with_suffix(".blowup")
    blowup.unlink(missing_ok=True)
    T_max, t = max(max(T0, T1) for T0, T1, _ in stages), 0.0
    for T0, T1, ps in stages:
        n = int(round(ps * 1000 / dt))
        for s in range(0, n, args.stride):
            md.set_temperature(temperature_K=T0 + (T1 - T0) * s / n)
            md.run(args.stride)
            t += args.stride * dt / 1000
            T_kin = atoms.get_temperature()
            if not np.isfinite(atoms.positions).all() or not T_kin < max(3 * T_max, 5000):
                # the integration diverged (e.g. a collision into a too steep wall): stop here, keep the frames before;
                # continuing with non-finite positions only burns hours in the neighbor list
                blowup.write_text(f"{t:.3f} ps T_kin {T_kin:.3g} K\n")
                print(f"blow-up at {t:.3f} ps (T_kin {T_kin:.3g} K); stopped", flush=True)
                print("wrote", fn)
                return
            a = atoms.copy()
            a.calc = None
            a.info.update(source=tag, T_target=T0 + (T1 - T0) * s / n, T_kin=atoms.get_temperature(),
                          t_fs=round(t * 1000, 3))
            if args.system == "cluster":
                a.info.update(charge=1, spin=1)
            save(fn, [a])
    print("wrote", fn)


if __name__ == "__main__":
    main()
