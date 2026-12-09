"""Time candidate MACE teachers on CPU for the two distillation systems (a-C, 216 atoms; H+(H2O)21, 64 atoms)."""
import sys, time, warnings
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk

warnings.filterwarnings("ignore")
torch.set_num_threads(16)
rng = np.random.default_rng(0)


def carbon(density=2.5):
    a = bulk("C", "diamond", a=3.567, cubic=True).repeat(3)  # 216 atoms
    a.set_cell(a.cell * (3.51 / density) ** (1 / 3), scale_atoms=True)
    a.rattle(0.25, seed=1)
    return a


def proton_cluster(n=21):
    pos, sym = [], []
    while len(pos) < n:
        o = rng.normal(size=3) * 3.0
        if all(np.linalg.norm(o - p) > 2.65 for p in pos[::3] if True) and np.linalg.norm(o) < 6:
            pos.append(o)
    O = np.array(pos)
    P, S = [], []
    for k, o in enumerate(O):
        v = rng.normal(size=(3, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        nh = 3 if k == 0 else 2
        P += [o] + [o + 0.98 * v[i] for i in range(nh)]
        S += ["O"] + ["H"] * nh
    at = Atoms(S, positions=P)
    at.info.update(charge=1, spin=1)
    return at


def time_calc(name, calc, atoms, n=3):
    atoms = atoms.copy(); atoms.calc = calc
    atoms.get_forces()
    t = time.perf_counter()
    for _ in range(n):
        atoms.rattle(0.01, seed=_); atoms.get_forces()
    dt = (time.perf_counter() - t) / n
    print(f"{name:34s} {len(atoms):4d} atoms  {1e3*dt:8.1f} ms/eval  E/atom={atoms.get_potential_energy()/len(atoms):9.3f} eV", flush=True)


which = sys.argv[1]
from mace.calculators import mace_mp, mace_omol, mace_polar
if which == "carbon":
    for m in ["medium-0b3", "medium-mpa-0", "medium-omat-0", "mace-matpes-r2scan-0"]:
        for dt in ["float32"]:
            time_calc(f"{m} {dt}", mace_mp(model=m, default_dtype=dt, device="cpu"), carbon())
    time_calc("mh-1 omat_pbe float32", mace_mp(model="mh-1", default_dtype="float32", device="cpu", head="omat_pbe"), carbon())
else:
    cl = proton_cluster()
    time_calc("omol-0 XL float32", mace_omol(default_dtype="float32", device="cpu"), cl)
    time_calc("omol-0 XL float64", mace_omol(default_dtype="float64", device="cpu"), cl)
    for m in ["polar-1-s", "polar-1-m"]:
        time_calc(f"{m} float32", mace_polar(model=m, default_dtype="float32", device="cpu"), cl)
    time_calc("mh-1 omol float32", mace_mp(model="mh-1", default_dtype="float32", device="cpu", head="omol"), cl)
