"""Suitability check of the biphenalenylidene -> dihydroperopyrene reaction (C26H16, 42 atoms, 861 inverse distances)
as the ground-state test of the 1/r-descriptor students, with the MACE-OMOL-0 teacher (neutral singlet):
- minima: the E isomer (start geometry, planar and unoptimized, so perturbed out of plane first; it relaxes to a
  planar quinoidal minimum), the twisted E conformer Etw (free relaxation from the lowest scan point at >= 100 deg; stage
  etw, optional), the Z isomer (from the torsion scan) and the trans and cis dihydro products (the start product is trans; cis inverts the second sp3
  carbon through the plane of its carbon neighbors);
- a relaxed scan of the central C=C torsion from E (180 deg) to Z (0 deg), with triplet single points;
- climbing-image NEBs from the Z isomer to both products;
- Langevin MD at 500 K from each minimum (frames every 50 fs; md_Etw only with the Etw minimum).
Atom roles come from the start files (same atom order): the central bond is the C-C bond that splits the reactant in
two halves, the forming bond is the one bond of the product that the reactant lacks. Output (--out): extxyz files with
E_teacher and F_teacher (singlet) and E_triplet, plus summary.json; dft_check.py recomputes them with omega-B97M-V.
Every stage loads its output if it exists and computes it otherwise (only if listed in --stages), so a run cut by the
time limit resumes, and the NEBs and MD runs can go to separate processes once the minima exist; the torsion scan is
written after every point, the NEBs stop at --neb-minutes and record whether they converged. summary.json is rebuilt
from the files present.
Usage: python scripts/peropyrene/mace_paths.py --out runs/perop_mace [--device cuda] [--stages min,scan,z] [--quick]
       python scripts/peropyrene/mace_paths.py --out runs/perop_mace --summary"""

import argparse
import json
import os
import pathlib
import time

import networkx as nx
import numpy as np
from ase import units
from ase.build import minimize_rotation_and_translation
from ase.constraints import FixInternals
from ase.io import read, write
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.mep import NEB
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.optimize import BFGS, FIRE

from photomlip.teachers import get_teacher

START = pathlib.Path(__file__).resolve().parents[2] / "data" / "peropyrene" / "start"
STAGES = ("min", "scan", "z", "neb_trans", "neb_cis", "md_E", "md_Z", "md_trans", "md_cis", "etw", "md_Etw")
DESC = ("torsion", "d_form", "hcch", "d_central", "planarity")


def bond_graph(a, mult=1.1):
    nl = NeighborList(natural_cutoffs(a, mult=mult), self_interaction=False, bothways=False)
    nl.update(a)
    return nx.Graph([(i, int(j)) for i in range(len(a)) for j in nl.get_neighbors(i)[0]])


def roles(R, P):
    gR, gP = bond_graph(R), bond_graph(P)
    formed = [e for e in gP.edges if not gR.has_edge(*e)]
    assert len(formed) == 1, formed
    central = []
    for i, j in gR.edges:
        if R[i].symbol == R[j].symbol == "C":
            g = gR.copy()
            g.remove_edge(i, j)
            if nx.number_connected_components(g) == 2:
                central.append((i, j))
    assert len(central) == 1, central
    c1, c2 = central[0]
    g = gR.copy()
    g.remove_edge(c1, c2)
    side2 = sorted(nx.node_connected_component(g, c2))
    f1, f2 = formed[0]
    if f1 in side2:
        f1, f2 = f2, f1
    a, b = nx.shortest_path(gR, c1, f1)[1], nx.shortest_path(gR, c2, f2)[1]
    hf1 = [k for k in gP[f1] if P[k].symbol == "H"]
    hf2 = [k for k in gP[f2] if P[k].symbol == "H"]
    return dict(c1=c1, c2=c2, f1=f1, f2=f2, a=a, b=b, hf1=hf1[0], hf2=hf2[0], side2=side2,
                bonds=sorted(map(sorted, gR.edges)))


class Teacher:
    """MACE-OMOL-0 for the neutral molecule; singlet by default, triplet on request (the calculator caches by
    positions only, so it is reset around every spin change). model: a MACE model file (e.g. the fine-tuned teacher)
    instead of the foundation model."""

    def __init__(self, device, dtype, model=None):
        if model:
            from mace.calculators import MACECalculator

            self.calc = MACECalculator(model_paths=model, device=device, default_dtype=dtype)
        else:
            self.calc = get_teacher("omol-0", dtype=dtype, device=device, threads=8)

    def attach(self, a, spin=1):
        a.info.update(charge=0, spin=spin)
        a.calc = self.calc
        return a

    def triplet(self, a):
        b = a.copy()
        b.info.update(charge=0, spin=3)
        self.calc.reset()
        b.calc = self.calc
        e = b.get_potential_energy()
        self.calc.reset()
        return float(e)


def describe(a, r):
    """Torsion of the central bond, forming distance, H-C...C-H dihedral and nonplanarity of the carbon frame."""
    C = a.positions[[k for k in range(len(a)) if a[k].symbol == "C"]]
    sv = np.linalg.svd(C - C.mean(0), compute_uv=False)
    return dict(torsion=float(a.get_dihedral(r["a"], r["c1"], r["c2"], r["b"])),
                d_form=float(a.get_distance(r["f1"], r["f2"])),
                hcch=float(a.get_dihedral(r["hf1"], r["f1"], r["f2"], r["hf2"])),
                d_central=float(a.get_distance(r["c1"], r["c2"])), planarity=float(sv[2]))


def label(a, T, r, name):
    """Copy with E_teacher, F_teacher (singlet), E_triplet and the geometry descriptors in info."""
    T.calc.reset()
    T.attach(a)
    e, f = float(a.get_potential_energy()), a.get_forces().copy()
    b = a.copy()
    b.calc = None
    b.info.update(name=name, E_teacher=e, E_triplet=T.triplet(a), teacher="omol-0", charge=0, spin=1, **describe(a, r))
    b.arrays["F_teacher"] = f
    return b


def relax(a, T, fmax, steps, constraint=None):
    a = T.attach(a.copy())
    a.set_constraint(constraint)
    opt = BFGS(a, logfile=None, maxstep=0.1)
    conv = opt.run(fmax=fmax, steps=steps)
    a.set_constraint()
    return a, bool(conv), opt.nsteps


def invert_center(P, k, hk, g):
    """Mirror atom k and its H through the plane of k's carbon neighbors: inverts that sp3 center (trans -> cis)."""
    Q = P.copy()
    nb = [m for m in g[k] if m != hk]
    X = Q.positions[nb]
    c = X.mean(0)
    n = np.linalg.svd(X - c)[2][-1]
    for m in (k, hk):
        Q.positions[m] -= 2 * ((Q.positions[m] - c) @ n) * n
    return Q


def run_until(opt, fmax, steps, deadline):
    conv = False
    for conv in opt.irun(fmax=fmax, steps=steps):
        if time.time() > deadline:
            break
    return bool(conv)


def neb_path(A, B, T, n_img, fmax, steps, minutes):
    """Climbing-image NEB (IDPP start, FIRE); stops after `minutes` (40 % of them for the plain-NEB stage)."""
    B = B.copy()
    minimize_rotation_and_translation(A, B)
    images = [T.attach(A.copy())] + [T.attach(A.copy()) for _ in range(n_img)] + [T.attach(B.copy())]
    neb = NEB(images, k=0.1, climb=False, allow_shared_calculator=True)
    neb.interpolate(method="idpp")
    t0 = time.time()
    run_until(FIRE(neb, logfile=None), 0.15, steps, t0 + 0.4 * 60 * minutes)
    neb.climb = True
    opt = FIRE(neb, logfile=None)
    conv = run_until(opt, fmax, steps, t0 + 60 * minutes)
    return images, conv, opt.nsteps


def md(a, T, temp, ps, every_fs, seed):
    a = T.attach(a.copy())
    MaxwellBoltzmannDistribution(a, temperature_K=temp, rng=np.random.default_rng(seed))
    dyn = LangevinBAOAB(a, 0.5 * units.fs, temperature_K=temp, T_tau=100 * units.fs, rng=np.random.default_rng(seed + 1))
    frames, n_every = [], int(round(every_fs / 0.5))
    for _ in range(int(round(ps * 1000 / every_fs))):
        dyn.run(n_every)
        frames.append(a.copy())
    return frames


def write_atomic(path, frames):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp, frames, format="extxyz")
    os.replace(tmp, path)


def summarize(out, r):
    """summary.json from the output files present."""
    rd = lambda f: read(out / f, ":") if (out / f).exists() else None
    s = dict(roles={k: v for k, v in r.items() if k != "bonds"}, minima={})
    for name in ("E", "Etw", "Z", "trans", "cis"):
        b = rd(f"min_{name}.extxyz")
        if b:
            b = b[0]
            s["minima"][name] = dict(E=b.info["E_teacher"], E_triplet=b.info["E_triplet"],
                                     converged=b.info.get("converged"), steps=b.info.get("steps"),
                                     **{k: b.info[k] for k in DESC})
    scan, E0 = rd("scan.extxyz"), s["minima"].get("E", {}).get("E")
    if scan and E0 is not None:
        s["E_start_torsion_offset"] = abs(abs(s["minima"]["E"]["torsion"]) - 180.0)
        s["scan"] = [dict(target=a.info["scan_target"], dE=a.info["E_teacher"] - E0, dE_triplet=a.info["E_triplet"] - E0,
                          d_form=a.info["d_form"], torsion=a.info["torsion"], converged=a.info["converged"]) for a in scan]
    for name in ("trans", "cis"):
        lab = rd(f"neb_{name}.extxyz")
        if lab:
            e = np.array([b.info["E_teacher"] for b in lab])
            k = int(np.argmax(e))
            s[f"neb_{name}"] = dict(converged=lab[0].info["neb_converged"], steps=lab[0].info["neb_steps"],
                                    minutes=lab[0].info["neb_minutes"], barrier_from_Z=float(e[k] - e[0]),
                                    reaction_energy=float(e[-1] - e[0]), ts_image=k,
                                    ts={d: lab[k].info[d] for d in DESC}, E=e.tolist(),
                                    E_triplet=[b.info["E_triplet"] for b in lab])
    for name in ("E", "Etw", "Z", "trans", "cis"):
        lab = rd(f"md_{name}.extxyz")
        if lab:
            d = np.array([b.info["d_form"] for b in lab])
            tor = np.array([b.info["torsion"] for b in lab])
            s.setdefault("md", {})[name] = dict(frames=len(lab), d_form_range=[float(d.min()), float(d.max())],
                                                torsion_range=[float(tor.min()), float(tor.max())])
    tmp = out / "summary.json.tmp"
    tmp.write_text(json.dumps(s, indent=1, default=lambda o: o.item()))  # numpy scalars from extxyz info
    os.replace(tmp, out / "summary.json")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64", help="teacher precision for the optimizations and NEBs")
    ap.add_argument("--fmax", type=float, default=0.01, help="eV/A, minima")
    ap.add_argument("--neb-fmax", type=float, default=0.03)
    ap.add_argument("--neb-minutes", type=float, default=40.0, help="wall-clock limit per NEB")
    ap.add_argument("--images", type=int, default=11)
    ap.add_argument("--scan-step", type=float, default=10.0)
    ap.add_argument("--md-ps", type=float, default=2.0)
    ap.add_argument("--md-T", type=float, default=500.0)
    ap.add_argument("--stages", default=",".join(STAGES),
                    help="stages to compute when their output is missing (existing outputs are always loaded)")
    ap.add_argument("--summary", action="store_true", help="only rebuild summary.json from the outputs present")
    ap.add_argument("--quick", action="store_true", help="few steps of everything (smoke test)")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = set(args.stages.split(","))
    assert stages <= set(STAGES), stages - set(STAGES)
    steps, nsteps, scan_step, md_ps = (2000, 1500, args.scan_step, args.md_ps)
    if args.quick:
        steps, nsteps, scan_step, md_ps = 5, 3, 90.0, 0.05
    R0, P0 = read(START / "reactant_E.xyz"), read(START / "product_trans.xyz")
    r = roles(R0, P0)
    print("roles:", {k: v for k, v in r.items() if k not in ("side2", "bonds")}, flush=True)
    if args.summary:
        summarize(out, r)
        return
    t0, cache = time.time(), {}

    def teacher(dtype=args.dtype):
        if dtype not in cache:
            cache[dtype] = Teacher(args.device, dtype)
        return cache[dtype]

    def need(stage, what):
        if stage not in stages:
            raise SystemExit(f"{what} is missing in {out} and stage {stage} is not in --stages")

    def minimum(name, stage, start):
        f = out / f"min_{name}.extxyz"
        if f.exists():
            return read(f)
        need(stage, f.name)
        T = teacher()
        a, conv, n = relax(start(), T, args.fmax, steps)
        b = label(a, T, r, name)
        b.info.update(converged=conv, steps=n)
        write_atomic(f, b)
        print(f"{name}: E {b.info['E_teacher']:.4f} eV, T-S {b.info['E_triplet'] - b.info['E_teacher']:.3f} eV, "
              f"{describe(a, r)}, conv {conv} in {n} ({time.time() - t0:.0f} s)", flush=True)
        return b

    def start_E():
        R = R0.copy()
        R.positions += np.random.default_rng(0).normal(0.0, 0.03, R.positions.shape)  # break the exact planarity
        return R

    E_min = minimum("E", "min", start_E)
    P_trans = minimum("trans", "min", lambda: P0)
    P_cis = minimum("cis", "min", lambda: invert_center(P0, r["f2"], r["hf2"], bond_graph(P0)))

    # relaxed scan of the central torsion, E (180) -> Z (0); the second half (side2) is rotated rigidly first
    f = out / "scan.extxyz"
    scan = read(f, ":") if f.exists() else []
    done = {round(a.info["scan_target"], 3) for a in scan}
    todo = [tau for tau in np.arange(180.0 - scan_step, -1e-6, -scan_step) if round(float(tau), 3) not in done]
    if todo:
        need("scan", "the torsion scan")
        T = teacher()
        mask = np.zeros(len(R0), bool)
        mask[r["side2"]] = True
        cur = (scan[-1] if scan else E_min).copy()
        for tau in todo:
            cur.set_dihedral(r["a"], r["c1"], r["c2"], r["b"], tau, mask=mask)
            fix = FixInternals(dihedrals_deg=[[tau, [r["a"], r["c1"], r["c2"], r["b"]]]])
            cur, conv, n = relax(cur, T, 0.03, steps, constraint=fix)
            b = label(cur, T, r, f"scan_{tau:05.1f}")
            b.info.update(scan_target=float(tau), converged=conv)
            scan.append(b)
            write_atomic(f, scan)
            print(f"scan {tau:5.1f}: E {b.info['E_teacher'] - E_min.info['E_teacher']:.3f} eV rel. E, triplet "
                  f"{b.info['E_triplet'] - E_min.info['E_teacher']:.3f}, d_form {b.info['d_form']:.2f}, conv {conv} "
                  f"({n}, {time.time() - t0:.0f} s)", flush=True)

    # Z isomer: free relaxation from the scan point nearest 30 deg
    zs = min(scan, key=lambda a: abs(a.info["scan_target"] - 30.0))
    Z_min = minimum("Z", "z", lambda: zs)
    if Z_min.info["d_form"] < 1.8:
        print("the Z start closed the ring during relaxation: no separate Z minimum at this level", flush=True)
    Etw_min = None
    if (out / "min_Etw.extxyz").exists() or "etw" in stages:
        es = min((a for a in scan if a.info["scan_target"] >= 100.0), key=lambda a: a.info["E_teacher"])
        Etw_min = minimum("Etw", "etw", lambda: es)

    for prod, name in ((P_trans, "trans"), (P_cis, "cis")):
        f = out / f"neb_{name}.extxyz"
        if f.exists() or f"neb_{name}" not in stages:
            continue
        T, t1 = teacher(), time.time()
        images, conv, n = neb_path(Z_min, prod, T, args.images, args.neb_fmax, nsteps, args.neb_minutes)
        lab = [label(im, T, r, f"neb_{name}_{k:02d}") for k, im in enumerate(images)]
        for b in lab:
            b.info.update(neb_converged=conv, neb_steps=n, neb_minutes=(time.time() - t1) / 60)
        write_atomic(f, lab)
        e = np.array([b.info["E_teacher"] for b in lab])
        k = int(np.argmax(e))
        print(f"NEB Z -> {name}: barrier {e[k] - e[0]:.3f} eV (image {k}), reaction {e[-1] - e[0]:.3f} eV, conv {conv} "
              f"in {n} ({time.time() - t1:.0f} s)", flush=True)

    # thermal frames for the force check (float32 teacher is enough for MD, labels in --dtype)
    for k, (name, a) in enumerate((("E", E_min), ("Z", Z_min), ("trans", P_trans), ("cis", P_cis), ("Etw", Etw_min))):
        f = out / f"md_{name}.extxyz"
        if a is None or f.exists() or f"md_{name}" not in stages:
            continue
        t1 = time.time()
        fr = md(a, teacher("float32"), args.md_T, md_ps, 50.0, seed=100 + k)
        lab = [label(x, teacher(), r, f"md{args.md_T:.0f}_{name}_{i:03d}") for i, x in enumerate(fr)]
        write_atomic(f, lab)
        d = np.array([b.info["d_form"] for b in lab])
        tor = np.array([b.info["torsion"] for b in lab])
        print(f"MD {name}: {len(lab)} frames, d_form {d.min():.2f}-{d.max():.2f}, torsion {tor.min():.0f}-{tor.max():.0f} "
              f"({time.time() - t1:.0f} s)", flush=True)
    summarize(out, r)
    print(f"done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
