"""omega-B97M-V/def2-TZVPD single points (the OMol25 reference level of the MACE-OMOL-0 teacher) with GPU4PySCF, on
frames of extxyz files (neutral, as written by mace_paths.py):
- closed-shell RKS;
- broken-symmetry UKS singlet (Ms = 0), started from the RKS HOMO/LUMO mixed by 45 deg and from the triplet's two open
  shells (one per spin); the lower converged one is kept, with its <S^2>;
- UKS triplet.
With --grad, the forces of the lowest singlet (RKS unless the broken-symmetry state is lower by > 0.1 meV). Density
fitting (def2-universal-jkfit) throughout. One JSON line per frame (appended, so partial runs keep their results),
including the frame's teacher values from the extxyz. Frames whose key is already in --out or a --skip file are left
out before the --part split, so a rerun after the time limit only does the rest. With --claims, processes of any
number of jobs share the frames through claim files instead (each takes the next unclaimed frame), and --wait-for keeps
them rescanning the frame files until the sampler has finished. --labels: training labels (lowest singlet with forces
from RKS and the broken-symmetry state of the HOMO/LUMO guess, which was always the lower one in the check; ~45 s);
each line also carries the geometry (numbers, positions).
Usage: python scripts/peropyrene/dft_check.py --frames f.extxyz@::4 [g.extxyz] --out dft.jsonl [--grad] [--part 0/4]
       [--skip part*.jsonl]
       python scripts/peropyrene/dft_check.py --labels --grad --frames 'runs/perop_samp/*.extxyz' --out lab_0.jsonl \\
       --skip lab_*.jsonl --claims runs/perop_lab/claims --wait-for runs/perop_samp/DONE"""

import argparse
import glob
import hashlib
import json
import os
import pathlib
import time

import cupy as cp
import numpy as np
from ase.io import read
from gpu4pyscf import dft
from pyscf import gto

HARTREE, BOHR = 27.211386245988, 0.529177210903


def mol_of(atoms, basis, spin):
    return gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions.tolist())), basis=basis, spin=spin,
                 charge=0, unit="Angstrom", verbose=0, max_memory=64000)


def run(mf, xc, dm0=None):
    mf.xc, mf.conv_tol, mf.max_cycle = xc, 1e-9, 150
    mf.grids.level = 3
    mf = mf.density_fit()
    t = time.time()
    e = mf.kernel(dm0)
    return mf, float(e), time.time() - t


def np_(x):
    return cp.asnumpy(x) if isinstance(x, cp.ndarray) else np.asarray(x)


def s2(mf, mol):
    (ca, cb), (oa, ob) = map(np_, mf.mo_coeff), map(np_, mf.mo_occ)
    ca, cb = ca[:, oa > 0], cb[:, ob > 0]
    sz = (ca.shape[1] - cb.shape[1]) / 2
    ov = ca.T @ mol.intor("int1e_ovlp") @ cb
    return float(sz * (sz + 1) + cb.shape[1] - (ov ** 2).sum())


def dm_of(ca, cb):
    return np.stack([ca @ ca.T, cb @ cb.T])


def frames_of(specs):
    """(key, atoms) of every frame; a spec is path[@slice], the path may be a glob (expanded at every call)."""
    out = []
    for s in specs:
        pat, _, sl = s.partition("@")
        paths = sorted(glob.glob(pat))
        if not paths:
            print(f"{pat} not found, skipped", flush=True)
        for path in paths:
            for k, a in enumerate(read(path, index=sl or ":")):
                out.append((f"{path}@{sl}#{k}", a))
    return out


def label(key, atoms, args):
    rec = dict(key=key, name=atoms.info.get("name"), xc=args.xc, basis=args.basis,
               E_teacher=atoms.info.get("E_teacher"), E_triplet_teacher=atoms.info.get("E_triplet"),
               numbers=atoms.numbers.tolist(), positions=atoms.positions.tolist())
    mol0 = mol_of(atoms, args.basis, 0)
    rec["nao"] = int(mol0.nao)
    rks, e, t = run(dft.RKS(mol0), args.xc)
    rec.update(E_rks=e * HARTREE, conv_rks=bool(rks.converged), t_rks=t)
    best, best_e, best_kind = rks, e, "rks"
    if not args.no_bs:
        nocc = mol0.nelectron // 2
        C = np_(rks.mo_coeff)
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        ha, la = c * C[:, nocc - 1] + s * C[:, nocc], c * C[:, nocc - 1] - s * C[:, nocc]
        guesses = [("mix", dm_of(np.column_stack([C[:, :nocc - 1], ha]), np.column_stack([C[:, :nocc - 1], la])))]
        if not args.labels:
            mol2 = mol_of(atoms, args.basis, 2)
            trip, et, t = run(dft.UKS(mol2), args.xc)
            rec.update(E_triplet=et * HARTREE, S2_triplet=s2(trip, mol2), conv_triplet=bool(trip.converged),
                       t_triplet=t)
            Ta, Tb = map(np_, trip.mo_coeff)
            guesses.append(("triplet", dm_of(Ta[:, :nocc], np.column_stack([Tb[:, :nocc - 1], Ta[:, nocc]]))))
        bs = []
        for gname, dm0 in guesses:
            mf, eb, t = run(dft.UKS(mol0), args.xc, dm0)
            bs.append((eb, gname, mf, t))
            rec[f"E_bs_{gname}"], rec[f"S2_bs_{gname}"] = eb * HARTREE, s2(mf, mol0)
            rec[f"conv_bs_{gname}"], rec[f"t_bs_{gname}"] = bool(mf.converged), t
        eb, gname, mf, _ = min((b for b in bs if b[2].converged), default=bs[0], key=lambda b: b[0])
        rec.update(E_bs=eb * HARTREE, S2_bs=s2(mf, mol0), bs_guess=gname)
        if eb < best_e - 0.1e-3 / HARTREE:
            best, best_e, best_kind = mf, eb, "bs"
    rec.update(E_singlet=best_e * HARTREE, singlet=best_kind, conv_singlet=bool(best.converged))
    if args.grad:
        t = time.time()
        g = np_(best.nuc_grad_method().kernel())
        rec.update(F=(-g * HARTREE / BOHR).tolist(), t_grad=time.time() - t)
        if "F_teacher" in atoms.arrays:
            d = atoms.arrays["F_teacher"] - (-g * HARTREE / BOHR)
            rec["F_rmse_teacher"] = float(np.sqrt((d ** 2).mean()))
    return rec


def claim(cdir, key, stale_min):
    """True if this process may compute `key`: no .done marker and no claim younger than stale_min (a claim that old
    belongs to a job that died). A stale claim is taken over by whoever creates the takeover file named after its
    mtime (exclusive create, so of several processes that see the same stale claim only one computes the frame)."""
    h = hashlib.md5(key.encode()).hexdigest()
    if (cdir / f"{h}.done").exists():
        return False
    p = cdir / f"{h}.claim"
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            mtime = p.stat().st_mtime
        except FileNotFoundError:
            return False
        if time.time() - mtime < 60 * stale_min:
            return False
        try:
            os.close(os.open(cdir / f"{h}.take{mtime:.6f}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return False
        p.touch()
        return True
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{os.environ.get('SLURM_JOB_ID', os.getpid())} {key}\n")
    return True


def mark_done(cdir, key):
    """Done marker for `key`; its claim may already be gone (a duplicate computation by a second taker)."""
    h = hashlib.md5(key.encode()).hexdigest()
    (cdir / f"{h}.done").touch()
    (cdir / f"{h}.claim").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xc", default="wb97m-v")
    ap.add_argument("--basis", default="def2-tzvpd")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--no-bs", action="store_true", help="skip the broken-symmetry and triplet states")
    ap.add_argument("--labels", action="store_true",
                    help="training labels: RKS and the broken-symmetry singlet from the HOMO/LUMO guess only, no triplet")
    ap.add_argument("--part", default="0/1", help="i/n: this process takes every n-th frame from i")
    ap.add_argument("--skip", nargs="*", default=[], help="JSON-line files whose frames are done")
    ap.add_argument("--claims", help="directory of claim files: processes (also of different jobs) share the frames "
                                     "instead of splitting them with --part")
    ap.add_argument("--stale-min", type=float, default=20.0)
    ap.add_argument("--wait-for", help="with --claims: when out of frames, rescan every 2 min until this file exists")
    ap.add_argument("--max-wait-min", type=float, default=10.0, help="give up waiting after this long without work")
    args = ap.parse_args()
    i, n = map(int, args.part.split("/"))
    cdir = pathlib.Path(args.claims) if args.claims else None
    if cdir:
        cdir.mkdir(parents=True, exist_ok=True)
    last_work = time.time()
    while True:
        done = {json.loads(line)["key"] for f in [args.out, *args.skip] if pathlib.Path(f).exists()
                for line in open(f) if line.strip()}
        todo = [(key, atoms) for key, atoms in frames_of(args.frames) if key not in done]
        todo = todo if cdir else todo[i::n]
        print(f"{len(done)} frames done, {len(todo)} to do here", flush=True)
        n_new = 0
        for key, atoms in todo:
            if cdir and not claim(cdir, key, args.stale_min):
                continue
            t0 = time.time()
            rec = label(key, atoms, args)
            rec["t_total"] = time.time() - t0
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if cdir:
                mark_done(cdir, key)
            n_new += 1
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                   if k not in ("F", "numbers", "positions")}, flush=True)
        if n_new:
            last_work = time.time()
        if not (cdir and args.wait_for) or (n_new == 0 and (pathlib.Path(args.wait_for).exists()
                                                           or time.time() - last_work > 60 * args.max_wait_min)):
            break
        if n_new == 0:
            time.sleep(120)


if __name__ == "__main__":
    main()
