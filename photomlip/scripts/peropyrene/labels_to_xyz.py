"""MACE training files from the omega-B97M-V labels of dft_check.py (lowest singlet: RKS or broken-symmetry UKS): one
extxyz per split with REF_energy, REF_forces, total_charge 0, total_spin 1 (multiplicity, as atoms.info["spin"] of the
MACE-OMOL calculator) and config_type = source (window or check group).
- test: the check frames (runs/perop_dft/dft.jsonl: minima, torsion scan, NEB Z -> cis, basin MD), sampled
  independently of the training windows;
- valid: a random --valid-frac of the label frames, drawn per source file;
- train: the rest.
Frames are deduplicated by key; frames whose lowest singlet did not converge are dropped. Geometries come from the
label line, or, for lines without one (the check), from the source extxyz named in the key.
Usage: python scripts/peropyrene/labels_to_xyz.py --labels 'runs/perop_lab/lab_*.jsonl' --check runs/perop_dft/dft.jsonl \
       --out data/peropyrene/ft"""

import argparse
import glob
import json
import pathlib
from collections import defaultdict

import numpy as np
from ase import Atoms
from ase.io import read, write


def records(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                out.setdefault(r["key"], r)
    return out


def atoms_of(r, cache):
    if "positions" in r:
        return Atoms(numbers=r["numbers"], positions=r["positions"])
    path, _, rest = r["key"].partition("@")
    sl, _, k = rest.partition("#")
    if (path, sl) not in cache:
        cache[path, sl] = read(path, index=sl or ":")
    a = cache[path, sl][int(k)]
    return Atoms(numbers=a.numbers, positions=a.positions)


def source(r):
    return pathlib.Path(r["key"].partition("@")[0]).stem


def converged(r):
    if "conv_singlet" in r:
        return r["conv_singlet"]
    return r["conv_bs_mix"] if r["singlet"] == "bs" else r["conv_rks"]


def frame(r, cache, split):
    a = atoms_of(r, cache)
    a.info.update(REF_energy=r["E_singlet"], total_charge=0, total_spin=1, config_type=source(r), key=r["key"],
                  name=r.get("name") or "",
                  singlet=r["singlet"], S2=r.get("S2_bs", 0.0), split=split)
    a.arrays["REF_forces"] = np.asarray(r["F"])
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="runs/perop_lab/lab_*.jsonl")
    ap.add_argument("--check", default="runs/perop_dft/dft.jsonl")
    ap.add_argument("--out", default="data/peropyrene/ft")
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab, chk = records(args.labels), records(args.check)
    cache, rng = {}, np.random.default_rng(args.seed)
    dropped = [k for k, r in {**lab, **chk}.items() if not converged(r) or "F" not in r]
    lab = {k: r for k, r in lab.items() if k not in dropped and k not in chk}
    chk = {k: r for k, r in chk.items() if k not in dropped}
    by_src = defaultdict(list)
    for k in sorted(lab):
        by_src[source(lab[k])].append(k)
    valid = set()
    for src, keys in by_src.items():
        n = max(1, int(round(args.valid_frac * len(keys))))
        valid.update(rng.choice(keys, n, replace=False).tolist())
    splits = dict(train=[frame(lab[k], cache, "train") for k in sorted(lab) if k not in valid],
                  valid=[frame(lab[k], cache, "valid") for k in sorted(lab) if k in valid],
                  test=[frame(chk[k], cache, "test") for k in sorted(chk)])
    for name, frames in splits.items():
        write(out / f"{name}.xyz", frames, format="extxyz")
    summary = {name: dict(n=len(fr), bs=sum(a.info["singlet"] == "bs" for a in fr),
                          sources=dict(sorted(defaultdict(int, {s: sum(a.info["config_type"] == s for a in fr)
                                                                for s in {a.info["config_type"] for a in fr}}).items())))
               for name, fr in splits.items()}
    summary["dropped"] = dropped
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print({k: (v["n"], v["bs"]) for k, v in summary.items() if k != "dropped"}, "dropped", len(dropped))


if __name__ == "__main__":
    main()
