"""Fine-tuned vs foundation MACE-OMOL-0 against the omega-B97M-V lowest-singlet labels (labels_to_xyz.py output):
energy RMSE after removing each model's mean offset over the split, force RMSE, both per split, per source and for
closed-shell (RKS) vs broken-symmetry frames; and the reaction landscape of the check frames relative to the twisted E
minimum (minima, torsion scan, NEB Z -> cis): torsion barrier, Z, ring-closure barrier, cis, trans.
Usage: python scripts/peropyrene/eval_teacher.py --models ft=runs/perop_ft/perop_ft.model foundation=omol-0 \
       --data data/peropyrene/ft/test.xyz data/peropyrene/ft/valid.xyz --out runs/perop_ft/eval.json [--device cuda]"""

import argparse
import json
import pathlib
import re
from collections import defaultdict

import numpy as np
from ase.io import read


def calc_of(spec, device):
    if spec == "omol-0":
        from photomlip.teachers import get_teacher
        return get_teacher("omol-0", dtype="float64", device=device)
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=spec, device=device, default_dtype="float64")


def predict(calc, frames):
    E, F = [], []
    for a in frames:
        b = a.copy()
        b.info.update(charge=0, spin=1)
        calc.reset()
        b.calc = calc
        E.append(b.get_potential_energy())
        F.append(b.get_forces().copy())
    return np.array(E), F


def stats(idx, dE, dF):
    if not idx:
        return None
    e = dE[idx] - dE[idx].mean()
    f = np.concatenate([dF[i].ravel() for i in idx])
    return dict(n=len(idx), E_rmse_meV=1e3 * float(np.sqrt(np.mean(e ** 2))), F_rmse_meV_A=1e3 * float(np.sqrt(np.mean(f ** 2))))


def landscape(frames, E):
    """Energies relative to the twisted E minimum for the named check frames (eV)."""
    by = {a.info.get("name", ""): e for a, e in zip(frames, E)}
    if "Etw" not in by:
        return None
    rel = {k: float(v - by["Etw"]) for k, v in by.items()
           if k in ("E", "Etw", "Z", "trans", "cis") or k.startswith(("scan_", "neb_cis_"))}
    scan = [v for k, v in rel.items() if k.startswith("scan_") and 60 <= float(k[5:]) <= 140]
    neb = [v for k, v in rel.items() if k.startswith("neb_cis_")]
    key = dict(torsion_barrier=max(scan) if scan else None, Z=rel.get("Z"), cis=rel.get("cis"), trans=rel.get("trans"),
               ring_closure_TS=max(neb) if neb else None, planar_E=rel.get("E"))
    return dict(key=key, all=rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path (path omol-0: the foundation model)")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    models = dict(m.split("=", 1) for m in args.models)
    res = dict(models=models, splits={})
    for path in args.data:
        frames = read(path, ":")
        split = pathlib.Path(path).stem
        Eref = np.array([a.info["REF_energy"] for a in frames])
        Fref = [a.arrays["REF_forces"] for a in frames]
        groups = defaultdict(list)
        for i, a in enumerate(frames):
            groups["all"].append(i)
            groups[f"singlet:{a.info['singlet']}"].append(i)
            groups[f"source:{re.sub(r'_[0-9.]+$', '', a.info['config_type'])}"].append(i)
        out = dict(DFT_landscape=landscape(frames, Eref))
        for name, spec in models.items():
            E, F = predict(calc_of(spec, args.device), frames)
            dE, dF = E - Eref, [f - g for f, g in zip(F, Fref)]
            out[name] = dict(groups={g: stats(ix, dE, dF) for g, ix in sorted(groups.items())},
                             landscape=landscape(frames, E))
        res["splits"][split] = out
        print(f"== {split} ({len(frames)} frames)")
        for g in sorted(groups):
            print(f"  {g:24s} " + "  ".join(f"{n}: E {out[n]['groups'][g]['E_rmse_meV']:6.1f} meV, F "
                                              f"{out[n]['groups'][g]['F_rmse_meV_A']:6.1f} meV/A" for n in models))
        if out["DFT_landscape"]:
            print("  landscape rel. Etw (eV):", "  ".join(
                f"{k} DFT {v:.3f} " + " ".join(f"{n} {out[n]['landscape']['key'][k]:.3f}" for n in models)
                for k, v in out["DFT_landscape"]["key"].items() if v is not None))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
