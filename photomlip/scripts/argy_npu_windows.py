"""Argyrodite NPU runs against digital windows of the same length: the noise floor for a single run, which the
digital runs' own spread (8 x 100 ps) underestimates for an 8 h NPU run (~35 ps). Each digital run is cut into
non-overlapping windows of the NPU run's length (after --equil), and every window is analysed like a run
(scripts/precision_analysis_argy.py: Li diffusion coefficient, Li-S pair-distance distribution, PS4, temperature, and
the kinetic temperature of the Li and of the P/S/Cl framework from the stored momenta).
Per NPU run: the value, the digital window mean and spread, z, and the fraction of windows at least as far from the
digital mean; the RDF distance of each window is taken to the mean of the other digital runs (one run vs the rest).
Usage:
  python scripts/argy_npu_windows.py --npu runs/npu_argy/argy_final_npu_H_T600 \
      --ref 'runs/argy_md_check/cos2L_K512_ep300_T600/digital_s*' [--json out.json]
"""

import argparse
import glob
import importlib.util
import json
import pathlib

import numpy as np
from ase import units
from ase.io import read

_spec = importlib.util.spec_from_file_location("paa", pathlib.Path(__file__).with_name("precision_analysis_argy.py"))
paa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paa)


def load(d, equil_ps):
    d = pathlib.Path(d)
    a = json.loads((d / "meta.json").read_text()).get("args", {})
    dt, stride = a.get("dt", 1.0), a.get("stride", 50)
    frames = read(d / "traj.extxyz", ":")[int(equil_ps * 1000 / (dt * stride)):]
    T = np.load(d / "steps.npz")["T_kin"][int(equil_ps * 1000 / dt):]
    return frames, T, dt * stride / 1000, dt


def species_T(frames):
    """Kinetic temperature of the Li and of the anion framework (P, S, Cl) from the stored momenta."""
    m, Li = frames[0].get_masses(), frames[0].numbers == 3
    ke = np.array([(a.get_momenta() ** 2).sum(-1) for a in frames]) / (2 * m)
    return [float(ke[:, s].sum(1).mean() * 2 / (3 * s.sum() * units.kB)) for s in (Li, ~Li)]


def analyse(frames, T, dt_ps, args):
    obs, h, _ = paa.analyse_frames(frames, dt_ps, args)
    T_Li, T_PSCl = species_T(frames)
    return dict(D_Li=obs["D_Li"] * 1e5, ps4=obs["ps4"], T=float(T.mean()), T_Li=T_Li, T_PSCl=T_PSCl), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True, help="digital run dirs (globs allowed)")
    ap.add_argument("--equil", type=float, default=5.0)
    ap.add_argument("--origin-ps", type=float, default=1.0)
    ap.add_argument("--fit-from", type=float, default=2.0)
    ap.add_argument("--rdf-every", type=int, default=2)
    ap.add_argument("--json")
    args = ap.parse_args()
    refs = [load(r, args.equil) for g in args.ref for r in sorted(glob.glob(g))]
    full = [analyse(fr, T, dps, args)[1] for fr, T, dps, _ in refs]  # whole-run RDFs, for one-vs-rest
    hmean = np.mean(full, axis=0)
    out = []
    for run in args.npu:
        fr, T, dps, dt = load(run, args.equil)
        n, nT = len(fr), len(T)
        npu, h = analyse(fr, T, dps, args)
        npu["dRDF"] = float(0.5 * np.abs(h - hmean).sum())
        win = []
        for k, (rf, rT, rdps, _) in enumerate(refs):
            rest = np.mean([x for i, x in enumerate(full) if i != k], axis=0)
            for w in range(len(rf) // n):
                o, hw = analyse(rf[w * n:(w + 1) * n], rT[w * nT:(w + 1) * nT], rdps, args)
                o["dRDF"] = float(0.5 * np.abs(hw - rest).sum())
                win.append(o)
        res = dict(run=run, ps=n * dps, npu=npu, windows=win)
        print(f"== {pathlib.Path(run).name}: {n * dps:.1f} ps, {len(win)} digital windows")
        for key in ("T", "T_Li", "T_PSCl", "D_Li", "dRDF", "ps4"):
            v = np.array([o[key] for o in win])
            m, s = v.mean(), v.std(ddof=1)
            if key == "dRDF":  # one-sided: distance from the digital mean
                frac = np.mean(v >= npu[key])
                res[key] = dict(npu=npu[key], mean=m, sd=s, max=float(v.max()), frac_ge=float(frac))
                print(f"  {key:5s} NPU {npu[key]:.4f}   windows {m:.4f} ± {s:.4f} (max {v.max():.4f})   "
                      f"windows >= NPU {frac:.2f}")
            else:
                frac = np.mean(np.abs(v - m) >= abs(npu[key] - m))
                res[key] = dict(npu=npu[key], mean=m, sd=s, z=float((npu[key] - m) / s) if s > 0 else None,
                                frac_as_far=float(frac))
                print(f"  {key:5s} NPU {npu[key]:8.3f}   windows {m:8.3f} ± {s:6.3f}   z {(npu[key] - m) / s if s > 0 else 0:+5.2f}"
                      f"   windows as far {frac:.2f}")
        out.append(res)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
