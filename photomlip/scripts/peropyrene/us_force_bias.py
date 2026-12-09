"""Mean-force bias of an umbrella run's student forces (e.g. NPU) against the exact student on the same frames, and the
free-energy shift it predicts. For each window the stored student forces F are compared with the student evaluated
exactly (float64, projection on the host); the force error dF projected on the collective variable,
    d(dA/ds) = -< dF . g / |g|^2 >   (g = ds/dx; torsion in rad, distance in A),
is the first-order error of the mean force, and its integral over the windows (trapezoid on the window means of s)
is the predicted PMF shift. Random noise averages out of the window mean, so this isolates the systematic part.
Also prints the per-window rms force error and the energy error.
Usage: python scripts/peropyrene/us_force_bias.py results/mlip/perop_npu/perop_usb_npu_perop_1L \
           --student runs/invr3_cos_ep800/model.pt [--every 2] [--json out.json]
"""

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from us_batched import dihedral, distance  # noqa: E402

GROUPS = {"torsion": "tors_*.extxyz",
          "dform_cis": ["dform_1.60", "dform_1.75", "dform_1.90", "dform_2.10", "gap_1.95", "gap_2.05", "gap_2.15",
                        "gap_2.25", "gap_2.35", "gap_2.45", "gap_2.55"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--student", required=True)
    ap.add_argument("--starts", default="data/peropyrene/perop_us_starts.extxyz", help="for the atom roles")
    ap.add_argument("--skip-ps", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--json")
    args = ap.parse_args()
    from photomlip.engine import get_backend
    from photomlip.invr import InvREngine, InvRPotential

    m = InvRPotential.load(args.student)[0]
    eng = InvREngine(m, get_backend("inject:noise:0"), proj="host")
    d = pathlib.Path(args.run)
    r = json.loads(read(args.starts, 0).info["roles"])
    out = {}
    for cv, pat in GROUPS.items():
        files = sorted(glob.glob(str(d / pat))) if isinstance(pat, str) else [str(d / f"{p}.extxyz") for p in pat]
        rows = []
        for f in files:
            fr = read(f, ":")
            fr = [a for a in fr if a.info["step"] * 0.5 / 1000 >= args.skip_ps + 0.3][::args.every]
            pos = np.array([a.positions for a in fr])
            Fs = np.array([a.arrays["F_student"] for a in fr])
            Es = np.array([a.info["E_student"] for a in fr])
            E0, F0 = eng.batch(pos)
            dF = Fs - F0
            if cv == "torsion":
                s, g = dihedral(pos, r["a"], r["c1"], r["c2"], r["b"])
                s0 = np.radians(fr[0].info["cv_target"])
                s = s0 + (s - s0 + np.pi) % (2 * np.pi) - np.pi
            else:
                s, g = distance(pos, r["f1"], r["f2"])
            proj = -(dF * g).sum((1, 2)) / (g * g).sum((1, 2))
            mf0 = -(F0 * g).sum((1, 2)) / (g * g).sum((1, 2))
            rows.append(dict(window=pathlib.Path(f).stem, n=len(fr), s_mean=float(np.mean(s)),
                             dmf=float(proj.mean()), dmf_se=float(proj.std(ddof=1) / np.sqrt(len(proj))),
                             mf_exact=float(mf0.mean()), F_rms=float(np.sqrt((dF ** 2).mean()) * 1000),
                             F_mean_abs=float(np.abs(dF.mean(0)).mean() * 1000),
                             dE_mean=float((Es - E0).mean() * 1000), dE_std=float((Es - E0).std() * 1000)))
        rows.sort(key=lambda x: x["s_mean"])
        s = np.array([x["s_mean"] for x in rows])
        dmf = np.array([x["dmf"] for x in rows])
        shift = np.concatenate([[0.0], np.cumsum(0.5 * (dmf[1:] + dmf[:-1]) * np.diff(s))])
        unit = "deg" if cv == "torsion" else "A"
        print(f"== {cv}: window, <s> ({unit}), d(dA/ds) (meV/{'rad' if cv == 'torsion' else 'A'}), "
              f"predicted shift (meV), rms dF (meV/A), <dE> (meV)")
        for x, sh in zip(rows, shift):
            x["shift_meV"] = float(sh * 1000)
            ss = np.degrees(x["s_mean"]) % 360 if cv == "torsion" else x["s_mean"]
            print(f"  {x['window']:12s} {ss:8.2f} {x['dmf'] * 1000:9.1f} ± {x['dmf_se'] * 1000:6.1f} {sh * 1000:8.1f} "
                  f"{x['F_rms']:7.1f} {x['dE_mean']:8.1f}")
        out[cv] = rows
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(args=vars(args), windows=out), indent=1))


if __name__ == "__main__":
    main()
