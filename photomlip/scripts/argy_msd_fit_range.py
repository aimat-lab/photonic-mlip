"""Lithium diffusion coefficient of the Li6PS5Cl CPU-reference runs for different fit ranges of the mean-squared
displacement: the full runs fitted from 2 ps to half the run (as in the validation against the teacher), the same runs
fitted from later lags, and windows of the length of one run on the photonic processor fitted from 2 ps to half the
window (as in Fig. 4d). If the MSD were linear from 2 ps, all would agree. Uses diffusion() of precision_analysis_argy.py
(lags up to half the trajectory, origins every 1 ps). Frame times from the stored step numbers, so thinned trajectories
work (the Zenodo copy keeps every 10th frame, 0.5 ps apart).
Usage: python scripts/argy_msd_fit_range.py --runs <run dirs> --window 31.6 --json out.json [--source text]
"""

import argparse
import importlib.util
import json
import pathlib

import numpy as np
from ase.io import read

_spec = importlib.util.spec_from_file_location("paa", pathlib.Path(__file__).with_name("precision_analysis_argy.py"))
paa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paa)


def msd_curve(pos, numbers, masses, dt_ps, origin_ps=1.0):
    com = (pos * masses[None, :, None]).sum(1) / masses.sum()
    p = pos - com[:, None, :]
    lags = np.arange(1, len(p) // 2)
    step = max(1, int(round(origin_ps / dt_ps)))
    Li = numbers == 3
    msd = np.array([np.mean(((p[np.arange(0, len(p) - l, step) + l][:, Li] - p[np.arange(0, len(p) - l, step)][:, Li]) ** 2)
                            .sum(-1)) for l in lags])
    return lags * dt_ps, msd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--equil", type=float, default=5.0)
    ap.add_argument("--window", type=float, default=31.6, help="ps, length of one run on the photonic processor")
    ap.add_argument("--fit-from", type=float, nargs="+", default=[2.0, 5.0, 10.0, 16.0])
    ap.add_argument("--source", default="")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    full = {f: [] for f in a.fit_from}
    win = []
    for d in a.runs:
        d = pathlib.Path(d)
        dt = json.loads((d / "meta.json").read_text()).get("args", {}).get("dt", 1.0)
        fr = read(d / "traj.extxyz", ":")
        t = np.array([x.info["step"] for x in fr]) * dt / 1000
        fr = [x for x, ti in zip(fr, t) if ti >= a.equil]
        dps = float(np.median(np.diff(t)))
        pos = np.array([x.positions for x in fr])
        Z, m = fr[0].numbers, fr[0].get_masses()
        tau, msd = msd_curve(pos, Z, m, dps)
        for f in a.fit_from:
            s = tau >= f
            full[f].append(float(np.polyfit(tau[s], msd[s], 1)[0] / 6 * 1e-4))
        n = int(round(a.window / dps))
        for w in range(len(pos) // n):
            win.append(paa.diffusion(pos[w * n:(w + 1) * n], Z, m, dps, 1.0, 2.0)[0])
    res = dict(args=vars(a), frame_ps=dps, n_runs=len(a.runs),
               full={f"fit_from_{f:g}": dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v))),
                                             per_run=v) for f, v in full.items()},
               windows=dict(mean=float(np.mean(win)), sd=float(np.std(win, ddof=1)), n=len(win), values=win))
    pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.json).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if k != "full" else {kk: round(vv["mean"] * 1e6, 2) for kk, vv in v.items()})
                      for k, v in res.items() if k not in ("args", "windows")}),
          "windows", round(res["windows"]["mean"] * 1e6, 2), "x1e-6 cm2/s")


if __name__ == "__main__":
    main()
