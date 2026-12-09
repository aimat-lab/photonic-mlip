"""Radial position of the hydronium in the H+(H2O)21 runs: each run on the photonic processor against windows of the
same length from the CPU-reference runs (the test of Fig. 4b), and the pooled mean against means of as many windows.

r_rel: distance of the hydronium O from the O centre of mass divided by the mean distance of all O (frame_obs of
npu_long_extra.py; frames without exactly one O with three nearest H are skipped). Per run: mean over the frames in
[equil, equil + window). CPU windows: consecutive windows of the same length after equil in every reference run.
The CPU-reference trajectories may be thinned (every 10th frame of the Zenodo copy): r_rel is a time average, so the
stride only changes its noise slightly; --npu-stride thins the processor runs the same way for a check.
Usage: python scripts/cluster_hydronium_radial.py --npu <run dirs> --ref <run dirs> --window 24 --json out.json
"""

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from npu_long_extra import frame_obs, md_run  # noqa: E402


def r_series(d, stride=1):
    frames, t_fr, _, _ = md_run(d)
    frames, t_fr = frames[::stride], t_fr[::stride]
    return t_fr, np.array([frame_obs(a)[2] for a in frames])


def windows(t, r, equil, w):
    out = []
    dt = float(np.median(np.diff(t)))  # the last frame covers one frame interval
    for j in range(int((t[-1] + dt - equil) / w + 1e-6)):
        m = (t >= equil + j * w) & (t < equil + (j + 1) * w)
        if np.isfinite(r[m]).sum():
            out.append(float(np.nanmean(r[m])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--equil", type=float, default=2.0)
    ap.add_argument("--window", type=float, default=24.0, help="ps, the length of one run on the photonic processor")
    ap.add_argument("--npu-stride", type=int, default=1)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    npu = {}
    for d in a.npu:
        t, r = r_series(d, a.npu_stride)
        w = windows(t, r, a.equil, a.window)
        npu[pathlib.Path(d).name] = w[0]  # first window = the run (runs are about equil + window long)
    cpu, cpu_runs = [], {}
    for d in a.ref:
        t, r = r_series(d)
        cpu_runs[pathlib.Path(d).name] = windows(t, r, a.equil, a.window)
        cpu += cpu_runs[pathlib.Path(d).name]
    cpu = np.array(cpu)
    v = np.array(list(npu.values()))
    lo, hi = np.percentile(cpu, [2.5, 97.5])
    means = np.array([np.mean(c) for c in itertools.combinations(cpu, len(v))])
    mu = cpu.mean()
    p_two = float(np.mean(np.abs(means - mu) >= abs(v.mean() - mu)))
    p_low = float(np.mean(means <= v.mean()))
    res = dict(args=vars(a), npu_runs=npu, npu_mean=float(v.mean()), npu_se=float(v.std(ddof=1) / np.sqrt(len(v))),
               cpu_windows=cpu.tolist(), cpu_windows_per_run=cpu_runs, cpu_mean=float(mu),
               cpu_sd=float(cpu.std(ddof=1)), cpu_p2_5=float(lo), cpu_p97_5=float(hi),
               n_npu_below_p2_5=int((v < lo).sum()), n_npu_above_p97_5=int((v > hi).sum()),
               p_mean_two_sided=p_two, p_mean_low=p_low, n_combinations=len(means))
    pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.json).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: x for k, x in res.items() if k not in ("cpu_windows", "cpu_windows_per_run", "args")}, indent=1))


if __name__ == "__main__":
    main()
