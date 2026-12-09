"""Total-energy drift of batched umbrella runs without a thermostat (us_batched.py --friction 0): per molecule
E = E_student + bias 0.5 k (s - s0)^2 + kinetic 3/2 N k_B T_kin, from the stored frames. Like scripts/nve_drift.py:
the linear drift, converted to the excess temperature a Langevin thermostat of --friction would hold
(dT = P / (3 gamma N k_B)), and the random-walk rate D of E (detrended) as a diagnostic: for noise-like errors
D ~ 2 k_B T P, so D / (2 k_B T) is a second estimate of the same power, not an extra one. Calibration with injected
errors (1L student, 2 ps, 2026-11-11): noise 1 % predicts +4.1 K vs +3.8 K under the thermostat; fixed weights and
fixed point are overestimated 1.5-2.5x (the NVE run warms up). Averaged over the 24 molecules (windows), with the
standard error over molecules. Usage:
  python scripts/peropyrene/nve_drift_us.py runs/perop_nve_* [--friction 0.01]
"""

import argparse
import glob
import json
import pathlib

import numpy as np
from ase import units
from ase.io import read


def molecule(frames, dt_fs):
    t = np.array([a.info["step"] for a in frames]) * dt_fs / 1000.0  # ps
    n = len(frames[0])
    E = []
    for a in frames:
        tors = "tors" in a.info["name"]
        ds = a.info["cv"] - a.info["cv_target"]
        ds = np.radians((ds + 180.0) % 360.0 - 180.0) if tors else ds
        E.append(a.info["E_student"] + 0.5 * a.info["k_bias"] * ds * ds + 1.5 * n * units.kB * a.info["T_kin"])
    E = np.array(E) * 1000.0  # meV
    T = np.array([a.info["T_kin"] for a in frames])
    p = np.polyfit(t, E, 1)
    r = E - np.polyval(p, t)
    lags = np.arange(1, max(3, len(t) // 4))
    msd = np.array([np.mean((r[k:] - r[:-k]) ** 2) for k in lags])
    D = np.polyfit(lags * (t[1] - t[0]), msd, 1)[0]
    return p[0], D, T.mean(), n, t[-1] - t[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--friction", type=float, default=0.01, help="1/fs, for the equivalent thermostat excess")
    ap.add_argument("--json")
    args = ap.parse_args()
    res = []
    print(f"{'run':44s} {'ps':>5s} {'drift meV/ps/mol':>18s} {'D meV2/ps':>10s} {'T_kin':>6s} {'dT drift':>9s} "
          f"{'D/2kT->dT':>9s}")
    for run in args.runs:
        files = sorted(glob.glob(f"{run}/tors_*.extxyz") + glob.glob(f"{run}/dform_*.extxyz") +
                       glob.glob(f"{run}/gap_*.extxyz"))
        metas = sorted(glob.glob(f"{run}/meta_*.json"))
        if not files or not metas:
            continue
        dt = json.load(open(metas[0]))["args"]["dt"]
        m = np.array([molecule(read(f, ":"), dt) for f in files])
        drift, D, T, n, ps = m[:, 0], m[:, 1], m[:, 2].mean(), int(m[0, 3]), m[:, 4].mean()
        c = 3 * args.friction * n * units.kB  # eV/(fs K)
        dTd = drift.mean() * 1e-6 / c
        dTd_se = drift.std(ddof=1) / np.sqrt(len(drift)) * 1e-6 / c
        dTr = D.mean() / (2 * units.kB * T * 1000.0) * 1e-6 / c
        d = dict(run=run, n_mol=len(files), ps=float(ps), drift=float(drift.mean()),
                 drift_se=float(drift.std(ddof=1) / np.sqrt(len(drift))), D=float(D.mean()), T_kin=float(T),
                 dT_drift=float(dTd), dT_drift_se=float(dTd_se), dT_diff=float(dTr))
        res.append(d)
        print(f"{pathlib.Path(run).name:44s} {ps:5.2f} {d['drift']:8.1f} ± {d['drift_se']:6.1f} {d['D']:10.0f} {T:6.1f} "
              f"{dTd:5.2f}±{dTd_se:4.2f} {dTr:9.2f}")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
