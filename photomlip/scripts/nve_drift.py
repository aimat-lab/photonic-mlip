"""Total-energy drift of NVE runs (scripts/npu_md.py with --friction 0): a test of whether a backend's error makes the
forces non-conservative. Per run: linear fit of E_pot + E_kin over time, as meV/ps and meV/ps per atom, its standard
error from 4 contiguous blocks, and the excess temperature a Langevin thermostat of --friction would hold against that
power (the thermostat removes 2 gamma times the excess kinetic energy 3/2 N k_B dT, so dT = P / (3 gamma N k_B)).
Usage:
  python scripts/nve_drift.py runs/nve/* [--friction 0.01] [--json out.json]
"""

import argparse
import json
import pathlib

import numpy as np
from ase import units
from ase.io import read


def drift(run, friction):
    tr = read(str(pathlib.Path(run) / "traj.extxyz"), index=":")
    t = np.array([a.info["t_fs"] for a in tr]) / 1000.0  # ps
    E = np.array([a.info["E_pot"] + a.get_kinetic_energy() for a in tr]) * 1000.0  # meV
    T = np.array([a.info["T_kin"] for a in tr])
    n = len(tr[0])
    slope = np.polyfit(t, E, 1)[0]
    blocks = [np.polyfit(t[b], E[b], 1)[0] for b in np.array_split(np.arange(len(t)), 4)]
    se = float(np.std(blocks, ddof=1) / 2)
    dT = slope * 1e-3 / 1000.0 / (3 * friction * n * units.kB)  # eV/fs over (1/fs * eV/K)
    # random walk of E, <(E(t+s) - E(t))^2> = a + D s after detrending, as a diagnostic: for noise-like errors
    # D ~ 2 k_B T P, so dT_diff = D / (2 k_B T) / (3 gamma N k_B) is a second estimate of the same heating as the
    # drift, not an extra one (see scripts/peropyrene/nve_drift_us.py for the calibration).
    r = E - np.polyval(np.polyfit(t, E, 1), t)
    dts = t[1] - t[0]
    lags = np.arange(1, max(3, len(t) // 4))
    msd = np.array([np.mean((r[k:] - r[:-k]) ** 2) for k in lags])
    D = float(np.polyfit(lags * dts, msd, 1)[0])  # meV^2/ps
    kT = units.kB * T.mean() * 1000.0  # meV
    P_diff = D / (2 * kT)  # meV/ps
    dT_diff = P_diff * 1e-6 / (3 * friction * n * units.kB)
    return dict(run=str(run), n_atoms=n, ps=float(t[-1] - t[0]), drift_meV_ps=float(slope), drift_se=se,
                drift_meV_ps_atom=float(slope / n), T_start=float(T[:10].mean()), T_end=float(T[-10:].mean()),
                E_std_meV=float(np.std(r)), dT_langevin_K=float(dT), E_diffusion_meV2_ps=D,
                P_diff_meV_ps=float(P_diff), dT_diff_K=float(dT_diff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--friction", type=float, default=0.01, help="1/fs, for the equivalent thermostat excess")
    ap.add_argument("--json")
    args = ap.parse_args()
    res = []
    print(f"{'run':44s} {'ps':>5s} {'drift meV/ps':>18s} {'per atom':>9s} {'T start':>8s} {'T end':>7s} "
          f"{'dT@Langevin':>11s} {'E std':>6s} {'D meV2/ps':>10s} {'dT diff':>8s}")
    for r in args.runs:
        if not (pathlib.Path(r) / "traj.extxyz").exists():
            continue
        d = drift(r, args.friction)
        res.append(d)
        print(f"{pathlib.Path(r).name:44s} {d['ps']:5.2f} {d['drift_meV_ps']:9.1f} ± {d['drift_se']:6.1f} "
              f"{d['drift_meV_ps_atom']:9.2f} {d['T_start']:8.1f} {d['T_end']:7.1f} {d['dT_langevin_K']:11.2f} "
              f"{d['E_std_meV']:6.1f} {d['E_diffusion_meV2_ps']:10.0f} {d['dT_diff_K']:8.2f}")
    if args.json:
        json.dump(res, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
