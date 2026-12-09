"""Further observables of the long H+(H2O)21 runs (NPU, digital, teacher), the ones scripts/npu_long_analysis.py leaves
out: the O-H pair-distance distribution, the excess proton's sharing coordinate, the Zundel fraction, the hydronium's
radial position and the width of the kinetic-temperature distribution.
- Sharing coordinate: for the hydronium (the O with three nearest H) and each of its H, delta = d(O_b-H) - d(O_h-H)
  with O_b the nearest other O; the smallest delta of the three is the most shared proton. Zundel-like: delta < 0.1 A.
- Radial position: distance of the hydronium O from the O centre of mass, divided by the mean of all O (< 1: inside,
  > 1: surface).
- O-H distribution: all O-H distances 0.8-6 A (0.02 A bins), normalized; half-L1 distance to the digital one.
- Temperature: mean and standard deviation of the per-step kinetic temperature (canonical: T sqrt(2 / 3N)).
Means and errors over blocks of --block-ps after --equil ps (as npu_long_analysis.py).
Usage: python scripts/npu_long_extra.py --npu results/mlip/cluster_final_npu_long* --ref runs/precision/md/digital_s* \
           --teacher 'data/ref_cluster/hw21_T300_s1[012]_*.extxyz' --json results/mlip/npu_long/extra.json
"""

import argparse
import glob
import json
import pathlib

import numpy as np
from ase.io import read

BINS_OH = np.arange(0.8, 6.0001, 0.02)
BINS_DELTA = np.arange(0.0, 1.5001, 0.02)


def frame_obs(a):
    p, Z = a.positions, a.numbers
    O, H = np.flatnonzero(Z == 8), np.flatnonzero(Z == 1)
    dOH = np.linalg.norm(p[H][:, None] - p[O][None], axis=2)  # (H, O)
    near = dOH.argmin(1)
    nH = np.bincount(near, minlength=len(O))
    three = np.flatnonzero(nH == 3)
    h_oh = np.histogram(dOH.ravel(), BINS_OH)[0]
    if len(three) != 1:
        return h_oh, np.nan, np.nan
    k = three[0]
    deltas = []
    for h in np.flatnonzero(near == k):
        d = dOH[h].copy()
        dh = d[k]
        d[k] = np.inf
        deltas.append(d.min() - dh)
    com = p[O].mean(0)
    rO = np.linalg.norm(p[O] - com, axis=1)
    return h_oh, float(min(deltas)), float(rO[k] / rO.mean())


def run_blocks(frames, t_fr, T, t_T, equil, block):
    out = []
    for b in range(int((t_fr[-1] - equil) // block)):
        lo, hi = equil + b * block, equil + (b + 1) * block
        fr = [a for a, t in zip(frames, t_fr) if lo <= t < hi]
        obs = [frame_obs(a) for a in fr]
        h = np.sum([o[0] for o in obs], axis=0)
        dl = np.array([o[1] for o in obs])
        rr = np.array([o[2] for o in obs])
        Tb = T[(t_T >= lo) & (t_T < hi)]
        out.append(dict(hist_oh=h / max(h.sum(), 1), hist_delta=np.histogram(dl[np.isfinite(dl)], BINS_DELTA)[0],
                        delta_mean=float(np.nanmean(dl)), zundel=float(np.nanmean(dl < 0.1)),
                        r_rel=float(np.nanmean(rr)), T_mean=float(np.nanmean(Tb)), T_std=float(np.nanstd(Tb))))
    return out


def md_run(d):
    d = pathlib.Path(d)
    dt = json.loads((d / "meta.json").read_text())["args"]["dt"]
    frames = read(d / "traj.extxyz", ":")
    t_fr = np.array([a.info["step"] * dt / 1000 for a in frames])
    T = np.load(d / "steps.npz")["T_kin"]
    return frames, t_fr, T, (np.arange(len(T)) + 1) * dt / 1000


def teacher_run(f):
    frames = read(f, ":")
    t = np.arange(len(frames)) * 0.01
    T = np.array([a.info.get("T_kin", np.nan) for a in frames])
    return frames, t, T, t


def summarize(bl):
    row = dict(n_blocks=len(bl))
    for k in ("delta_mean", "zundel", "r_rel", "T_mean", "T_std"):
        v = np.array([b[k] for b in bl])
        row[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npu", nargs="+", required=True)
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--teacher", nargs="*", default=[])
    ap.add_argument("--label", default="npu")
    ap.add_argument("--equil", type=float, default=2.0)
    ap.add_argument("--block-ps", type=float, default=12.0)
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--json")
    args = ap.parse_args()
    B = {args.label: [b for d in args.npu for b in run_blocks(*md_run(d), args.equil, args.block_ps)],
         "digital": [b for d in args.ref for b in run_blocks(*md_run(d), args.equil, args.block_ps)]}
    if args.teacher:
        B["teacher"] = [b for f in sorted(p for pat in args.teacher for p in glob.glob(pat))
                        for b in run_blocks(*teacher_run(f), 0.0, args.block_ps)]
    H = {k: np.mean([b["hist_oh"] for b in v], axis=0) for k, v in B.items()}
    table = {k: summarize(v) for k, v in B.items()}
    for k in B:
        table[k]["dOH_vs_digital"] = float(0.5 * np.abs(H[k] - H["digital"]).sum())
    hn, hd = np.array([b["hist_oh"] for b in B[args.label]]), np.array([b["hist_oh"] for b in B["digital"]])
    pool, n = np.concatenate([hn, hd]), len(hn)
    rng = np.random.default_rng(0)
    null = np.array([0.5 * np.abs(pool[i[:n]].mean(0) - pool[i[n:]].mean(0)).sum()
                     for i in (rng.permutation(len(pool)) for _ in range(args.n_null))])
    f = lambda v, p=3: f"{v[0]:.{p}f} ± {v[1]:.{p}f}"  # noqa: E731
    print(f"block {args.block_ps} ps after {args.equil} ps")
    print(f"{'':8s} {'blocks':>6s} {'delta (A)':>16s} {'Zundel':>16s} {'r_H3O / <r_O>':>16s} {'T (K)':>14s} "
          f"{'sigma_T (K)':>14s} {'dOH vs dig':>10s}")
    for k, r in table.items():
        print(f"{k:8s} {r['n_blocks']:6d} {f(r['delta_mean']):>16s} {f(r['zundel']):>16s} {f(r['r_rel']):>16s} "
              f"{f(r['T_mean'], 1):>14s} {f(r['T_std'], 1):>14s} {r['dOH_vs_digital']:10.4f}")
    n_atoms = len(read(sorted(p for p in args.ref)[0] + "/traj.extxyz", index=0))
    T0 = table["digital"]["T_mean"][0]
    print(f"dOH {args.label} vs digital {table[args.label]['dOH_vs_digital']:.4f}; permutation null 95 % "
          f"{np.quantile(null, 0.95):.4f} (p {np.mean(null >= table[args.label]['dOH_vs_digital']):.3f}); canonical "
          f"sigma_T for {n_atoms} atoms at {T0:.0f} K: {T0 * np.sqrt(2 / (3 * n_atoms)):.1f} K")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(
            args=vars(args), table=table, dOH_null_q95=float(np.quantile(null, 0.95)),
            hist_oh={k: v.tolist() for k, v in H.items()},
            hist_delta={k: np.sum([b["hist_delta"] for b in v], axis=0).tolist() for k, v in B.items()},
            bins_oh=BINS_OH.tolist(), bins_delta=BINS_DELTA.tolist()), indent=1))


if __name__ == "__main__":
    main()
