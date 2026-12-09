"""Block statistics of long H+(H2O)21 MD runs (the 8 h NPU runs, pooled if several) against the digital student and
the teacher.
Every run is cut into blocks of --block-ps after --equil ps; the blocks are the samples for means and standard errors,
so one long run and several short ones are compared at the same block length (report two block lengths: if the error
bars grow with the block length, the blocks are still correlated). Observables as in scripts/precision_analysis.py.
O-O distribution: the half-L1 distance of the long runs' mean histogram to the digital one is compared with its
sampling noise by a permutation test: the NPU and digital blocks are pooled and split at random into sets of the
same sizes (H0: both come from one distribution). The older null (random digital subsets of the NPU's size against
the remaining digital blocks) is kept while the digital set is more than twice the NPU's. Drift: mean temperature
per segment of each long run (one per --continue segment).
Usage: python scripts/npu_long_analysis.py runs/npu/cluster_final_npu_long --ref runs/precision/md/digital_s* \
    --teacher 'data/ref_cluster/hw21_T300_s1[012]_*.extxyz' --block-ps 12 --json results/npu_long_b12.json
"""

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from precision_analysis import frame_stats, hops  # noqa: E402


def md_run(d):
    """Frames with their time (ps) and the per-step temperature with its time, from an npu_md.py output directory."""
    d = pathlib.Path(d)
    dt = json.loads((d / "meta.json").read_text())["args"]["dt"]
    frames = read(d / "traj.extxyz", ":")
    t_fr = np.array([a.info["step"] * dt / 1000 for a in frames])
    T = np.load(d / "steps.npz")["T_kin"]
    return frames, t_fr, T, (np.arange(len(T)) + 1) * dt / 1000


def teacher_run(f):
    frames = read(f, ":")  # 10 fs per frame (dt 0.5 fs, stride 20), equilibrated
    t = np.arange(len(frames)) * 0.01
    T = np.array([a.info.get("T_kin", np.nan) for a in frames])
    return frames, t, T, t


def blocks(name, run, equil, block, persist):
    frames, t_fr, T, t_T = run
    out = []
    for b in range(int((t_fr[-1] - equil) // block)):
        lo, hi = equil + b * block, equil + (b + 1) * block
        fr = [a for a, t in zip(frames, t_fr) if lo <= t < hi]
        hist, obs, hyd = frame_stats(fr)
        out.append(dict(run=name, block=b, T=float(np.nanmean(T[(t_T >= lo) & (t_T < hi)])),
                        hops_per_ps=hops(hyd, persist) / block, hist=hist, **obs))
    return out


def half_l1(h1, h2):
    return float(0.5 * np.abs(h1 - h2).sum())


def summarize(bl):
    row = dict(n_blocks=len(bl))
    for k in ("T", "n_OO", "bent", "defect", "hops_per_ps"):
        v = np.array([b[k] for b in bl])
        row[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("long", nargs="+", help="the long run(s) (npu_md.py output directories), pooled")
    ap.add_argument("--ref", nargs="+", required=True, help="digital runs (npu_md.py output directories)")
    ap.add_argument("--teacher", nargs="*", default=[])
    ap.add_argument("--equil", type=float, default=2.0)
    ap.add_argument("--block-ps", type=float, default=12.0)
    ap.add_argument("--persist", type=int, default=5)
    ap.add_argument("--n-null", type=int, default=2000)
    ap.add_argument("--json")
    args = ap.parse_args()

    long_runs = {d: md_run(d) for d in args.long}
    B = dict(npu=[b for d, r in long_runs.items() for b in blocks(pathlib.Path(d).name, r, args.equil, args.block_ps,
                                                                    args.persist)])
    B["digital"] = [b for d in args.ref for b in blocks(pathlib.Path(d).name, md_run(d), args.equil, args.block_ps,
                                                          args.persist)]
    if args.teacher:  # teacher runs are equilibrated: no equilibration skipped
        B["teacher"] = [b for f in sorted(p for pat in args.teacher for p in glob.glob(pat))
                        for b in blocks(pathlib.Path(f).name, teacher_run(f), 0.0, args.block_ps, args.persist)]
    H = {k: np.mean([b["hist"] for b in v], axis=0) for k, v in B.items()}
    table = {k: summarize(v) for k, v in B.items()}
    for k in B:
        table[k]["dOO_vs_digital"] = half_l1(H[k], H["digital"])
        if "teacher" in H:
            table[k]["dOO_vs_teacher"] = half_l1(H[k], H["teacher"])

    # sampling noise of dOO vs digital: permutation test over the pooled NPU and digital blocks
    rng = np.random.default_rng(0)
    hd = np.array([b["hist"] for b in B["digital"]])
    hn = np.array([b["hist"] for b in B["npu"]])
    n = len(hn)
    pool = np.concatenate([hn, hd])
    null = []
    for _ in range(args.n_null):
        idx = rng.permutation(len(pool))
        null.append(half_l1(pool[idx[:n]].mean(0), pool[idx[n:]].mean(0)))
    null = np.array(null)
    p_value = float(np.mean(null >= table["npu"]["dOO_vs_digital"]))
    null_old = None
    if len(hd) > 2 * n:
        null_old = np.array([half_l1(hd[i[:n]].mean(0), hd[i[n:]].mean(0))
                             for i in (rng.permutation(len(hd)) for _ in range(args.n_null))])

    # drift over each long run: mean temperature per segment
    T_seg, slope = {}, {}
    for d, r in long_runs.items():
        seg = json.loads((pathlib.Path(d) / "summary.json").read_text()).get("segments", [])
        edges = np.cumsum([0] + [s["steps"] for s in seg])
        T_seg[d] = [float(r[2][a:b].mean()) for a, b in zip(edges[:-1], edges[1:])]
        slope[d] = float(np.polyfit(np.arange(len(T_seg[d])), T_seg[d], 1)[0]) if len(T_seg[d]) > 2 else None
    per_run = {d: summarize([b for b in B["npu"] if b["run"] == pathlib.Path(d).name]) for d in args.long}

    f = lambda v, p=2: f"{v[0]:7.{p}f} ± {v[1]:.{p}f}"  # noqa: E731
    print(f"block {args.block_ps} ps after {args.equil} ps")
    print(f"{'':8s} {'blocks':>6s} {'T (K)':>16s} {'n_OO':>16s} {'bent':>18s} {'hops/ps':>16s} "
          f"{'dOO vs dig':>10s} {'dOO vs tea':>10s}")
    for k, r in table.items():
        print(f"{k:8s} {r['n_blocks']:6d} {f(r['T']):>16s} {f(r['n_OO'], 3):>16s} {f(r['bent'], 4):>18s} "
              f"{f(r['hops_per_ps']):>16s} {r['dOO_vs_digital']:10.4f} {r.get('dOO_vs_teacher', np.nan):10.4f}")
    print(f"dOO npu vs digital {table['npu']['dOO_vs_digital']:.4f}; permutation null ({n} vs {len(hd)} blocks): "
          f"median {np.median(null):.4f}, 95 % {np.quantile(null, 0.95):.4f}; share >= npu: {p_value:.3f}")
    if null_old is not None:
        print(f"  older null (digital subsets of {n} blocks vs the rest): median {np.median(null_old):.4f}, "
              f"95 % {np.quantile(null_old, 0.95):.4f}")
    for d in args.long:
        r = per_run[d]
        print(f"{pathlib.Path(d).name}: {r['n_blocks']} blocks, T {f(r['T'])}, n_OO {f(r['n_OO'], 3)}, hops/ps "
              f"{f(r['hops_per_ps'])}")
        print("  T per segment (K): " + " ".join(f"{t:.1f}" for t in T_seg[d])
              + (f"; slope {slope[d]:+.2f} K/segment" if slope[d] is not None else ""))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(
            args=vars(args), table=table, per_run=per_run,
            dOO_null=dict(kind="permutation", median=float(np.median(null)), q95=float(np.quantile(null, 0.95)),
                          p_value=p_value),
            T_segments=T_seg, T_slope_per_segment=slope, hist={k: v.tolist() for k, v in H.items()},
            blocks={k: [{kk: vv for kk, vv in b.items() if kk != "hist"} for b in v] for k, v in B.items()}),
            indent=1))


if __name__ == "__main__":
    main()
