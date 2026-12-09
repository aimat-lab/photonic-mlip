"""Statistics of H+(H2O)21 MD runs (scripts/npu_md.py output directories), grouped by backend, against the digital
student and the teacher: kinetic temperature, O-O pair-distance distribution, O-O coordination, bent water, chemistry
and the proton hop rate. Used for the precision-tolerance experiment (runs with photomlip.inject errors at several
levels) and for the NPU runs.
- O-O distribution: histogram of all O-O distances (0-8 A, 0.05 A bins) per frame, averaged; its distance to the
  reference is half the L1 difference of the normalized histograms (0 = identical, 1 = disjoint).
- Proton hops: the hydronium is the O with three nearest H; a hop is a change of that O that then persists for
  --persist frames (filters the Eigen-Zundel rattling).
The first --equil ps of each run are skipped. Usage:
  python scripts/precision_analysis.py runs/precision/* --teacher 'data/ref_cluster/hw21_T300_s1[012]_*.extxyz' \
      --json results/precision.json
"""

import argparse
import glob
import json
import pathlib
import re
from collections import defaultdict

import numpy as np
from ase.io import read

BINS = np.arange(0.0, 8.0001, 0.05)


def hydronium(a):
    p, Z = a.positions, a.numbers
    O, H = np.flatnonzero(Z == 8), np.flatnonzero(Z == 1)
    near = np.linalg.norm(p[H][:, None] - p[O][None], axis=2).argmin(1)
    nH = np.bincount(near, minlength=len(O))
    three = np.flatnonzero(nH == 3)
    return int(O[three[0]]) if len(three) == 1 else -1, nH


def frame_stats(frames):
    hist = np.zeros(len(BINS) - 1)
    bent, defect, noo, hyd = [], [], [], []
    for a in frames:
        p, Z = a.positions, a.numbers
        O, H = np.flatnonzero(Z == 8), np.flatnonzero(Z == 1)
        d = np.linalg.norm(p[O][:, None] - p[O][None], axis=2)
        iu = np.triu_indices(len(O), 1)
        hist += np.histogram(d[iu], BINS)[0]
        noo.append(((d < 3.3).sum(1) - 1).mean())
        h, nH = hydronium(a)
        hyd.append(h)
        defect.append(not (np.sum(nH == 2) == len(O) - 1 and np.sum(nH == 3) == 1))
        near = np.linalg.norm(p[H][:, None] - p[O][None], axis=2).argmin(1)
        for k, o in enumerate(O):
            hs = H[near == k]
            for x in range(len(hs)):
                for y in range(x + 1, len(hs)):
                    u, v = p[hs[x]] - p[o], p[hs[y]] - p[o]
                    bent.append(u @ v / np.linalg.norm(u) / np.linalg.norm(v) > np.cos(np.radians(80)))
    return hist / max(hist.sum(), 1), dict(bent=float(np.mean(bent)), defect=float(np.mean(defect)),
                                           n_OO=float(np.mean(noo))), np.array(hyd)


def hops(hyd, persist):
    """Number of persistent changes of the hydronium oxygen."""
    n, cur = 0, None
    for k in range(len(hyd) - persist + 1):
        h = hyd[k]
        if h < 0 or np.any(hyd[k:k + persist] != h):
            continue
        if cur is not None and h != cur:
            n += 1
        cur = h
    return n


def analyse_run(d, equil_ps, persist):
    d = pathlib.Path(d)
    meta = json.loads((d / "meta.json").read_text())
    summ = json.loads((d / "summary.json").read_text())
    args = meta.get("args", {})
    dt, stride = args.get("dt", 0.5), args.get("stride", 20)
    frames = read(d / "traj.extxyz", ":") if (d / "traj.extxyz").exists() else []
    k0 = int(equil_ps * 1000 / (dt * stride))
    frames = frames[k0:]
    st = np.load(d / "steps.npz")
    Tk = st["T_kin"][int(equil_ps * 1000 / dt):]
    out = dict(run=d.name, backend=meta.get("backend", args.get("backend")), status=summ["status"],
               ps=summ["ps"], T_mean=float(Tk.mean()) if len(Tk) else None, T_std=float(Tk.std()) if len(Tk) else None,
               ms_per_step=summ.get("ms_per_step_median"))
    if frames:
        hist, obs, hyd = frame_stats(frames)
        t_ps = len(frames) * dt * stride / 1000
        out.update(obs, hops_per_ps=hops(hyd, persist) / t_ps, analysed_ps=t_ps)
        return out, hist
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--teacher", nargs="*", default=[])
    ap.add_argument("--equil", type=float, default=2.0, help="ps skipped at the start of each run")
    ap.add_argument("--persist", type=int, default=5, help="frames a new hydronium must persist to count as a hop")
    ap.add_argument("--json")
    args = ap.parse_args()

    groups, hists = defaultdict(list), defaultdict(list)
    for d in args.runs:
        if not (pathlib.Path(d) / "summary.json").exists():
            continue
        r, h = analyse_run(d, args.equil, args.persist)
        groups[r["backend"]].append(r)
        if h is not None:
            hists[r["backend"]].append(h)
    ref = {}
    if args.teacher:
        frames = [a for f in sorted(p for pat in args.teacher for p in glob.glob(pat)) for a in read(f, "::1")]
        # teacher files: 10 fs per frame (dt 0.5 fs, stride 20); skip the first 2 ps of each file is not needed (equilibrated)
        h, obs, hyd = frame_stats(frames[::2])
        n_hop = sum(hops(np.array(frame_stats(read(f, ":"))[2]), args.persist)
                    for f in sorted(p for pat in args.teacher for p in glob.glob(pat)))
        t_ps = len(frames) * 0.01
        T = [a.info.get("T_kin") for a in frames if a.info.get("T_kin") is not None]
        ref["teacher"] = dict(hist=h, **obs, hops_per_ps=n_hop / t_ps, T_mean=float(np.mean(T)) if T else None)
    if "digital" in hists:
        ref["digital"] = dict(hist=np.mean(hists["digital"], axis=0))

    def level(name):
        m = re.match(r"inject:(\w+):([\d.e-]+)", str(name))
        return (m.group(1), float(m.group(2))) if m else (str(name), 0.0)

    table = {}
    print(f"{'backend':26s} {'runs':>4s} {'blow':>4s} {'T (K)':>12s} {'n_OO':>11s} {'bent':>7s} {'hops/ps':>11s} "
          f"{'dOO vs dig':>10s} {'dOO vs tea':>10s}")
    for name in sorted(groups, key=level):
        rs = groups[name]
        ok = [r for r in rs if "n_OO" in r]
        row = dict(n=len(rs), blowups=sum(r["status"].startswith("blow") for r in rs))
        for k in ("T_mean", "n_OO", "bent", "defect", "hops_per_ps"):
            v = [r[k] for r in ok if r.get(k) is not None]
            row[k] = (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v))) if len(v) > 1 else 0.0) if v else None
        if hists.get(name):
            h = np.mean(hists[name], axis=0)
            for rk in ("digital", "teacher"):
                if rk in ref:
                    row[f"dOO_vs_{rk}"] = float(0.5 * np.abs(h - ref[rk]["hist"]).sum())
        table[name] = row
        f = lambda v: f"{v[0]:6.2f}±{v[1]:4.2f}" if v else "    n/a    "  # noqa: E731
        print(f"{str(name):26s} {row['n']:4d} {row['blowups']:4d} {f(row['T_mean']):>12s} {f(row['n_OO']):>11s} "
              f"{row['bent'][0] if row['bent'] else float('nan'):7.4f} {f(row['hops_per_ps']):>11s} "
              f"{row.get('dOO_vs_digital', float('nan')):10.4f} {row.get('dOO_vs_teacher', float('nan')):10.4f}")
    if "teacher" in ref:
        t = ref["teacher"]
        print(f"teacher: n_OO {t['n_OO']:.2f}, bent {t['bent']:.4f}, hops/ps {t['hops_per_ps']:.2f}, T {t['T_mean']}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(
            groups={k: v for k, v in groups.items()}, table=table,
            reference={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                       for k, v in ref.items()}, bins=BINS.tolist()), indent=1, default=str))


if __name__ == "__main__":
    main()
