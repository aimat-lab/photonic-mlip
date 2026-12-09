"""Statistics of argyrodite (Li6PS5Cl) MD runs (scripts/npu_md.py output directories), grouped by backend, against the
digital student and the teacher: the counterpart of scripts/precision_analysis.py for the precision-tolerance
experiment and the NPU runs of the argyrodite.
- Kinetic temperature (per step, after --equil ps).
- Li diffusion coefficient: mean-squared displacement of the Li (centre-of-mass drift removed), averaged over time
  origins every --origin-ps, slope of a straight line through MSD(tau) for tau from --fit-from ps to half the run;
  D = slope / 6, in cm^2/s.
- Li-S pair-distance distribution (minimum image, 1.5 A to half the cell edge, 0.05 A bins), normalized; its distance
  to the reference is half the L1 difference (0 = identical, 1 = disjoint). The digital runs' seed-to-seed value (one
  digital run against the mean of the others) is the noise floor.
- Structure: fraction of intact PS4 (P with four S within 2.4 A), closest contact, anion MSD (melting check).
Teacher runs (scripts/sample_argyrodite.py output, frames with t_fs and T_kin) are analysed the same way.
Usage: python scripts/precision_analysis_argy.py runs/precision_argy/md/* \
           --teacher 'data/ref_argy_diff/argy_n52_T600_*.extxyz' --json runs/precision_argy/analysis.json
"""

import argparse
import glob
import json
import pathlib
import re
from collections import defaultdict

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list


def rdf_LiS(frames):
    a0 = frames[0]
    rmax = 0.5 * min(np.linalg.norm(a0.cell, axis=1))
    bins = np.arange(1.5, rmax + 1e-9, 0.05)
    h = np.zeros(len(bins) - 1)
    Li, S = a0.numbers == 3, a0.numbers == 16
    for a in frames:
        i, j, d = neighbor_list("ijd", a, rmax)
        sel = Li[i] & S[j]
        h += np.histogram(d[sel], bins)[0]
    return h / max(h.sum(), 1), bins


def structure(frames):
    ps4, dmin = [], []
    for a in frames:
        i, j, d = neighbor_list("ijd", a, 2.4)
        P = np.flatnonzero(a.numbers == 15)
        nS = np.bincount(i[(a.numbers[i] == 15) & (a.numbers[j] == 16)], minlength=len(a))[P]
        ps4.append(np.mean(nS == 4))
        dmin.append(neighbor_list("d", a, 3.0).min())
    return float(np.mean(ps4)), float(np.min(dmin))


def diffusion(pos, numbers, masses, dt_ps, origin_ps, fit_from_ps):
    """D_Li (cm^2/s) from unwrapped positions (frames, atoms, 3), and the anion MSD at the end (A^2)."""
    com = (pos * masses[None, :, None]).sum(1) / masses.sum()
    pos = pos - com[:, None, :]
    n = len(pos)
    lags = np.arange(1, n // 2)
    step = max(1, int(round(origin_ps / dt_ps)))
    Li = numbers == 3
    msd = []
    for lag in lags:
        o = np.arange(0, n - lag, step)
        msd.append(np.mean(((pos[o + lag][:, Li] - pos[o][:, Li]) ** 2).sum(-1)))
    msd = np.array(msd)
    tau = lags * dt_ps
    sel = tau >= fit_from_ps
    if sel.sum() < 3:
        return np.nan, np.nan
    slope = np.polyfit(tau[sel], msd[sel], 1)[0]  # A^2/ps
    an = np.isin(numbers, (16, 17))
    msd_an = float(((pos[-1] - pos[0])[an] ** 2).sum(-1).mean())
    return float(slope / 6 * 1e-4), msd_an  # A^2/ps -> cm^2/s


def analyse_frames(frames, dt_ps, args):
    pos = np.array([a.positions for a in frames])
    D, msd_an = diffusion(pos, frames[0].numbers, frames[0].get_masses(), dt_ps, args.origin_ps, args.fit_from)
    h, bins = rdf_LiS(frames[::args.rdf_every])
    ps4, dmin = structure(frames[::args.rdf_every])
    return dict(D_Li=D, msd_anion=msd_an, ps4=ps4, d_min=dmin, analysed_ps=len(frames) * dt_ps), h, bins


def analyse_run(d, args):
    d = pathlib.Path(d)
    meta = json.loads((d / "meta.json").read_text())
    summ = json.loads((d / "summary.json").read_text())
    a = meta.get("args", {})
    dt, stride = a.get("dt", 1.0), a.get("stride", 50)
    frames = read(d / "traj.extxyz", ":") if (d / "traj.extxyz").exists() else []
    frames = frames[int(args.equil * 1000 / (dt * stride)):]
    st = np.load(d / "steps.npz")
    Tk = st["T_kin"][int(args.equil * 1000 / dt):]
    backend = meta.get("backend", a.get("backend"))
    if backend == "qant":  # NPU runs by placement: P/P^T on the NPU (H) or on the host (A)
        backend = "npu_H" if a.get("proj") == "backend" else "npu_A"
    out = dict(run=d.name, backend=backend, status=summ["status"], ps=summ["ps"],
               T_mean=float(Tk.mean()) if len(Tk) else None, ms_per_step=summ.get("ms_per_step_median"))
    if len(frames) > 10 and not summ["status"].startswith("blow"):
        obs, h, bins = analyse_frames(frames, dt * stride / 1000, args)
        out.update(obs)
        return out, h, bins
    return out, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--teacher", nargs="*", default=[])
    ap.add_argument("--equil", type=float, default=5.0, help="ps skipped at the start of each run")
    ap.add_argument("--origin-ps", type=float, default=1.0)
    ap.add_argument("--fit-from", type=float, default=2.0, help="ps: start of the MSD fit")
    ap.add_argument("--rdf-every", type=int, default=2, help="every n-th frame for the RDF and structure")
    ap.add_argument("--ref-group", default="digital",
                    help="backend group used as the reference (e.g. flashmd); it is listed as 'digital' in the table")
    ap.add_argument("--json")
    args = ap.parse_args()

    groups, hists, bins = defaultdict(list), defaultdict(list), None
    for d in args.runs:
        if not (pathlib.Path(d) / "summary.json").exists():
            continue
        r, h, b = analyse_run(d, args)
        groups[r["backend"]].append(r)
        if h is not None:
            hists[r["backend"]].append(h)
            bins = b
    if args.ref_group != "digital" and args.ref_group in groups:
        groups["digital"] = groups.pop(args.ref_group)
        if args.ref_group in hists:
            hists["digital"] = hists.pop(args.ref_group)
        print(f"reference group: {args.ref_group} (listed as 'digital')")
    ref = {}
    tfiles = sorted(p for pat in args.teacher for p in glob.glob(pat))
    if tfiles:
        rows, hs = [], []
        for f in tfiles:
            fr = read(f, ":")
            t = np.array([x.info["t_fs"] for x in fr]) / 1000
            fr = [x for x, tt in zip(fr, t) if tt >= args.equil]
            obs, h, bins = analyse_frames(fr, (t[1] - t[0]), args)
            obs["T_mean"] = float(np.mean([x.info["T_kin"] for x in fr]))
            rows.append(dict(run=pathlib.Path(f).name, **obs))
            hs.append(h)
        groups["teacher"] = rows
        hists["teacher"] = hs
        ref["teacher"] = dict(hist=np.mean(hs, axis=0))
    if "digital" in hists:
        ref["digital"] = dict(hist=np.mean(hists["digital"], axis=0))
        hd = hists["digital"]
        if len(hd) > 2:  # seed-to-seed floor: one run against the mean of the others
            ref["digital"]["dRDF_one_vs_rest"] = [
                float(0.5 * np.abs(hd[k] - np.mean([x for i, x in enumerate(hd) if i != k], axis=0)).sum())
                for k in range(len(hd))]

    def level(name):
        m = re.match(r"inject:(\w+):([\d.e-]+)", str(name))
        return (m.group(1), float(m.group(2))) if m else (str(name), 0.0)

    table = {}
    print(f"{'backend':26s} {'runs':>4s} {'blow':>4s} {'T (K)':>13s} {'D_Li (1e-5 cm2/s)':>18s} {'PS4':>6s} "
          f"{'dRDF vs dig':>11s} {'dRDF vs tea':>11s}")
    for name in sorted(groups, key=level):
        rs = groups[name]
        ok = [r for r in rs if "D_Li" in r]
        row = dict(n=len(rs), blowups=sum(str(r.get("status", "")).startswith("blow") for r in rs))
        for k in ("T_mean", "D_Li", "ps4", "d_min", "msd_anion"):
            v = [r[k] for r in ok if r.get(k) is not None and np.isfinite(r[k])]
            row[k] = (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0) if v else None
        if hists.get(name):
            h = np.mean(hists[name], axis=0)
            for rk in ("digital", "teacher"):
                if rk in ref:
                    row[f"dRDF_vs_{rk}"] = float(0.5 * np.abs(h - ref[rk]["hist"]).sum())
            # per-run distance to the digital mean (for the noise comparison)
            if "digital" in ref:
                row["dRDF_runs_vs_digital"] = [float(0.5 * np.abs(x - ref["digital"]["hist"]).sum())
                                               for x in hists[name]]
        table[name] = row
        f = lambda v, s=1.0, p=2: f"{v[0] * s:6.{p}f}±{v[1] * s:5.{p}f}" if v else "     n/a     "  # noqa: E731
        print(f"{str(name):26s} {row['n']:4d} {row['blowups']:4d} {f(row['T_mean'], 1, 1):>13s} "
              f"{f(row['D_Li'], 1e5):>18s} {row['ps4'][0] if row['ps4'] else float('nan'):6.3f} "
              f"{row.get('dRDF_vs_digital', float('nan')):11.4f} {row.get('dRDF_vs_teacher', float('nan')):11.4f}")
    if "digital" in ref and "dRDF_one_vs_rest" in ref["digital"]:
        v = ref["digital"]["dRDF_one_vs_rest"]
        print(f"digital seed-to-seed dRDF (one run vs the rest): mean {np.mean(v):.4f}, max {np.max(v):.4f}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(
            groups={k: v for k, v in groups.items()}, table=table,
            reference={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
                       for k, v in ref.items()}, bins=None if bins is None else bins.tolist()), indent=1, default=str))


if __name__ == "__main__":
    main()
