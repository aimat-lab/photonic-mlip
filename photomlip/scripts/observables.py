"""Structure of student MD against the teacher's, per trajectory: does the student's own dynamics stay where the
teacher's would? Low force errors on teacher frames do not guarantee that.
carbon: the share of 2-, 3- and 4-fold carbon (C-C < 1.85 A; sp, sp2, sp3), over the last 20 % of each run (the 300 K
        hold of a melt-quench). The teacher's value is from its own melt-quench at the same density (fast: 5 ps
        quench as in student_md.py; slow: 20 ps).
cluster: over the second half of each run, the share of bent water (H-O-H < 80 deg; the teacher at 300 K has none
        below ~90 deg), the share of frames whose chemistry is not 20 H2O + H3O+ (each H counted to its nearest O),
        and the mean number of O within 3.3 A of an O (a compacted cluster has more).
argyrodite: over the second half of each run, the share of intact PS4 units (P with exactly 4 S within 2.4 A), the
        shortest interatomic distance, the Li diffusion coefficient (slope of the Li mean-squared displacement, from
        the unwrapped positions) against the teacher's at the same temperature (unstrained, ordered cells), and the
        anion (S, Cl) mean-squared displacement (a melting sublattice shows up there).
Usage: python scripts/observables.py --system carbon al/carbon/r00/md/*.extxyz [--json out.json]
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

REF = {"carbon": {"fast": "data/ref_carbon/meltquench_rho*.extxyz", "slow": "data/ref_carbon_slowq/*.extxyz"},
       "cluster": {"T300": "data/ref_cluster/hw21_T300_*.extxyz", "T400": "data/ref_cluster/hw21_T400_*.extxyz"},
       "argyrodite": {"T": "data/ref_argy/argy_n*_T*_strain+0.000_swap0_*.extxyz"}}


def carbon(frames):
    cn = np.concatenate([np.bincount(neighbor_list("i", a, 1.85), minlength=len(a)) for a in frames])
    return dict(sp=float(np.mean(cn <= 2)), sp2=float(np.mean(cn == 3)), sp3=float(np.mean(cn >= 4)))


def cluster(frames):
    bent, defect, noo = [], [], []
    for a in frames:
        p, Z = a.positions, a.numbers
        O, H = np.where(Z == 8)[0], np.where(Z == 1)[0]
        near = np.linalg.norm(p[H][:, None] - p[O][None], axis=2).argmin(1)
        nH = np.bincount(near, minlength=len(O))
        defect.append(not (np.sum(nH == 2) == len(O) - 1 and np.sum(nH == 3) == 1))
        for k, o in enumerate(O):
            hs = H[near == k]
            for x in range(len(hs)):
                for y in range(x + 1, len(hs)):
                    u, v = p[hs[x]] - p[o], p[hs[y]] - p[o]
                    bent.append(u @ v / np.linalg.norm(u) / np.linalg.norm(v) > np.cos(np.radians(80)))
        doo = np.linalg.norm(p[O][:, None] - p[O][None], axis=2)
        noo.append(((doo < 3.3).sum(1) - 1).mean())
    return dict(bent=float(np.mean(bent)), defect=float(np.mean(defect)), n_OO=float(np.mean(noo)))


def argyrodite(frames):
    t = np.array([a.info.get("t_fs", 50.0 * k) for k, a in enumerate(frames)], dtype=float)
    ps4, dmin = [], []
    for a in frames:
        i, j, d = neighbor_list("ijd", a, 2.4)
        P = np.flatnonzero(a.numbers == 15)
        nS = np.bincount(i[(a.numbers[i] == 15) & (a.numbers[j] == 16)], minlength=len(a))[P]
        ps4.append(np.mean(nS == 4))
        dmin.append(neighbor_list("d", a, 3.0).min())
    pos = np.array([a.positions for a in frames])
    Li, an = frames[0].numbers == 3, np.isin(frames[0].numbers, (16, 17))
    msd = ((pos - pos[0]) ** 2).sum(-1)
    msd_Li, msd_an = msd[:, Li].mean(1), msd[:, an].mean(1)
    slope = np.polyfit(t - t[0], msd_Li, 1)[0] if len(t) > 2 else np.nan  # A^2/fs
    return dict(ps4=float(np.mean(ps4)), d_min=float(np.min(dmin)), D_Li=float(slope / 6 * 0.1),  # cm^2/s
                msd_anion=float(msd_an[-1]), ps=float((t[-1] - t[0]) / 1000))


def part(frames, system):
    return frames[int(0.8 * len(frames)):] if system == "carbon" else frames[len(frames) // 2:]


def T_of(name):
    """the (last) _T<n>_ in a file name: student files carry their source's tag first and their own T last"""
    m = re.findall(r"_T(\d+)_", name)
    return float(m[-1]) if m else None


def rho_of(name):
    m = re.search(r"rho(\d\.\d+)", name)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+")
    ap.add_argument("--system", choices=["carbon", "cluster", "argyrodite"], required=True)
    ap.add_argument("--json")
    args = ap.parse_args()
    f_obs = {"carbon": carbon, "cluster": cluster, "argyrodite": argyrodite}[args.system]

    ref = {}
    for kind, pat in REF[args.system].items():
        groups = defaultdict(list)
        for f in sorted(glob.glob(pat)):
            key = rho_of(f) if args.system == "carbon" else T_of(f) if args.system == "argyrodite" else kind
            groups[key].append(f_obs(part(read(f, ":"), args.system)[::5]))
        for key, obs in groups.items():
            ref.setdefault(kind, {})[key] = {k: float(np.mean([o[k] for o in obs])) for k in obs[0]}
    res = {}
    for f in args.frames:
        fr = read(f, ":")
        name = f.split("/")[-1]
        o = f_obs(part(fr, args.system))
        o.update(rho=rho_of(name), T=T_of(name), meltquench="meltquench" in name,
                 blowup=pathlib.Path(f).with_suffix(".blowup").exists())
        if args.system == "carbon":
            r = ref.get("fast", {}).get(o["rho"])
            o["d_sp3_fast"] = o["sp3"] - r["sp3"] if r and (o["meltquench"] or o["T"] == 300) else None
            r = ref.get("slow", {}).get(o["rho"])
            o["d_sp3_slow"] = o["sp3"] - r["sp3"] if r and o["meltquench"] else None
            print(f"{name[:62]:62s} sp {o['sp']:.2f} sp2 {o['sp2']:.2f} sp3 {o['sp3']:.2f}"
                  + (f"  (teacher fast {o['sp3'] - o['d_sp3_fast']:.2f})" if o["d_sp3_fast"] is not None else "")
                  + (" BLOW-UP" if o["blowup"] else ""))
        elif args.system == "argyrodite":
            r = ref.get("T", {}).get(o["T"])
            r = r if r and np.isfinite(r["D_Li"]) else None
            o["D_Li_teacher"] = r["D_Li"] if r else None
            o["dlogD"] = (float(np.log10(max(o["D_Li"], 1e-9) / max(r["D_Li"], 1e-9))) if r else None)
            print(f"{name[:62]:62s} PS4 {o['ps4']:.3f} d_min {o['d_min']:.2f} D_Li {o['D_Li']:.2e}"
                  + (f" (teacher {r['D_Li']:.2e})" if r else "") + f" msd_anion {o['msd_anion']:.2f}"
                  + (" BLOW-UP" if o["blowup"] else ""))
        else:
            print(f"{name[:62]:62s} bent {o['bent']:.3f} chem-defect {o['defect']:.2f} n_OO {o['n_OO']:.2f}"
                  + (" BLOW-UP" if o["blowup"] else ""))
        res[name] = o
    for kind, groups in ref.items():
        for key, o in sorted(groups.items()):
            print(f"teacher {kind} {key}: " + " ".join(f"{k} {v:.3f}" for k, v in o.items()))
    n_blowup = sum(o["blowup"] for o in res.values())
    res_all, res = res, {k: o for k, o in res.items() if not o["blowup"]}  # aggregates over completed runs
    agg = {}
    if args.system == "carbon":
        d = [o["d_sp3_fast"] for o in res.values() if o["meltquench"] and o["d_sp3_fast"] is not None]
        ds = [o["d_sp3_slow"] for o in res.values() if o["meltquench"] and o["d_sp3_slow"] is not None]
        agg = dict(n_meltquench=len(d), sp3_mae_vs_fast=float(np.mean(np.abs(d))) if d else None,
                   sp3_bias_vs_fast=float(np.mean(d)) if d else None,
                   sp3_mae_vs_slow=float(np.mean(np.abs(ds))) if ds else None)
    elif args.system == "argyrodite":
        dl = [o["dlogD"] for o in res.values() if o["dlogD"] is not None]
        agg = dict(n_runs=len(res), ps4_min=float(min(o["ps4"] for o in res.values())) if res else None,
                   runs_ps4_broken=int(sum(o["ps4"] < 0.99 for o in res.values())),
                   d_min=float(min(o["d_min"] for o in res.values())) if res else None,
                   msd_anion_max=float(max(o["msd_anion"] for o in res.values())) if res else None,
                   logD_mae_vs_teacher=float(np.mean(np.abs(dl))) if dl else None,
                   logD_bias_vs_teacher=float(np.mean(dl)) if dl else None)
    else:
        b = [o["bent"] for o in res.values()]
        n300 = [o["n_OO"] for o in res.values() if o["T"] == 300]
        agg = dict(bent_mean=float(np.mean(b)), runs_with_bent=int(sum(x > 0.01 for x in b)), n_runs=len(b),
                   defect_mean=float(np.mean([o["defect"] for o in res.values()])),
                   n_OO_T300=float(np.mean(n300)) if n300 else None,
                   n_OO_T300_teacher=ref.get("T300", {}).get("T300", {}).get("n_OO"))
    agg["n_blowup"] = n_blowup
    print("aggregate:", json.dumps(agg))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(runs=res_all, teacher={k: {str(kk): vv for kk, vv in v.items()} for k, v in ref.items()},
                           aggregate=agg), fh, indent=1)


if __name__ == "__main__":
    main()
