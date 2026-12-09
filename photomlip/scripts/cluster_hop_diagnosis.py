"""Why does the cluster student hop protons faster than its teacher? H+(H2O)21 at 300 K, BAOAB.

1. Sampled sharing coordinate: for the hydronium (the O with three nearest H), delta = d(O_b-H) - d(O_h-H) of its most
   shared proton (O_b the nearest other O); free energy F(delta) = -kT ln P(delta) from teacher MD and student MD on the
   CPU, after --equil ps. The 'sharing free energy' is F(delta < 0.1 A) - F(minimum).
2. Static: the student evaluated on teacher MD frames (every --every-th frame after --equil ps). Energy error
   E_student - E_teacher (offset removed) and force errors, binned by delta of the frame: does the student lower the
   Zundel-like (shared) configurations relative to the Eigen-like ones?
Usage: python scripts/cluster_hop_diagnosis.py --teacher 'data/ref_cluster_baoab/*.extxyz' \
           --student 2L=runs/precision_H_2L_pcp0_baoab/md/digital_s* --student 1L=runs/precision_H_1L_raw_baoab/md/digital_s* \
           --model 2L=npu_inputs/cluster_2L_pcp0.pt --model 1L=npu_inputs/cluster_1L_raw.pt --json results/mlip/hop_diagnosis.json
"""

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
from ase.io import read

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from npu_static import digital  # noqa: E402

KT = 8.617333e-5 * 300.0  # eV
BINS = np.arange(0.0, 1.2001, 0.05)


def delta_min(a):
    """sharing coordinate of the hydronium's most shared proton (nan if no unique hydronium) and that proton's index"""
    p, Z = a.positions, a.numbers
    O, H = np.flatnonzero(Z == 8), np.flatnonzero(Z == 1)
    dOH = np.linalg.norm(p[H][:, None] - p[O][None], axis=2)
    near = dOH.argmin(1)
    three = np.flatnonzero(np.bincount(near, minlength=len(O)) == 3)
    if len(three) != 1:
        return np.nan, -1
    k = three[0]
    best = (np.inf, -1)
    for h in np.flatnonzero(near == k):
        d = dOH[h].copy()
        dh = d[k]
        d[k] = np.inf
        best = min(best, (d.min() - dh, H[h]))
    return best


def free_energy(deltas):
    deltas = deltas[np.isfinite(deltas)]
    P = np.histogram(deltas, BINS, density=True)[0]
    with np.errstate(divide="ignore"):
        F = -KT * np.log(P)
    F -= np.nanmin(F[np.isfinite(F)])
    shared = float(-KT * np.log(np.mean(deltas < 0.1) / np.max(np.histogram(deltas, BINS)[0] / len(deltas))))
    return F, float(np.mean(deltas < 0.1)), shared


def md_frames(d, equil):
    fr = read(pathlib.Path(d) / "traj.extxyz", ":")
    m = json.loads((pathlib.Path(d) / "meta.json").read_text())
    a = m.get("args", m)
    return [x for x in fr if x.info["step"] * a["dt"] / 1000 >= equil]


def teacher_frames(f, equil):
    return [x for x in read(f, ":") if x.info.get("t_fs", 0.0) / 1000 >= equil]


def block_err(x, nb=8):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = np.array_split(x, nb)
    return float(np.std([v.mean() for v in b], ddof=1) / np.sqrt(nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", action="append", default=[], help="label=glob of CPU run dirs")
    ap.add_argument("--model", action="append", default=[], help="label=model path")
    ap.add_argument("--equil", type=float, default=2.0)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--json")
    args = ap.parse_args()
    out = dict(args=vars(args), bins=BINS.tolist(), md={}, static={})

    tfiles = sorted(glob.glob(args.teacher))
    tfr = [teacher_frames(f, args.equil) for f in tfiles]
    groups = {"teacher": [delta_min(a)[0] for run in tfr for a in run]}
    for s in args.student:
        lab, pat = s.split("=", 1)
        groups[lab] = [delta_min(a)[0] for d in sorted(glob.glob(pat)) for a in md_frames(d, args.equil)]
    for lab, dl in groups.items():
        dl = np.array(dl)
        F, zundel, shared = free_energy(dl)
        out["md"][lab] = dict(n_frames=int(np.isfinite(dl).sum()), F_eV=[None if not np.isfinite(v) else float(v) for v in F],
                              zundel_fraction=zundel, zundel_fraction_se=block_err(dl < 0.1),
                              mean_delta=float(np.nanmean(dl)), sharing_free_energy_meV=1e3 * shared)
        print(f"{lab:8s} frames {out['md'][lab]['n_frames']:6d}  Zundel fraction {zundel:.3f} ± {block_err(dl < 0.1):.3f}  "
              f"mean delta {np.nanmean(dl):.3f} A  sharing free energy {1e3 * shared:.0f} meV")

    sub = [a for run in tfr for a in run[::args.every]]
    dsub = np.array([delta_min(a) for a in sub], dtype=object)
    dl = np.array([d[0] for d in dsub], float)
    hidx = np.array([d[1] for d in dsub], int)
    E_t = np.array([a.info["E_teacher"] for a in sub])
    F_t = np.array([a.arrays["F_teacher"] for a in sub])
    from photomlip.models import Potential
    for s in args.model:
        lab, path = s.split("=", 1)
        model = Potential.load(path)[0].eval()
        E_s, F_s = digital(model, sub, 32)
        dE = E_s - E_t
        dE -= dE.mean()
        dF = F_s - F_t
        rows = []
        edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.2]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (dl >= lo) & (dl < hi)
            if m.sum() < 5:
                continue
            fH = np.array([dF[i, hidx[i]] for i in np.flatnonzero(m)])
            rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), dE_meV=1e3 * float(dE[m].mean()),
                             dE_se_meV=1e3 * float(dE[m].std(ddof=1) / np.sqrt(m.sum())),
                             F_rms_meV=1e3 * float(np.sqrt(np.mean(dF[m] ** 2))),
                             F_shared_H_rms_meV=1e3 * float(np.sqrt(np.mean(fH ** 2)))))
        out["static"][lab] = dict(n_frames=len(sub), F_rms_meV=1e3 * float(np.sqrt(np.mean(dF ** 2))),
                                  E_centred_rms_meV=1e3 * float(dE.std()), bins=rows)
        print(f"== {lab}: {len(sub)} teacher frames, F rms {out['static'][lab]['F_rms_meV']:.1f} meV/A, "
              f"E centred rms {1e3 * dE.std():.1f} meV (whole cluster)")
        for r in rows:
            print(f"   delta {r['lo']:.1f}-{r['hi']:.1f} A  n {r['n']:4d}  dE {r['dE_meV']:+6.1f} ± {r['dE_se_meV']:.1f} meV  "
                  f"F rms {r['F_rms_meV']:.0f}  shared H {r['F_shared_H_rms_meV']:.0f} meV/A")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
