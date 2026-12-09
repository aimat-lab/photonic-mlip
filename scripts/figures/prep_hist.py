"""Distance histograms for Figs. 2 and 4, with the binning and equilibration of the analysis scripts
(scripts/precision_analysis.py: O-O, 0.05 A bins, 2 ps skipped; scripts/precision_analysis_argy.py: Li-S, minimum
image, 0.05 A bins, 5 ps skipped, every 2nd frame).
- per run, for the shaded standard errors: CPU reference and teacher of the cluster and of the argyrodite (600, 900 K)
- the argyrodite processor runs (full matrix offload, BAOAB), both runs per temperature pooled
Inputs: the trajectories in raw/ (NPS and gpu_cluster snapshots, cluster CPU reference of the adopted student hop1_s3 in
raw/gpu_cluster_20261120) and photomlip/ (cluster teacher, from gpu_cluster).
Output: data/hist_runs.json, data/argy_npu_rdf_T{600,900}.json."""

import glob
import json
import sys

import numpy as np
from ase.io import read

from common import DATA, PM, RAW

sys.path.insert(0, str(PM / "scripts"))
from precision_analysis import BINS, frame_stats  # noqa: E402
from precision_analysis_argy import rdf_LiS  # noqa: E402

KC, NM = RAW / "gpu_cluster_20261115", RAW / "photonic_20261115" / "results" / "mlip"


def md_frames(d, equil):
    a = json.loads((d / "meta.json").read_text()).get("args", {})
    dt, stride = a.get("dt", 1.0), a.get("stride", 50)
    return read(d / "traj.extxyz", ":")[int(equil * 1000 / (dt * stride)):]


def teacher_frames(f, equil):
    return [x for x in read(f, ":") if x.info["t_fs"] / 1000 >= equil]


out = {}
# cluster O-O
h = lambda fr: (frame_stats(fr)[0] / max(frame_stats(fr)[0].sum(), 1)).tolist()
cpu = [h(md_frames(__import__("pathlib").Path(d), 2.0)) for d in sorted(glob.glob(str(RAW / "gpu_cluster_20261120" / "runs" / "precision_H_2L_hop1_baoab" / "md" / "digital_s*")))]
tea = [h(teacher_frames(f, 2.0)) for f in sorted(glob.glob(str(PM / "data" / "ref_cluster_baoab" / "hw21_T300_*.extxyz")))]
out["OO"] = dict(bins=BINS.tolist(), cpu=cpu, teacher=tea)
# argyrodite Li-S
for T in (600, 900):
    cpu = []
    for d in sorted(glob.glob(str(KC / "runs" / "argy_md_check_baoab" / f"cos2L_K512_ep300_T{T}" / "digital_s*"))):
        hh, bins = rdf_LiS(md_frames(__import__("pathlib").Path(d), 5.0)[::2])
        cpu.append(hh.tolist())
    tea = []
    for f in sorted(glob.glob(str(KC / "data" / "ref_argy_diff_baoab" / f"argy_n52_T{T}_*.extxyz"))):
        hh, bins = rdf_LiS(teacher_frames(f, 5.0)[::2])
        tea.append(hh.tolist())
    out[f"LiS{T}"] = dict(bins=bins.tolist(), cpu=cpu, teacher=tea)
    runs = [NM / f"argy_final_npu_H_T{T}_baoab", NM / f"argy_final_npu_H_T{T}_baoab_s2"]
    fr = sum((md_frames(d, 5.0)[::2] for d in runs), [])
    hh, bins = rdf_LiS(fr)
    (DATA / f"argy_npu_rdf_T{T}.json").write_text(json.dumps(dict(runs=[d.name for d in runs], frames=len(fr),
                                                                   hist=hh.tolist(), bins=bins.tolist())))
    print(T, "processor frames", len(fr), "CPU runs", len(cpu), "teacher runs", len(tea))
(DATA / "hist_runs.json").write_text(json.dumps(out))
print("O-O CPU runs", len(out["OO"]["cpu"]), "teacher runs", len(out["OO"]["teacher"]))
