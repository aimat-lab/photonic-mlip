"""Every number quoted in the manuscript and the Supplementary Information, extracted from the raw outputs.

Writes
  paper/numbers/numbers.json     key -> value, printed text, source (file and field)
  paper/manuscript/numbers.tex   \\defval{key}{text} for each key; main.tex and si.tex print them with \\val{key}
  paper/numbers/SOURCES.md       the same as a table, for reading
Run:  ../../photomlip/.venv/bin/python make_numbers.py   (from paper/numbers)

Raw data (published: the paper_bundle of the Zenodo record; raw hardware characterisation only with the manufacturer's consent):
  raw/photonic_20261115/results          complete copy of ~/photonic_MLIP/results on the Q.ANT NPS (all processor runs and
                                    benchmarks), downloaded 2026-11-15
  raw/gpu_cluster_20261115                gpu_cluster ~/photonic_MLIP/photomlip: all outputs except trajectories and model files
                                    (runs/**/{analysis,summary,meta}.json, static summaries, logs), plus the argyrodite
                                    BAOAB trajectories (CPU reference and teacher)
  raw/workstation_20261115                outputs produced on the workstation (emulator benchmarks)
  raw/hpc_20261115              hpc: density-functional check of the reaction teacher (runs/perop_dft), the
                                    active-learning round summaries (al/*/r*/*.json) and a listing of their labels
  photomlip/runs, photomlip/results local working copies (reaction umbrella runs on the CPU, teacher data)
Analysis outputs (analysis.json, pooled_*.json, windows_*.json, pmf_*.json) are written by the scripts in
photomlip/scripts from the trajectories; the source field names the file and the key.
"""

import collections
import glob
import json
import math
import os
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# PHOTOMLIP_DATA: root of the input files (default: the project root; for the published data, the unpacked paper_bundle
# of the Zenodo record). PHOTOMLIP_OUT: directory for numbers.json, numbers.tex and SOURCES.md (default: here, and
# numbers.tex in ../manuscript).
ROOT = pathlib.Path(os.environ.get("PHOTOMLIP_DATA", HERE.parents[1])).resolve()
OUTDIR = pathlib.Path(os.environ["PHOTOMLIP_OUT"]) if "PHOTOMLIP_OUT" in os.environ else None
RAW = ROOT / "raw"
NPS = RAW / "photonic_20261115" / "results"
M2 = NPS / "m2"
NM = NPS / "mlip"
KC = RAW / "gpu_cluster_20261115"
LOC = RAW / "workstation_20261115"
H2 = RAW / "hpc_20261115"
NM2 = RAW / "photonic_20261117" / "results" / "mlip"  # queues 11 and 12: static sessions, MD and NVE runs of the adopted cluster student
NM3 = RAW / "photonic_20261123" / "results" / "mlip"  # queue 13: umbrella runs of the reaction with seeds 2-5 (seed 0 in NM)
LOC2 = RAW / "workstation_20261117"  # emulated static errors of the cluster students
KC2 = RAW / "gpu_cluster_20261120"  # adopted cluster student: training, hop round, CPU reference, tolerance sweep, NPU analysis
# driver 2.4.3 (2026-12-08): the MD runs and the error characterization used driver 2.4.0, whose calls took longer (two
# fixed waits per call) but gave the same errors (drv.* keys). All times of the paper (calls, MD steps, energy, cost-model
# markers) are from driver 2.4.3: benchmarks in m2, short MD runs and static sessions with the settings of the paper runs
# in mlip/driver243 (photomlip/driver_check*_20261208.sh, npubench/scripts/compare_driver243.py).
N243 = RAW / "photonic_20261208" / "results"
M243 = N243 / "m2"
NM243 = N243 / "mlip" / "driver243"
FM_TARGET = 2  # K, the temperature shift the FlashMD requirements are stated for (Supplementary Note 6)
PM = ROOT / "photomlip"
FIGDATA = ROOT / "paper" / "figures" / "data"
CL_STUDENT = "hop1_s3"  # the cluster student of the paper (gpu_cluster runs/<name>), adopted 2026-11-17
CL_PREV = "imp2_cluster_pcp0"  # the earlier cluster student (first committee round only), Supplementary Note 2


def kc(*p):
    """gpu_cluster file from the newer snapshot if it holds it, else from the snapshot of 2026-11-15"""
    f = KC2.joinpath(*p)
    return f if f.exists() else KC.joinpath(*p)

V = {}


def rel(p):
    p = pathlib.Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def put(key, value, fmt="{:.1f}", src="", note=""):
    """store one number; fmt formats it for the text (str for ready-made text)"""
    if key in V:
        raise KeyError(f"duplicate key {key}")
    if isinstance(fmt, str) and "{" in fmt:
        text = fmt.format(value) if value is not None else "n/a"
    else:
        text = str(fmt) if fmt is not None else str(value)
    text = text.replace("-", "−") if isinstance(value, (int, float)) and value < 0 else text
    V[key] = dict(value=None if value is None else (float(value) if isinstance(value, (int, float, np.floating)) else value),
                  text=text, source=src, note=note)


WORDS = "zero one two three four five six seven eight nine".split()


def word(key, n, src):
    """small integer spelled out (Nature style for one to nine)"""
    put(key, int(n), WORDS[int(n)] if 0 <= int(n) < 10 else f"{int(n)}", src)


def unsourced(key, text, note):
    """a number in the text for which no raw output was found; printed in red by LaTeX"""
    V[key] = dict(value=None, text=text, source="UNSOURCED", note=note)


def bf16(a):
    a = np.asarray(a, np.float32).copy()
    b = a.view(np.uint32)
    b += 0x7FFF + ((b >> 16) & 1)
    b &= 0xFFFF0000
    return a.astype(np.float64)


# ====================================================================================================== hardware
def hardware():
    b1d = M2 / "b1_linear_qant_20261030_133453"
    b1 = load(b1d / "summary.json")
    sizes = [k for k in b1 if k.startswith("a_N")]
    tot = [b1[k]["total_rel_std"] * 100 for k in sizes]
    sysr = [b1[k]["sys"] / b1[k]["ref_std"] * 100 for k in sizes]
    rnd = [b1[k]["noise"] / b1[k]["ref_std"] * 100 for k in sizes]
    s = rel(b1d / "summary.json")
    put("hw.err.tot.lo", min(tot), "{:.2f}", f"{s}: min over a_N*_K* of total_rel_std")
    put("hw.err.tot.hi", max(tot), "{:.2f}", f"{s}: max over a_N*_K* of total_rel_std")
    put("hw.err.sys.lo", min(sysr), "{:.2f}", f"{s}: min of sys/ref_std")
    put("hw.err.sys.hi", max(sysr), "{:.2f}", f"{s}: max of sys/ref_std")
    put("hw.err.rnd.lo", min(rnd), "{:.2f}", f"{s}: min of noise/ref_std")
    put("hw.err.rnd.hi", max(rnd), "{:.2f}", f"{s}: max of noise/ref_std")
    k0 = "a_N256_K256"
    put("hw.err.tot", b1[k0]["total_rel_std"] * 100, "{:.0f}", f"{s}: {k0}.total_rel_std")
    put("hw.err.sys", b1[k0]["sys"] / b1[k0]["ref_std"] * 100, "{:.1f}", f"{s}: {k0}.sys/ref_std")
    put("hw.err.rnd", b1[k0]["noise"] / b1[k0]["ref_std"] * 100, "{:.1f}", f"{s}: {k0}.noise/ref_std")
    put("hw.bits", np.mean([b1[k]["bits_vs_std"] for k in sizes]), "{:.1f}", f"{s}: mean of bits_vs_std")
    Ks = sorted({int(re.search(r"K(\d+)", k).group(1)) for k in sizes})
    put("hw.K.lo", Ks[0], "{:d}", s)
    put("hw.K.hi", Ks[-1], "{:d}", s)
    Ns = sorted({int(re.search(r"N(\d+)", k).group(1)) for k in sizes})
    put("hw.N.lo", Ns[0], "{:d}", s)
    put("hw.N.hi", Ns[-1], "{:d}", s)
    put("hw.fs.K16", b1["a_N256_K16"]["total_rel_fs"] * 100, "{:.2f}", f"{s}: a_N256_K16.total_rel_fs")
    put("hw.fs.K2048", b1["a_N256_K2048"]["total_rel_fs"] * 100, "{:.2f}", f"{s}: a_N256_K2048.total_rel_fs")
    put("hw.bf16ratio", np.mean([b1[k]["total_rel_fs"] / b1[k]["bf16_floor_rel_fs"] for k in sizes]), "{:.0f}",
        f"{s}: mean of total_rel_fs/bf16_floor_rel_fs")
    z = np.load(b1d / "data.npz")
    x, w, ys = z[f"{k0}_x"], z[f"{k0}_w"], z[f"{k0}_ys"].astype(np.float64)
    y = bf16(x) @ bf16(w).T
    err = ys.mean(0) - y
    put("hw.gain", float((err * y).sum() / (y * y).sum()) * 100, "{:.2f}",
        f"{rel(b1d / 'data.npz')}: least-squares slope of (mean of 20 calls - exact) on exact, {k0}")
    # systematic part without the common gain (the summary's sys contains the gain term): rms of (mean of the calls -
    # (1 + g) exact) with g fitted per size, in % of the output s.d.; this is what the emulator's sigma_s describes
    ng = {}
    for k in sizes:
        xk, wk, yk = z[f"{k}_x"], z[f"{k}_w"], z[f"{k}_ys"].astype(np.float64)
        y0 = bf16(xk) @ bf16(wk).T
        e = yk.mean(0) - y0
        gk = (e * y0).sum() / (y0 * y0).sum()
        ng[k] = float(np.sqrt(((e - gk * y0) ** 2).mean()) / y0.std() * 100)
    src_ng = f"{rel(b1d / 'data.npz')}: rms of (mean of the calls - (1 + g) exact) / s.d. of exact, g fitted per size"
    put("hw.err.sys.ng", ng[k0], "{:.1f}", f"{src_ng}, {k0}")
    put("hw.err.sys.ng.lo", min(ng.values()), "{:.2f}", f"{src_ng}, min over a_N*_K*")
    put("hw.err.sys.ng.hi", max(ng.values()), "{:.2f}", f"{src_ng}, max over a_N*_K*")
    put("hw.repeats", ys.shape[0], "{:d}", f"{rel(b1d / 'data.npz')}: {k0}_ys.shape[0]")
    put("hw.inputs", x.shape[0], "{:d}", f"{rel(b1d / 'data.npz')}: {k0}_x.shape[0]")
    put("hw.gainoffset.removed", (1 - b1["b_random"]["gain_offset_residual"]) * 100, "{:.0f}",
        f"{s}: 1 - b_random.gain_offset_residual")
    put("hw.onehot.err", b1["b_onehot_amplitude_scan"]["1.0"]["err_rel_W"] * 100, "{:.2f}",
        f"{s}: b_onehot_amplitude_scan.1.0.err_rel_W")
    c = b1["c_permutation"]
    put("hw.perm.K", c["corr_sys_K_permuted"], "{:.2f}", f"{s}: c_permutation.corr_sys_K_permuted")
    put("hw.perm.rows", c["corr_sys_rows_permuted"], "{:.2f}", f"{s}: c_permutation.corr_sys_rows_permuted")
    put("hw.perm.upload", c["corr_sys_preloaded_weights"], "{:.2f}", f"{s}: c_permutation.corr_sys_preloaded_weights")

    b2d = M2 / "b2_range_qant_20261030_133515"
    b2 = load(b2d / "summary.json")
    s2 = rel(b2d / "summary.json")
    ex = sorted(int(k) for k in b2["a_scale_x"])
    put("hw.scale.lo", ex[0], "{:d}", f"{s2}: a_scale_x keys (log2 factor)")
    put("hw.scale.hi", ex[-1], "{:d}", f"{s2}: a_scale_x keys (log2 factor)")
    cc = [v["sys_pattern_corr_with_k0"] for key in ("a_scale_x", "a_scale_W") for k, v in b2[key].items() if k != "0"]
    put("hw.scale.corr", min(cc), "{:.2f}", f"{s2}: min of sys_pattern_corr_with_k0 (a_scale_x, a_scale_W)")
    put("hw.ceiling.corr", b1["c_permutation"]["split_half_corr_ceiling"], "{:.2f}", f"{s}: split_half_corr_ceiling")
    o = b2["d_outliers"]
    put("hw.outlier", o["x_small_plus_outlier"]["abs_total"] / o["x_small"]["abs_total"], "{:.0f}",
        f"{s2}: d_outliers x_small_plus_outlier/x_small abs_total")
    put("hw.sparse.bits", b2["f_distributions"]["sparse_10pct"]["bits_vs_std"], "{:.2f}",
        f"{s2}: f_distributions.sparse_10pct.bits_vs_std")
    e = b2["e_superposition"]
    put("hw.superpos", e["nonlinearity_rel_fs"] * 100, "{:.3f}", f"{s2}: e_superposition.nonlinearity_rel_fs")
    put("hw.superpos.sys", e["sys_y12_rel_fs"] * 100, "{:.3f}", f"{s2}: e_superposition.sys_y12_rel_fs")

    b4d = M2 / "b4_drift_qant_20261030_133550"
    b4 = load(b4d / "summary.json")
    s4 = rel(b4d / "summary.json")
    lo, hi = b4["linear_err_rel_fs_min_max"]
    put("hw.level.lo", lo * 100, "{:.3f}", f"{s4}: linear_err_rel_fs_min_max[0]")
    put("hw.level.hi", hi * 100, "{:.3f}", f"{s4}: linear_err_rel_fs_min_max[1]")
    put("hw.drift.min", b4["duration_min"], "{:.0f}", f"{s4}: duration_min")
    put("hw.drift.ncal", len(b4["slow_calls"]), "{:d}", f"{s4}: len(slow_calls)")
    dt = np.diff([c["t_s"] for c in b4["slow_calls"]])
    put("hw.calib.period", float(np.median(dt)), "{:.0f}", f"{s4}: median interval of slow_calls t_s")
    # nonlinearity: odd-harmonic fits per calibration state (segments between slow calls), as in fig1.py
    shapes = tcos_states(b4d)
    v, d = [], []
    for (a, b_) in zip(shapes[:-1], shapes[1:]):
        v.append(a["dval"](b_))
        d.append(a["dder"](b_))
    put("hw.shape.lo", min(v) * 100, "{:.1f}", f"{rel(b4d / 'data.npz')}: rms change of the rescaled odd-harmonic fit between successive calibration states")
    put("hw.shape.hi", max(v) * 100, "{:.1f}", f"{rel(b4d / 'data.npz')}: as hw.shape.lo, maximum")
    put("hw.shapeder.lo", min(d) * 100, "{:.0f}", f"{rel(b4d / 'data.npz')}: rms change of the derivative of the rescaled fit")
    put("hw.shapeder.hi", max(d) * 100, "{:.0f}", f"{rel(b4d / 'data.npz')}: as hw.shapeder.lo, maximum")
    put("hw.fig1e.states", len(shapes), "{:d}", f"{rel(b4d / 'data.npz')}: calibration states in the 25-min run")
    # 21 calibration states of the two evening runs (caltrack)
    st = []
    for dd in sorted(glob.glob(str(M2 / "caltrack" / "run*" / "b4_drift_qant_*"))):
        st += tcos_states(pathlib.Path(dd))
    A = np.array([[q["a1"], q["h3"], q["h5"], q["h7"]] for q in st])
    src = rel(M2 / "caltrack") + ": run1, run2 b4_drift_qant_*/data.npz, odd-harmonic fit per calibration state"
    put("hw.tcos.nstates", len(st), "{:d}", src)
    put("hw.tcos.a1.mean", A[:, 0].mean(), "{:.3f}", src)
    put("hw.tcos.a1.sd", A[:, 0].std(ddof=1), "{:.3f}", src)
    for j, h in ((1, 3), (2, 5), (3, 7)):
        put(f"hw.tcos.h{h}.mean", A[:, j].mean() * 100, "{:.1f}", src)
        put(f"hw.tcos.h{h}.sd", A[:, j].std(ddof=1) * 100, "{:.1f}", src)
    b3 = load(M2 / "b3_tcos_qant_20261030_133533" / "summary.json")
    put("hw.tcos.noise", b3["a_sweep"]["1.0"]["noise_rms_rel_v"] * 100, "{:.1f}",
        f"{rel(M2 / 'b3_tcos_qant_20261030_133533' / 'summary.json')}: a_sweep.1.0.noise_rms_rel_v")
    # timing (driver 2.4.3)
    b5d = M243 / "b5_latency_qant_20261208_123201"
    b5 = load(b5d / "summary.json")
    s5 = rel(b5d / "summary.json")
    small = {"linear, one row, weights resident": b5["linear_preloaded_weights_n256_vs_batch"]["1"]["wall_ms"],
             "elementwise product": b5["mul_vs_len"]["16"]["wall_ms"],
             "periodic nonlinearity": b5["tcos_vs_len"]["16"]["wall_ms"]}
    put("hw.call.lo", min(small.values()), "{:.2f}", f"{s5}: min over {list(small)} (median wall_ms, smallest size)")
    put("hw.call.hi", max(small.values()), "{:.1f}", f"{s5}: max over the same")
    put("hw.call.sent", b5["linear_b1_vs_n"]["256"]["wall_ms"], "{:.2f}", f"{s5}: linear_b1_vs_n.256.wall_ms")
    big = b5["linear_preloaded_weights_n256_vs_batch"]["1000"]["wall_ms"]
    small1 = b5["linear_preloaded_weights_n256_vs_batch"]["1"]["wall_ms"]
    R = 256 * 256 * 999 / ((big - small1) * 1e-3)
    put("hw.R", R / 1e9, "{:.1f}", f"{s5}: 256*256*999 MAC / (wall 1000 rows - wall 1 row), weights resident")
    R2 = 1024 * 1024 * 64 / (b5["linear_preloaded_weights_n1024_b64"]["wall_ms"] * 1e-3)
    put("hw.R.n1024", R2 / 1e9, "{:.2f}", f"{s5}: 1024*1024*64 MAC / wall of linear_preloaded_weights_n1024_b64")
    put("hw.tc", small1 - 256 * 256 / R * 1e3, "{:.2f}",
        f"{s5}: wall of one row minus 256*256 MAC / hw.R (fixed time per product call, weights resident, ms)")
    put("hw.t1row", 256 * 256 / R * 1e3, "{:.2f}", "256 x 256 MAC / hw.R: time of the photonic computation of one row of a 256 x 256 product (ms)")
    for k, b in (("up", "upload_features_n256_b16"), ("down", "download_n256_b16")):  # 16 x 256 inputs / outputs
        put(f"hw.{k}", b5[b]["wall_ms"], "{:.2f}", f"{s5}: {b}.wall_ms (16 rows of 256)")
        put(f"hw.{k}.cpu", b5[b]["cpu_ms"], "{:.2f}", f"{s5}: {b}.cpu_ms (host CPU time)")
    # mode switch between products and the periodic nonlinearity (strace_switch without strace, 8 calls per phase)
    fsw = M243 / "strace_switch_20261208_123155.json"
    ph = {}
    for c in load(fsw)["calls"]:
        ph.setdefault(c["phase"], []).append(c["wall_ms"])
    med = {k: float(np.median(v)) for k, v in ph.items()}
    put("hw.switch.lo", min(med["alt_lin"], med["alt_tcos"]), "{:.0f}", f"{rel(fsw)}: median wall_ms of the alternating phases alt_lin, alt_tcos (min)")
    put("hw.switch.hi", max(med["alt_lin"], med["alt_tcos"]), "{:.0f}", f"{rel(fsw)}: same, max")
    # calibration: extra time of a product call (spikes every ~180 s in the 10-min MD runs) and of the first nonlinearity call
    sp = []
    for n in ("drv243_cluster_2L_hop1_H_baoab_s41", "drv243_argy_final_H_T600_baoab"):
        w = np.load(NM243 / n / "steps.npz")["wall"].astype(float)
        sp += list(w[w > 2 * np.median(w)] - np.median(w))
    put("hw.calib.lo", float(np.median(sp)), "{:.1f}",
        f"{rel(NM243)}/drv243_{{cluster_2L_hop1_H_baoab_s41,argy_final_H_T600_baoab}}/steps.npz: median of (wall - median wall) over steps longer than twice the median (calibrations, s)")
    put("hw.calib.hi", (med["tcos_first"] - med["tcos_same"]) / 1000, "{:.1f}", f"{rel(fsw)}: tcos_first - median tcos_same (s)")
    # power: 12 V rail of the card (sensor), idle and under load
    pw = load(NM / "npu_power_20261101_162343.json")
    P = {}
    for r in pw:
        P.setdefault(r["phase"], []).append(r["current_12v"] * r["voltage_12v"])
    sp = rel(NM / "npu_power_20261101_162343.json")
    put("hw.P.idle", np.mean(P["idle"]), "{:.0f}", f"{sp}: mean current_12v*voltage_12v, phase idle")
    put("hw.P.load", np.mean(P["load"]), "{:.0f}", f"{sp}: same, phase load")
    put("hw.P.lo", min(min(v) for v in P.values()), "{:.0f}", f"{sp}: min over all phases")
    put("hw.P.hi", max(max(v) for v in P.values()), "{:.0f}", f"{sp}: max over all phases")
    # emulator: parameters and agreement with the hardware (B1, B2 rerun on the emulator)
    ep = load(ROOT / "npubench" / "src" / "npubench" / "backends" / "emulator_params_v0.json")["linear"]
    se = "npubench/src/npubench/backends/emulator_params_v0.json"
    put("emu.gain", ep["gain"] * 100, "{:.2f}", f"{se}: linear.gain")
    put("emu.sys", ep["sys_rel"] * 100, "{:.2f}", f"{se}: linear.sys_rel")
    put("emu.rnd", ep["noise_rel"] * 100, "{:.2f}", f"{se}: linear.noise_rel")
    emulator_agreement()


def tcos_states(d):
    """odd-harmonic fits of the periodic nonlinearity, one per calibration state (segments between slow calls)"""
    z = np.load(d / "data.npz")
    yt, u = z["y_tcos"].astype(float), z["u"].astype(float)
    lat = z["latency"].astype(float)
    slow = list(np.where(lat.max(1) > 1.0)[0])
    if not slow or slow[0] != 0:
        slow = [0] + slow
    edges = slow + [len(yt)]
    harm = np.arange(1, 10, 2)
    Phi = np.cos(np.outer(u, harm))
    uu = np.linspace(0, np.pi, 400)
    out = []
    for a0, a1 in zip(edges[:-1], edges[1:]):
        if a1 - a0 < 5:  # states cut short by the end of a run (fewer than 5 samples) are left out
            continue
        seg = yt[a0 + 1:a1]
        c = np.linalg.lstsq(Phi, seg.mean(0), rcond=None)[0]
        f = np.cos(np.outer(uu, harm)) @ c / c[0]
        g = -np.sin(np.outer(uu, harm)) @ (c * harm) / c[0]

        def dval(o, f=f):
            return float(np.sqrt(np.mean((o["f"] - f) ** 2)))

        def dder(o, g=g):
            return float(np.sqrt(np.mean((o["g"] - g) ** 2)) / np.sqrt(np.mean(g ** 2)))

        out.append(dict(a1=c[0], h3=abs(c[1] / c[0]), h5=abs(c[2] / c[0]), h7=abs(c[3] / c[0]),
                        f=f, g=g, dval=dval, dder=dder))
    return out


def strace_sleeps(f):
    req = [int(m.group(1)) for m in re.finditer(r"tv_nsec=(\d+)\}", f.read_text())]
    return 5.0 if 5000000 in req else float("nan")


def emulator_agreement():
    """ratio emulator / hardware of the B1 and B2 error metrics (total, systematic and random part)"""
    pairs = []
    for b in ("b1_linear", "b2_range"):
        hw = load(next(M2.glob(f"{b}_qant_*")) / "summary.json")
        em_dirs = sorted(LOC.glob(f"emulator/{b}_emulator_*"))
        if not em_dirs:
            unsourced("emu.agree.lo", "0.97", f"{b} not rerun on the emulator")
            unsourced("emu.agree.hi", "1.11", f"{b} not rerun on the emulator")
            return
        em = load(em_dirs[-1] / "summary.json")

        def walk(h, e, path):
            if isinstance(h, dict) and isinstance(e, dict):
                for k in h:
                    if k in e:
                        walk(h[k], e[k], path + [k])
            elif isinstance(h, (int, float)) and isinstance(e, (int, float)) and path[-1] in ("total", "sys", "noise", "abs_total", "total_rel_fs"):
                if h > 0:
                    pairs.append((path, e / h))
        walk(hw, em, [b])
    r = np.array([p[1] for p in pairs])
    q = np.quantile(r, [0.1, 0.9])
    src = f"{rel(LOC / 'emulator')} (B1, B2 on the emulator) / {rel(M2)} (hardware): 10th and 90th percentile of the ratio over {len(r)} metrics"
    put("emu.agree.lo", q[0], "{:.2f}", src)
    put("emu.agree.hi", q[1], "{:.2f}", src)
    put("emu.agree.n", len(r), "{:d}", src)
    put("emu.agree.frac", float(np.mean((r > 0.9) & (r < 1.1))) * 100, "{:.0f}", src + "; share of metrics within 10 %")
    hw2 = load(next(M2.glob("b2_range_qant_*")) / "summary.json")
    em2 = load(sorted(LOC.glob("emulator/b2_range_emulator_*"))[-1] / "summary.json")
    put("emu.sparse", hw2["f_distributions"]["sparse_10pct"]["total"] / em2["f_distributions"]["sparse_10pct"]["total"], "{:.1f}",
        "hardware / emulator, B2 f_distributions.sparse_10pct.total")
    hw1 = load(next(M2.glob("b1_linear_qant_*")) / "summary.json")
    em1 = load(sorted(LOC.glob("emulator/b1_linear_emulator_*"))[-1] / "summary.json")
    put("emu.perm", em1["c_permutation"]["corr_sys_K_permuted"], "{:.2f}", "emulator B1 c_permutation.corr_sys_K_permuted")


# ====================================================================================================== static errors
def e2(name):
    d = NM2 / name if (NM2 / name).exists() else NM / name
    return load(d / "summary.json"), rel(d / "summary.json")


def static():
    rows = {  # key: (session, path, what)
        "cl.A": ("e2_static_qant_20261117_162007", "A"),  # adopted student (queue 11)
        "cl.H": ("e2_static_qant_projbe_20261117_162233", "A"),
        "clp.A": ("e2_static_qant_20261108_210419", "A"),  # earlier student
        "clp.Hraw": ("e2_static_qant_projbe_20261108_210620", "A"),
        "clp.H": ("e2_static_qant_projbe_20261109_015317", "A"),
        "ar.A": ("e2_static_qant_20261110_000002", "A"),
        "ar.H": ("e2_static_qant_projbe_20261110_000637", "A"),
        "ar.Hraw": ("e2_static_qant_projbe_20261110_000837", "A"),
        "cl1L.A": ("e2_static_qant_20261108_210830", "A"),
        "cl1L.H": ("e2_static_qant_projbe_20261109_015528", "A"),
        "clw.A": ("e2_static_qant_20261108_210249", "A"),
        "clw.H": ("e2_static_qant_projbe_20261108_210326", "A"),
        "pc2L.cpu": ("e2_static_qant_projbe_20261117_162510", "A"),
        "pc2L.B": ("e2_static_qant_projbe_20261117_162510", "B"),
        "pc2L.B6": ("e2_static_qant_projbe_20261117_162510", "B6"),
    }
    for k, (sess, p) in rows.items():
        s, src = e2(sess)
        put(f"st.{k}", s[p]["vs_digital"]["F"], "{:.1f}", f"{src}: {p}.vs_digital.F (path {p}, gain correction: {'lin_gain' in s[p]})")
        put(f"st.{k}.sys", s[p]["systematic_F_corrected"], "{:.1f}", f"{src}: {p}.systematic_F_corrected (mean of the repeats minus noise^2/repeats)")
        put(f"st.{k}.rnd", s[p]["noise_F"], "{:.1f}", f"{src}: {p}.noise_F")
    for k, sess in (("cl", "e2_static_qant_projbe_20261117_162233"), ("ar", "e2_static_qant_projbe_20261110_000637"),
                    ("cl1L", "e2_static_qant_projbe_20261109_015528"), ("clw", "e2_static_qant_20261108_210249")):
        s, src = e2(sess)
        put(f"st.{k}.student", s["digital_vs_teacher"]["F"], "{:.1f}", f"{src}: digital_vs_teacher.F")
        put(f"st.{k}.nframes", s["n_frames"], "{:d}", f"{src}: n_frames")
        put(f"st.{k}.Frel", s["digital_vs_teacher"]["F_rel"] * 100, "{:.1f}", f"{src}: digital_vs_teacher.F_rel")
    f = sorted((KC / "runs" / "precision_argy_H_1L_ep300_baoab" / "static").glob("*/summary.json"))[0]
    put("st.ar1L.student", load(f)["digital_vs_teacher"]["F"], "{:.1f}", f"{rel(f)}: digital_vs_teacher.F (one-layer student)")
    put("st.whiten.ratio", V["st.clw.H"]["value"] / V["st.clw.A"]["value"], "{:.0f}",
        "st.clw.H / st.clw.A (whitened one-layer cluster student, full vs network-only offload)")
    put("st.pca.ratio.lo", min(V["st.cl.H"]["value"] / V["st.cl.A"]["value"], V["st.cl1L.H"]["value"] / V["st.cl1L.A"]["value"]),
        "{:.1f}", "min of st.cl.H/st.cl.A and st.cl1L.H/st.cl1L.A (plain PCA students)")
    put("st.pca.ratio.hi", max(V["st.cl.H"]["value"] / V["st.cl.A"]["value"], V["st.cl1L.H"]["value"] / V["st.cl1L.A"]["value"]),
        "{:.1f}", "max of the same")
    for k in ("cl", "ar"):
        put(f"st.{k}.quad", (math.hypot(V[f"st.{k}.student"]["value"], V[f"st.{k}.H"]["value"]) / V[f"st.{k}.student"]["value"] - 1) * 100,
            "{:.0f}", f"sqrt(st.{k}.student^2 + st.{k}.H^2)/st.{k}.student - 1")
    # reaction
    fr = NM / "invr_static_qant_gc_r4_20261110_0010.json"
    r = load(fr)
    a = r["results"]["npu_inputs/perop_2L_r4.pt"]
    put("st.re.nframes", r["args"].get("n", 1000), "{:d}", f"{rel(fr)}: args.n")
    put("st.re.student", a["digital_vs_teacher"]["F"], "{:.1f}", f"{rel(fr)}: perop_2L_r4.digital_vs_teacher.F")
    for k, p in (("A", "host"), ("H", "backend")):
        put(f"st.re.{k}", a[f"{p}/qant"]["F"], "{:.1f}", f"{rel(fr)}: perop_2L_r4['{p}/qant'].F (gain-corrected)")
        put(f"st.re.{k}.sys", a[f"{p}/qant"]["systematic_F"], "{:.1f}", f"{rel(fr)}: perop_2L_r4['{p}/qant'].systematic_F")
        put(f"st.re.{k}.rnd", a[f"{p}/qant"]["noise_F"], "{:.1f}", f"{rel(fr)}: perop_2L_r4['{p}/qant'].noise_F")
    put("st.re1L.student", r["results"]["npu_inputs/perop_1L_r4.pt"]["digital_vs_teacher"]["F"], "{:.1f}",
        f"{rel(fr)}: perop_1L_r4.digital_vs_teacher.F")
    put("st.re.H.ratio", V["st.re.H"]["value"] / V["st.re.student"]["value"], "{:.1f}", "st.re.H / st.re.student")
    fm = NM / "invr_static_mitig_perop_2L_r4_20261113_1033.json"
    m = {k.split("/", 1)[1]: v for k, v in load(fm)["results"]["npu_inputs/perop_2L_r4.pt"].items() if k.startswith("qant/")}
    for k, p in (("full", "backend"), ("pt26", "backend;pt_near=2.6"), ("both26", "backend;pt_near=2.6;p_near=2.6"),
                 ("split", "backend;pt_near=3.0;p_near=3.0"), ("rot", "backend;pt_near=2.6;p_near=2.6;rot=P"),
                 ("perm", "backend;avg=Pt:perm:4"), ("repeat", "backend;avg=Pt:repeat:4"), ("host", "host")):
        put(f"st.mit.{k}", m[p]["F"], "{:.1f}", f"{rel(fm)}: qant['{p}'].F")
        put(f"st.mit.{k}.sys", m[p]["systematic_F"], "{:.1f}", f"{rel(fm)}: qant['{p}'].systematic_F")
        put(f"st.mit.{k}.rnd", m[p]["noise_F"], "{:.1f}", f"{rel(fm)}: qant['{p}'].noise_F")
    # photonic cosine, one-layer cluster student (CPU projection), two sessions
    for tag, sess in (("s1", "e2_static_qant_20261103_111654"), ("s2", "accidental_20261104/e2_static_qant_20261104_154109")):
        s, src = e2(sess)
        for p in ("A", "B", "B6"):
            put(f"st.pc1L.{tag}.{p}", s[p]["vs_digital"]["F"], "{:.1f}", f"{src}: {p}.vs_digital.F")
            put(f"st.pc1L.{tag}.{p}.sys", s[p]["systematic_F_corrected"], "{:.1f}", f"{src}: {p}.systematic_F_corrected")
            put(f"st.pc1L.{tag}.{p}.rnd", s[p]["noise_F"], "{:.1f}", f"{src}: {p}.noise_F")
    for p in ("B", "B6"):
        vals = [V[f"st.pc1L.{t}.{p}"]["value"] for t in ("s1", "s2")]
        put(f"st.pc1L.{p}.lo", min(vals), "{:.0f}", f"min of st.pc1L.s1.{p}, st.pc1L.s2.{p}")
        put(f"st.pc1L.{p}.hi", max(vals), "{:.0f}", f"max of the same")
    # gain bias of the reaction (umbrella frames re-evaluated in exact arithmetic)
    fb = PM / "results" / "mlip" / "perop_npu" / "force_bias_2L_H.json"
    w = load(fb)["windows"]["dform_cis"]
    put("re.gainbias.max", max(abs(x["dmf"]) for x in w) * 1000, "{:.0f}", f"{rel(fb)}: max |dmf| over windows dform_cis (scripts/peropyrene/us_force_bias.py)")
    assert load(fb)["args"]["student"] == "runs/invr3_cos2L_ep800/model.pt"  # the earlier (round-3) student, as the text says
    put("re.nogc.shift", max(x["shift_meV"] for x in w), "{:.0f}", f"{rel(fb)}: max shift_meV over windows dform_cis (integrated mean-force error)")
    fg = PM / "results" / "mlip" / "perop_npu" / "force_bias_2L_H_gc.json"
    wg = load(fg)["windows"]["dform_cis"]
    put("re.gc.bias.lo", min(x["dmf"] for x in wg) * 1000, "{:.0f}", f"{rel(fg)}: min dmf over windows dform_cis (gain-corrected)")
    put("re.gc.bias.hi", max(x["dmf"] for x in wg) * 1000, "{:.0f}", f"{rel(fg)}: max dmf over windows dform_cis (gain-corrected)")
    put("re.gc.shift", max(x["shift_meV"] for x in wg), "{:.0f}", f"{rel(fg)}: max shift_meV over windows dform_cis")
    # the same scheme measured in two sessions: full matrix offload of the reaction (Fig. 3a and the mitigation test) and
    # of the cluster with CPU cosines (Table 1 and the photonic-cosine test)
    dd = [abs(V["st.re.H"]["value"] / V["st.mit.full"]["value"] - 1), abs(V["st.cl.H"]["value"] / V["st.pc2L.cpu"]["value"] - 1)]
    put("st.sess.maxdiff", max(dd) * 100, "{:.0f}", "max of |st.re.H/st.mit.full - 1|, |st.cl.H/st.pc2L.cpu - 1| (same scheme, two sessions), %")


def sensitivity():
    """Accuracy against sensitivity to hardware error: the earlier cluster student (imp2_cluster_pcp0, first committee
    round only) and the student trained on all committee rounds plus the hop round (hop1_s3), on the processor
    (sessions of 2026-11-08/09 and 2026-11-17), on the emulator (local, 2026-11-17), and the norm of their readouts."""
    for k, d, dh in (("prev", NM / "e2_static_qant_20261108_210419", NM / "e2_static_qant_projbe_20261109_015317"),
                     ("new", NM2 / "e2_static_qant_20261117_162007", NM2 / "e2_static_qant_projbe_20261117_162233")):
        a, h = load(d / "summary.json"), load(dh / "summary.json")
        put(f"amp.{k}.A", a["A"]["vs_digital"]["F"], "{:.1f}", f"{rel(d / 'summary.json')}: A.vs_digital.F (network-only offload)")
        put(f"amp.{k}.H", h["A"]["vs_digital"]["F"], "{:.1f}", f"{rel(dh / 'summary.json')}: A.vs_digital.F (full matrix offload, gain correction)")
        put(f"amp.{k}.stu", h["digital_vs_teacher"]["F"], "{:.1f}", f"{rel(dh / 'summary.json')}: digital_vs_teacher.F")
    for k, m in (("prev", "imp2_cluster_pcp0"), ("new", "hop1_s3")):
        f = sorted((LOC2 / "emu_static" / m).glob("e2_static_emulator_projbe_*/summary.json"))[0]
        put(f"amp.{k}.emu", load(f)["A"]["vs_digital"]["F"], "{:.0f}", f"{rel(f)}: A.vs_digital.F (emulator, full matrix offload, gain correction)")
    import torch
    sd = {k: torch.load(PM / "runs" / m / "model.pt", map_location="cpu", weights_only=False)
          for k, m in (("prev", "imp2_cluster_pcp0"), ("new", "hop1_s3"))}
    sd = {k: (v.state_dict() if hasattr(v, "state_dict") else v.get("state_dict", v)) for k, v in sd.items()}
    norm = lambda s, e: float(torch.cat([s[f"nets.{e}.a1"], s[f"nets.{e}.a"]]).double().norm())
    r = [norm(sd["new"], e) / norm(sd["prev"], e) for e in (0, 1)]
    put("amp.w", float(np.mean(r)), "{:.1f}", f"{rel(PM / 'runs')}/{{hop1_s3,imp2_cluster_pcp0}}/model.pt: ratio of the norms of the "
        f"readout weights (a1 and a), mean over the elements (H {r[0]:.2f}, O {r[1]:.2f})")


# ====================================================================================================== processor runs
PAPER_RUNS = {"cl": [f"cluster_2L_hop1_npu_H_baoab_s4{i}" for i in (1, 2, 3, 4)],
              "ar600": ["argy_final_npu_H_T600_baoab", "argy_final_npu_H_T600_baoab_s2"],
              "ar900": ["argy_final_npu_H_T900_baoab", "argy_final_npu_H_T900_baoab_s2"]}


def driver_check():
    """driver 2.4.0 (MD runs, error characterization) against driver 2.4.3 (all times of the paper): product error pattern
    (b1_linear, same inputs) and added force errors on the held-out frames (sessions with the settings of the paper)"""
    def b1err(d):
        S, z = load(d / "summary.json"), np.load(d / "data.npz")
        out = {}
        for k in [k for k in S if k.startswith("a_N")]:
            x, w, ys = z[f"{k}_x"], z[f"{k}_w"], z[f"{k}_ys"].astype(np.float64)
            out[k] = (x, ys.mean(0) - bf16(x) @ bf16(w).T)
        return out
    do, dn = M2 / "b1_linear_qant_20261030_133453", M243 / "b1_linear_qant_20261208_123208"
    o, n = b1err(do), b1err(dn)
    corr = [np.corrcoef(o[k][1].ravel(), n[k][1].ravel())[0, 1] for k in o if k in n and np.array_equal(o[k][0], n[k][0])]
    put("drv.b1.corr", min(corr), "{:.2f}", f"{rel(do)} and {rel(dn)}: data.npz, min over sizes of the correlation of (mean of the calls - exact)")
    pairs = []  # (2.4.0 summary, path, 2.4.3 summary)
    for old, new in (("e2_static_qant_20261117_162007", "e2_static_qant_20261208_123229"),
                     ("e2_static_qant_projbe_20261117_162233", "e2_static_qant_projbe_20261208_123419"),
                     ("e2_static_qant_20261110_000002", "e2_static_qant_20261208_123617"),
                     ("e2_static_qant_projbe_20261110_000637", "e2_static_qant_projbe_20261208_123714")):
        so, _ = e2(old)
        sn = load(NM243 / new / "summary.json")
        assert so["model"] == sn["model"] and so["proj"] == sn["proj"] and so["n_frames"] == sn["n_frames"], (old, new)
        pairs.append((so["A"]["vs_digital"]["F"], sn["A"]["vs_digital"]["F"]))
    fo, fn = NM / "invr_static_mitig_perop_2L_r4_20261113_1033.json", NM243 / "invr_static_perop_2L_r4_20261208_1238.json"
    ro, rn = load(fo)["results"]["npu_inputs/perop_2L_r4.pt"], load(fn)["results"]["npu_inputs/perop_2L_r4.pt"]
    for c in ("backend", "backend;pt_near=3.0;p_near=3.0", "host"):
        pairs.append((ro[f"qant/{c}"]["F"], rn[f"qant/{c}"]["F"]))
    put("drv.F.maxdiff", max(abs(b / a - 1) for a, b in pairs) * 100, "{:.0f}",
        f"{rel(NM243)}/e2_static_qant*_20261208_*/summary.json and {rel(fn)} against the paper sessions (cluster and electrolyte, "
        f"network-only and full offload, reaction full offload, short-pair split and network-only): max |F(2.4.3)/F(2.4.0) - 1| (%)")
    put("drv.n", len(pairs), "{:d}", "number of session pairs in drv.F.maxdiff")
    # step-time ratio of the MD runs (durations in hours refer to driver 2.4.0): paper run against the 2.4.3 run with
    # the same settings (model, start, seed, offload)
    srcs = [(NM2 / "cluster_2L_hop1_npu_H_baoab_s41" / "summary.json", NM243 / "drv243_cluster_2L_hop1_H_baoab_s41" / "summary.json"),
            (NM / "argy_final_npu_H_T600_baoab" / "summary.json", NM243 / "drv243_argy_final_H_T600_baoab" / "summary.json"),
            (NM / "perop_usb_npu_perop_2L_r4_gc_split3" / "meta_00.json", NM243 / "drv243_perop_usb_2L_r4_gc_split3" / "meta_00.json"),
            (NM2 / "cluster_2L_hop1_npu_H_B6_baoab" / "summary.json", NM243 / "drv243_cluster_2L_hop1_H_B6_baoab" / "summary.json"),
            (NM / "cluster_final_npu_pathB6_baoab" / "summary.json", NM243 / "drv243_cluster_final_A_B6_baoab" / "summary.json")]
    ratio = []
    for fo, fn in srcs:
        so, sn = load(fo), load(fn)
        assert round(so["calls_per_step"]) == round(sn["calls_per_step"]), (fo, fn)
        ratio.append(so["ms_per_step_median"] / sn["ms_per_step_median"])
    s = "; ".join(f"{rel(a)} / {rel(b)}" for a, b in srcs)
    put("drv.slow.lo", min(ratio), "{:.1f}", f"{s}: min of ms_per_step_median(2.4.0) / ms_per_step_median(2.4.3)")
    put("drv.slow.hi", max(ratio), "{:.1f}", "same files: max of the ratio")


def run_inventory():
    hours, calls, counted_calls, faults, steps = 0.0, 0.0, 0.0, 0, []
    per = {}
    dirs = {d.name: d for d in sorted(NM.glob("*/"))}
    dirs.update({d.name: d for d in sorted(NM2.glob("*/"))})  # queue 11 (no run is in both snapshots)
    dirs.update({d.name: d for d in sorted(NM3.glob("*/"))})  # queue 13
    for d in dirs.values():
        s = d / "summary.json"
        if s.exists():
            try:
                S = load(s)
            except json.JSONDecodeError:
                continue
            if "wall_s" not in S or "steps" not in S:
                continue
            hours += S["wall_s"] / 3600
            n = S.get("calls_per_step", 0) * S["steps"]
            calls += n
            for seg in S.get("segments", []):
                if "device_faults" in seg:
                    counted_calls += seg.get("calls_per_step", 0) * seg["steps"]
                    faults += sum(seg["device_faults"].values())
            per[d.name] = S
        elif list(d.glob("steps_*.npz")):  # umbrella and energy-drift runs of the reaction (24 molecules per call)
            for f in d.glob("steps_*.npz"):
                hours += float(np.load(f)["wall"].sum()) / 3600
            for f in d.glob("meta_*.json"):
                mm = load(f)
                if "calls_per_step" in mm and "steps" in mm:
                    calls += mm["calls_per_step"] * mm["steps"]
                    if "device_faults" in mm:
                        counted_calls += mm["calls_per_step"] * mm["steps"]
                        faults += sum(mm["device_faults"].values())
    src = f"{rel(NM)}/*/, {rel(NM2)}/*/ and {rel(NM3)}/*/: summary.json (wall_s) and steps_*.npz (wall), all processor MD runs"
    put("runs.hours", hours, "{:.0f}", src)
    put("runs.calls", calls / 1e6, "{:.1f}", src + "; calls_per_step x steps")
    put("runs.counted.calls", counted_calls / 1e6, "{:.1f}", src + "; segments with device_faults counters")
    put("runs.faults", faults, "{:d}", src + "; sum of device_faults in those segments")
    for k, names in PAPER_RUNS.items():
        S = [per[n] for n in names]
        put(f"runs.{k}.calls", np.mean([x["calls_per_step"] for x in S]), "{:.0f}",
            f"{rel(dirs[names[0]].parent)}/{{{','.join(names)}}}/summary.json: mean of calls_per_step")
        put(f"runs.{k}.ps", np.mean([x["ps"] for x in S]), "{:.0f}", "same files: ps")
        put(f"runs.{k}.steps.max", max(x["steps"] for x in S), "{:d}", "same files: steps")
        put(f"runs.{k}.h", np.mean([x["wall_s"] for x in S]) / 3600, "{:.0f}", "same files: wall_s")
    put("runs.steps.max", max(V[f"runs.{k}.steps.max"]["value"] for k in PAPER_RUNS) / 1e4, "{:.1f}",
        "max of runs.*.steps.max (in 10^4)")
    # step times with driver 2.4.3: 10-min runs with the settings (model, start, seed, offload) of the paper runs
    for k, n, calls in (("cl", "drv243_cluster_2L_hop1_H_baoab_s41", "runs.cl.calls"),
                        ("ar600", "drv243_argy_final_H_T600_baoab", "runs.ar600.calls")):
        f = NM243 / n / "summary.json"
        S = load(f)
        assert round(S["calls_per_step"]) == round(V[calls]["value"]), (n, S["calls_per_step"])
        put(f"runs.{k}.ms", S["ms_per_step_median"] / 1000, "{:.2f}", f"{rel(f)}: ms_per_step_median / 1000 (driver 2.4.3)")
    dr = NM / "perop_usb_npu_perop_2L_r4_gc_split3"  # reaction, umbrella sampling of all molecules in one batch
    mr = [load(f) for f in sorted(dr.glob("meta_*.json"))]
    fr = NM243 / "drv243_perop_usb_2L_r4_gc_split3" / "meta_00.json"
    put("runs.re.ms", load(fr)["ms_per_step_median"] / 1000, "{:.2f}", f"{rel(fr)}: ms_per_step_median / 1000 (driver 2.4.3, 10-min segment)")
    put("runs.re.calls", float(np.median([m["calls_per_step"] for m in mr])), "{:.0f}", "same files: calls_per_step")
    word("runs.re.nmol", mr[0]["n_molecules"], "same files: n_molecules (one row per molecule)")
    hr = [sum(float(np.load(f)["wall"].sum()) for f in d.glob("steps_*.npz")) / 3600
          for d in [dr] + sorted(NM3.glob("perop_usb_npu_perop_2L_r4_gc_split3_s*/"))]
    put("runs.re.h", float(np.mean(hr)), "{:.1f}", f"{rel(dr)} and {rel(NM3)}/perop_usb_npu_perop_2L_r4_gc_split3_s*/"
        "steps_*.npz: mean over the umbrella runs of the summed wall time (hours)")
    f1 = NM243 / "drv243_cluster_final_A_baoab_x" / "summary.json"
    S = load(f1)
    put("runs.cl1L.ms", S["ms_per_step_median"], "{:.0f}", f"{rel(f1)}: ms_per_step_median (one-layer, network-only, driver 2.4.3, settings of cluster_final_npu_long)")
    put("runs.cl1L.calls", S["calls_per_step"], "{:.0f}", "same file: calls_per_step")
    g = []
    for n in sum(PAPER_RUNS.values(), []):
        for f in dirs[n].glob("meta*.json"):
            x = load(f).get("lin_gain")
            if isinstance(x, (int, float)):
                g.append(x * 100)
    put("runs.gain.lo", min(g), "{:.2f}", f"{rel(NM)}/ and {rel(NM2)}/<paper runs>/meta*.json: min of lin_gain (measured at the start of each segment)")
    put("runs.gain.hi", max(g), "{:.2f}", "same: max of lin_gain")
    put("runs.gain.n", len(g), "{:d}", "same: number of segments")
    sd, sdm = [], []
    for n in sum(PAPER_RUNS.values(), []):
        for f in dirs[n].glob("meta*.json"):
            x = load(f).get("lin_gain_measured")
            if isinstance(x, list) and len(x) > 1:
                sdm.append(np.std(np.array(x) * 100, ddof=1))
                sd.append(sdm[-1] / np.sqrt(len(x)))
    put("runs.gain.se", float(np.median(sd)), "{:.2f}", f"{rel(NM)}/ and {rel(NM2)}/<paper runs>/meta*.json: median over segments of the standard error of the mean of the per-matrix gains (lin_gain_measured: W1 and W2 of every element)")
    put("runs.gain.sdmat", float(np.median(sdm)), "{:.2f}", "same files: median over segments of the standard deviation of the per-matrix gains (%)")


# ====================================================================================================== cluster MD
def perm_p(a, b, n=20000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    x = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    c = 0
    for _ in range(n):
        rng.shuffle(x)
        c += abs(x[:len(a)].mean() - x[len(a):].mean()) >= obs
    return (c + 1) / (n + 1)


def cluster_md():
    f6 = KC2 / "runs" / "npu_cluster" / "pooled_hop1_s41-44_b6.json"
    P = load(f6)
    t = P["table"]
    s = rel(f6)
    put("cl.nruns", len(P["per_run"]), "{:d}", f"{s}: per_run")
    put("cl.dOO", t["npu"]["dOO_vs_digital"], "{:.3f}", f"{s}: table.npu.dOO_vs_digital")
    put("cl.dOO.null", P["dOO_null"]["median"], "{:.3f}", f"{s}: dOO_null.median (permutation, blocks of 6 ps)")
    put("cl.dOO.p", P["dOO_null"]["p_value"], "{:.2f}", f"{s}: dOO_null.p_value")
    put("cl.hops.npu", t["npu"]["hops_per_ps"][0], "{:.2f}", f"{s}: table.npu.hops_per_ps")
    put("cl.hops.npu.se", t["npu"]["hops_per_ps"][1], "{:.2f}", f"{s}: table.npu.hops_per_ps[1]")
    put("cl.hops.cpu", t["digital"]["hops_per_ps"][0], "{:.2f}", f"{s}: table.digital.hops_per_ps")
    put("cl.hops.cpu.se", t["digital"]["hops_per_ps"][1], "{:.2f}", f"{s}: table.digital.hops_per_ps[1]")
    put("cl.hops.tea", t["teacher"]["hops_per_ps"][0], "{:.2f}", f"{s}: table.teacher.hops_per_ps")
    put("cl.hops.tea.se", t["teacher"]["hops_per_ps"][1], "{:.2f}", f"{s}: table.teacher.hops_per_ps[1]")
    put("cl.nOO.npu", t["npu"]["n_OO"][0], "{:.2f}", f"{s}: table.npu.n_OO")
    put("cl.nOO.cpu", t["digital"]["n_OO"][0], "{:.2f}", f"{s}: table.digital.n_OO")
    put("cl.nOO.tea", t["teacher"]["n_OO"][0], "{:.2f}", f"{s}: table.teacher.n_OO")
    put("cl.dOO.cpu.tea", t["digital"]["dOO_vs_teacher"], "{:.3f}", f"{s}: table.digital.dOO_vs_teacher")
    dT = t["npu"]["T"][0] - t["digital"]["T"][0]
    put("cl.dT", dT, "{:+.1f}", f"{s}: table.npu.T - table.digital.T")
    put("cl.dT.se", math.hypot(t["npu"]["T"][1], t["digital"]["T"][1]), "{:.1f}", f"{s}: quadrature sum of the block errors")
    put("cl.T.cpu", t["digital"]["T"][0], "{:.1f}", f"{s}: table.digital.T")
    put("cl.T.tea", t["teacher"]["T"][0], "{:.1f}", f"{s}: table.teacher.T")
    B = P["blocks"]
    for q, key in (("n_OO", "nOO"), ("T", "T"), ("hops_per_ps", "hops")):
        put(f"cl.{key}.p", perm_p([b[q] for b in B["npu"]], [b[q] for b in B["digital"]]), "{:.2f}",
            f"{s}: blocks; two-sided permutation test of the block means (20000 permutations, seed 0)")
    nr = [v["n_OO"][0] for v in P["per_run"].values()]
    put("cl.nOO.run.lo", min(nr), "{:.2f}", f"{s}: min of per_run n_OO")
    put("cl.nOO.run.hi", max(nr), "{:.2f}", f"{s}: max of per_run n_OO")
    put("cl.blocks.cpu", t["digital"]["n_blocks"], "{:d}", f"{s}: table.digital.n_blocks")
    put("cl.ncpu", len({b["run"] for b in B["digital"]}), "{:d}", f"{s}: distinct CPU runs in blocks")
    put("cl.ntea", len({b["run"] for b in B["teacher"]}), "{:d}", f"{s}: distinct teacher runs in blocks")
    nb = collections.Counter(b["run"] for b in B["npu"])
    assert len(set(nb.values())) == 1, nb
    put("cl.win.nblk", next(iter(nb.values())), "{:d}", f"{s}: blocks per processor run (Fig. 4b windows of the CPU runs have the same number)")
    put("cl.win.ps", V["cl.win.nblk"]["value"] * P["args"]["block_ps"], "{:.0f}", f"{s}: cl.win.nblk x args.block_ps")
    # per-element temperature (analysis log of the same job)
    lg = KC2 / "logs" / "cluster_npu_analysis-59726.out"
    txt = lg.read_text().split("== per-element temperature")[1]
    md = re.search(r"digital\s+\d+\s+([\d.]+)±([\d.]+)\s+([\d.]+)±([\d.]+)", txt)
    mn = re.search(r"npu_H\s+\d+\s+([\d.]+)±([\d.]+)\s+[+-][\d.]+\s+([\d.]+)±([\d.]+)", txt)
    for el, i in (("H", 1), ("O", 3)):
        put(f"cl.dT.{el}", float(mn.group(i)) - float(md.group(i)), "{:+.1f}", f"{rel(lg)}: per-element temperature table, npu_H minus digital, {el}")
        put(f"cl.dT.{el}.se", math.hypot(float(mn.group(i + 1)), float(md.group(i + 1))), "{:.1f}", f"{rel(lg)}: same, quadrature sum of the errors")
    ex = re.search(r"npu\s+\d+\s+([\d.]+) ± [\d.]+\s+([\d.]+) ± ([\d.]+).*\n.*digital\s+\d+\s+([\d.]+) ± [\d.]+\s+([\d.]+) ± ([\d.]+).*\n.*teacher\s+\d+\s+([\d.]+) ± [\d.]+\s+([\d.]+) ± ([\d.]+)",
                   lg.read_text().split("== extra")[1])
    put("cl.zundel.cpu", float(ex.group(5)), "{:.3f}", f"{rel(lg)}: extra table, Zundel fraction, digital")
    put("cl.zundel.tea", float(ex.group(8)), "{:.3f}", f"{rel(lg)}: extra table, Zundel fraction, teacher")
    put("cl.zundel.npu", float(ex.group(2)), "{:.3f}", f"{rel(lg)}: extra table, Zundel fraction, npu")
    # radial position of the hydronium (r_H3O / <r_O>): the only cluster observable that deviated. Teacher value from the
    # extra table of the analysis job, processor runs against CPU windows of the same length from
    # photomlip/scripts/cluster_hydronium_radial.py (CPU runs: every 10th frame of the Zenodo copy)
    rows = {ln.split()[0]: ln.split() for ln in lg.read_text().split("== extra")[1].splitlines()[3:6]}
    put("cl.rrel.tea", float(rows["teacher"][8]), "{:.2f}", f"{rel(lg)}: extra table, r_H3O / <r_O>, teacher")
    fh = PM / "results" / "mlip" / "cluster_hydronium" / "hydronium_radial.json"
    hy = load(fh)
    assert abs(hy["npu_mean"] - float(rows["npu"][8])) < 0.002 and abs(hy["cpu_mean"] - float(rows["digital"][8])) < 0.002
    s = rel(fh)
    put("cl.rrel.npu", hy["npu_mean"], "{:.2f}", f"{s}: npu_mean (mean of the four runs)")
    put("cl.rrel.npu.se", hy["npu_se"], "{:.2f}", f"{s}: npu_se (standard error over the four runs)")
    put("cl.rrel.cpu", hy["cpu_mean"], "{:.2f}", f"{s}: cpu_mean (mean of the CPU windows)")
    put("cl.rrel.p", hy["p_mean_two_sided"], "{:.3f}", f"{s}: p_mean_two_sided (means of four of the {len(hy['cpu_windows'])} CPU windows, all combinations)")
    put("cl.rrel.pbonf", min(1.0, 9 * hy["p_mean_two_sided"]), "{:.2f}", "cl.rrel.p x 9 (Bonferroni over the nine cluster observables)")
    word("cl.rrel.nlow", hy["n_npu_below_p2_5"], f"{s}: n_npu_below_p2_5")
    put("cl.rrel.p25", hy["cpu_p2_5"], "{:.2f}", f"{s}: cpu_p2_5")
    for q, i in (("delta", 2), ("sigT", 14)):
        for who, k in (("npu", "npu"), ("digital", "cpu")):
            put(f"cl.{q}.{k}", float(rows[who][i]), "{:.3f}" if q == "delta" else "{:.1f}",
                f"{rel(lg)}: extra table, {'sharing coordinate delta (A)' if q == 'delta' else 'sigma_T (K)'}, {who}")
    mo = re.search(r"dOH npu vs digital ([\d.]+); permutation null 95 % ([\d.]+) \(p ([\d.]+)\)", lg.read_text())
    put("cl.dOH", float(mo.group(1)), "{:.4f}", f"{rel(lg)}: dOH npu vs digital (half L1 of the O-H distribution)")
    put("cl.dOH.p", float(mo.group(3)), "{:.2f}", f"{rel(lg)}: permutation p of dOH")
    rr = [hy["npu_runs"][k] for k in sorted(hy["npu_runs"])]
    put("cl.rrel.runs", None, ", ".join(f"{x:.2f}" for x in rr[:-1]) + f" and {rr[-1]:.2f}", f"{s}: npu_runs (s41-s44)")
    word("cl.nobs", 9, "observables compared for the cluster: T, O-O and O-H distributions, O-O coordination, hop rate, "
         "sharing coordinate, Zundel fraction, width of the temperature distribution, hydronium radial position")
    # segment temperatures (Fig. 4h)
    seg = np.concatenate([np.array(v) for v in P["T_segments"].values()])
    put("cl.Tseg.sd", seg.std(ddof=1), "{:.1f}", f"{s}: sd of T_segments over all runs")
    put("cl.Tseg.n", len(seg), "{:d}", f"{s}: number of T_segments")
    sl = list(P["T_slope_per_segment"].values())
    put("cl.Tslope.max", max(abs(x) for x in sl), "{:.2f}", f"{s}: max |T_slope_per_segment| (K per segment)")
    hop_diagnosis()
    fa = KC / "runs" / "precision_H_1L_raw_baoab" / "analysis.json"
    a = load(fa)["table"]["digital"]
    put("cl1L.hops", a["hops_per_ps"][0], "{:.2f}", f"{rel(fa)}: table.digital.hops_per_ps (one-layer student, CPU)")
    put("cl1L.nOO", a["n_OO"][0], "{:.2f}", f"{rel(fa)}: table.digital.n_OO")

    word("faults.failed", len(re.findall(r"Error in matrix vector mul execution", (NPS.parent / "logs" / "npu_queue7_20261112.log").read_text())),
         "raw/photonic_20261115/logs/npu_queue7_20261112.log: RuntimeError 'Error in matrix vector mul execution' (segment repeated by the queue)")
    word("faults.nonfinite", len(set(re.findall(r"non-finite NPU result at step \d+", (NPS.parent / "logs" / "npu_queue10_20261113.log").read_text()))),
         "raw/photonic_20261115/logs/npu_queue10_20261113.log: 'rolled back ... (non-finite NPU result ...)'")


def hop_diagnosis():
    """Proton hopping of the earlier cluster student (CL_PREV, first committee round only), of students trained on all
    committee rounds (hopfix_al_s*), and of the adopted recipe with the round targeted at proton sharing (hop1_s0-3):
    scripts/cluster_hop_diagnosis.py (gpu_cluster runs/hopfix_md/hop_diagnosis3.json; 'paper' = CL_PREV) and
    precision_analysis.py on 8 x 50 ps CPU runs per student (runs/hopfix_md/<student>/analysis.json)."""
    fh = KC2 / "runs" / "hopfix_md" / "hop_diagnosis3.json"
    h = load(fh)
    md, src = h["md"], rel(fh)
    assert h["args"]["model"][0].endswith(f"runs/{CL_PREV}/model.pt"), h["args"]["model"][0]
    kT = 8.617333e-5 * 300 * 1000  # meV
    put("hop.zundel.tea", md["teacher"]["zundel_fraction"], "{:.3f}", f"{src}: md.teacher.zundel_fraction")
    for k, m in (("prev", "paper"), ("cpu", CL_STUDENT)):
        put(f"hop.zundel.{k}", md[m]["zundel_fraction"], "{:.3f}", f"{src}: md.{m}.zundel_fraction")
        dF = md["teacher"]["sharing_free_energy_meV"] - md[m]["sharing_free_energy_meV"]
        put(f"hop.dF.{k}", dF, "{:.0f}", f"{src}: sharing_free_energy_meV teacher - {m}")
        put(f"hop.ratio.pred.{k}", math.exp(dF / kT), "{:.2f}", f"exp(hop.dF.{k} / kT), 300 K")
        put(f"hop.dF.{k}.kT", dF / kT, "{:.1f}", f"hop.dF.{k} / kT, 300 K")
    b = h["static"]["paper"]
    put("hop.F.sharedH.lo", min(r["F_shared_H_rms_meV"] for r in b["bins"]), "{:.0f}", f"{src}: static.paper.bins F_shared_H_rms_meV, min")
    put("hop.F.sharedH.hi", max(r["F_shared_H_rms_meV"] for r in b["bins"]), "{:.0f}", f"{src}: same, max")
    put("hop.F.all", b["F_rms_meV"], "{:.0f}", f"{src}: static.paper.F_rms_meV")
    # hop rates on the CPU: earlier student (pooled analysis of its processor runs, 16 CPU runs), all-round students, seeds
    fp = KC / "runs" / "npu_cluster" / "pooled_s41-44_b6.json"
    t = load(fp)["table"]
    put("hop.prev.cpu", t["digital"]["hops_per_ps"][0], "{:.2f}", f"{rel(fp)}: table.digital.hops_per_ps (earlier student)")
    put("hop.prev.npu", t["npu"]["hops_per_ps"][0], "{:.2f}", f"{rel(fp)}: table.npu.hops_per_ps (earlier student)")
    tests = [f"hopfix_{v}_s{i}" for v in ("td", "al", "altd") for i in (0, 1)]  # teacher MD frames, all rounds, both
    for k, names in (("al", ["hopfix_al_s0", "hopfix_al_s1"]), ("tests", tests), ("seed", [f"hop1_s{i}" for i in range(4)])):
        fs = [KC2 / "runs" / "hopfix_md" / n / "analysis.json" for n in names]
        v = [load(f)["table"]["digital"]["hops_per_ps"][0] for f in fs]
        s2 = f"{rel(fs[0].parent.parent)}/{{{','.join(names)}}}/analysis.json: table.digital.hops_per_ps"
        put(f"hop.{k}.lo", min(v), "{:.2f}", s2 + ", min")
        put(f"hop.{k}.hi", max(v), "{:.2f}", s2 + ", max")
    put("hop.nmd", load(fs[0])["table"]["digital"]["n"], "{:d}", f"{rel(fs[0])}: table.digital.n (CPU runs per student)")
    # the targeted round: selection settings and size
    fs = PM / "scripts" / "gpu_cluster" / "cluster_hop1_select.sbatch"
    txt = fs.read_text()
    for key, opt in (("top", "top"), ("sharing", "sharing"), ("random", "random")):
        word(f"hop.sel.{key}", int(re.search(rf"--{opt} (\d+)", txt).group(1)), f"{rel(fs)}: select_frames.py --{opt}")
    put("hop.sel.delta", float(re.search(r"delta < ([\d.]+) A", txt).group(1)), "{:.1f}", f"{rel(fs)}: sharing criterion (delta)")
    word("hop.sel.ncom", len(re.search(r'models="([^"]+)"', txt).group(1).split()), f"{rel(fs)}: committee models")
    lab = sorted((KC2 / "al" / "cluster_hop1" / "lab").glob("*_omol-0.extxyz"))
    nfr = sum(sum(1 for line in open(f) if line.startswith("Lattice=") or "Properties=" in line) for f in lab)
    put("hop.ntraj", len(lab), "{:d}", f"{rel(KC2 / 'al' / 'cluster_hop1' / 'lab')}: files (one per student MD run)")
    put("hop.nlab", nfr, "{:d}", f"{rel(KC2 / 'al' / 'cluster_hop1' / 'lab')}: labelled frames (OMOL-0)")


# ====================================================================================================== argyrodite MD
def argy_md():
    for T in (600, 900):
        for tag, f in (("s1", KC / "runs" / "npu_argy" / f"windows_T{T}_baoab2.json"),
                       ("s2", KC / "runs" / "npu_argy" / f"windows_T{T}_baoab2_s2.json")):
            w = load(f)[0]
            s = rel(f)
            put(f"ar{T}.{tag}.ps", w["ps"], "{:.1f}", f"{s}: ps (analysed after 5 ps)")
            put(f"ar{T}.{tag}.nwin", len(w["windows"]), "{:d}", f"{s}: number of CPU windows")
            for q in ("T", "T_Li", "T_PSCl", "D_Li", "dRDF"):
                x = np.array([v[q] for v in w["windows"]])
                d = w["npu"][q] - x.mean()
                put(f"ar{T}.{tag}.{q}.d", d, "{:+.1f}" if q.startswith("T") else "{:+.2f}", f"{s}: npu.{q} - mean of windows")
                put(f"ar{T}.{tag}.{q}.z", d / x.std(ddof=1), "{:+.1f}", f"{s}: (npu.{q} - mean)/sd of windows")
            put(f"ar{T}.{tag}.dRDF.frac", float(np.mean(np.array([v['dRDF'] for v in w['windows']]) >= w["npu"]["dRDF"])) * 100,
                "{:.0f}", f"{s}: share of windows with dRDF >= npu.dRDF")
        a = load(KC / "runs" / "npu_argy" / f"analysis_T{T}_baoab2.json")["table"]
        s = rel(KC / "runs" / "npu_argy" / f"analysis_T{T}_baoab2.json")
        put(f"ar{T}.T.cpu", a["digital"]["T_mean"][0], "{:.1f}", f"{s}: table.digital.T_mean")
        put(f"ar{T}.T.tea", a["teacher"]["T_mean"][0], "{:.1f}", f"{s}: table.teacher.T_mean")
        for g, k in (("digital", "cpu"), ("teacher", "tea")):
            put(f"ar{T}.D.{k}", a[g]["D_Li"][0] * 1e6, "{:.1f}", f"{s}: table.{g}.D_Li (1e-6 cm2/s)")
            put(f"ar{T}.D.{k}.se", a[g]["D_Li"][1] * 1e6, "{:.1f}", f"{s}: table.{g}.D_Li[1]")
        put(f"ar{T}.dRDF.cpu.tea", a["digital"]["dRDF_vs_teacher"], "{:.3f}", f"{s}: table.digital.dRDF_vs_teacher")
        r = a["digital"]["dRDF_runs_vs_digital"]
        put(f"ar{T}.dRDF.runs.lo", min(r), "{:.3f}", f"{s}: min of table.digital.dRDF_runs_vs_digital")
        put(f"ar{T}.dRDF.runs.hi", max(r), "{:.3f}", f"{s}: max of the same")
        w = load(KC / "runs" / "npu_argy" / f"windows_T{T}_baoab2.json")[0]
        put(f"ar{T}.D.win", float(np.mean([v["D_Li"] for v in w["windows"]])) * 10, "{:.1f}",
            f"{rel(KC / 'runs' / 'npu_argy' / f'windows_T{T}_baoab2.json')}: mean of windows D_Li (1e-6 cm2/s; fit from 2 ps to half the window)")
        fr_ = PM / "results" / "mlip" / "argy_msd_fit" / f"msd_fit_range_T{T}.json"
        mf = load(fr_)
        assert abs(mf["full"]["fit_from_2"]["mean"] * 1e6 - V[f"ar{T}.D.cpu"]["value"]) < 0.1  # thinned copy reproduces the stored value
        for f0 in (2, 16):
            put(f"ar{T}.D.fit{f0}", mf["full"][f"fit_from_{f0}"]["mean"] * 1e6, "{:.1f}",
                f"{rel(fr_)}: full.fit_from_{f0}.mean (CPU runs fitted from {f0} ps to half the run, 1e-6 cm2/s; photomlip/scripts/argy_msd_fit_range.py)")
    put("ar.win.fit.hi", V["ar600.s1.ps"]["value"] / 2, "{:.0f}", "ar600.s1.ps / 2 (end of the MSD fit in a window, ps)")
    put("ar.full.fit.hi", 95 / 2, "{:.0f}", "half of the 95 ps analysed per 100-ps CPU run (end of the MSD fit, ps)")
    # largest |z| over all argyrodite processor comparisons
    zs = {k: abs(v["value"]) for k, v in V.items() if k.startswith("ar") and k.endswith(".z") and ".s" in k and "dRDF" not in k}
    kmax = max(zs, key=zs.get)
    put("ar.zmax", zs[kmax], "{:.1f}", f"max |z| over ar*.s*.*.z ({kmax})")
    put("ar.zmax.key", None, kmax.replace(".z", ""), "key of ar.zmax")


# ====================================================================================================== reaction
def pmf(d, cv):
    d = pathlib.Path(str(d).format(cv=cv))
    r = load(d if d.suffix == ".json" else d / f"pmf_{cv}.json")
    f = lambda v: np.array([np.nan if x is None else x for x in v], float)
    return np.array(r["centres"], float), f(r["F_eV"]), f(r["err_eV"])


def pmf_cmp(ref, run, cv, fmax=0.8):
    """as scripts/peropyrene/pmf_table.py: shape difference (mean offset removed) over bins below fmax in the reference"""
    _, F0, e0 = pmf(ref, cv)
    _, F, e = pmf(run, cv)
    ok = np.isfinite(F0) & np.isfinite(F) & (F0 - np.nanmin(F0) < fmax) & np.isfinite(e0) & np.isfinite(e)
    d = F[ok] - F0[ok]
    d -= d.mean()
    z = d / np.sqrt(e0[ok] ** 2 + e[ok] ** 2)
    return 1000 * float(np.sqrt(np.mean(d ** 2))), 1000 * float(np.abs(d).max()), float(np.sqrt(np.mean(z ** 2))), int(ok.sum())


def Tkin(d):
    T = np.concatenate([np.load(f)["T_kin"].mean(1) for f in sorted(pathlib.Path(d).glob("steps_*.npz"))])
    b = np.array_split(T, 20)
    return T.mean(), np.std([x.mean() for x in b], ddof=1) / np.sqrt(len(b))


def reaction():
    R = PM / "results" / "mlip"
    ex4 = PM / "runs" / "perop_usb_invr4_cos2L_ep800_exact"
    ex3 = PM / "runs" / "perop_usb_invr3_cos2L_ep800_exact"
    tea = KC / "runs" / "perop_dist_T500_baoab"
    # independent runs pooled per window (photomlip/scripts/peropyrene/pmf_seeds.py, errors from the spread between
    # runs): the processor against the CPU reference with the same seeds, the student (all seeds) against the teacher
    # (all seeds along the torsion, the single reference run along the forming bond)
    SD = R / "perop_seeds"
    npu_pooled = (SD / "pmf_torsion_npu.json").exists()
    cases = {"md": (SD / "pmf_{cv}_cpu_npuseeds.json", SD / "pmf_{cv}_npu.json") if npu_pooled else
                   (ex4, R / "dl_20261113" / "perop_usb_npu_perop_2L_r4_gc_split3"),
             "nogc": (ex3, R / "perop_npu" / "dl_20261109" / "perop_usb_npu_perop_2L"),
             "gc": (ex3, R / "perop_npu" / "dl_20261109" / "perop_usb_npu_perop_2L_gc"),
             "tea": (SD / "pmf_torsion_teacher.json", SD / "pmf_{cv}_cpu.json")}
    for k, (ref, run) in cases.items():
        for cv, c in (("torsion", "tors"), ("dform_cis", "ring")):
            r0 = tea if (k == "tea" and cv == "dform_cis") else ref
            rms, mx, z, n = pmf_cmp(r0, run, cv)
            fmt_rel = lambda x: rel(pathlib.Path(str(x).format(cv=cv)))
            src = f"pmf of {fmt_rel(run)} vs {fmt_rel(r0)} (wham.py / pmf_seeds.py; shape difference over bins below 0.8 eV, as pmf_table.py)"
            put(f"re.{k}.{c}.rms", rms, "{:.1f}" if rms < 10 else "{:.0f}", src)
            put(f"re.{k}.{c}.max", mx, "{:.0f}", src)
            put(f"re.{k}.{c}.z", z, "{:.1f}", src + "; rms of difference / combined block error")
    # beyond 160 deg single 15-ps windows stay in the twisted or in the planar (quinoidal) form of the E isomer: spread of
    # the per-seed torsion profiles (aligned to the pooled one over the bins below 0.8 eV) between 160 and 200 deg
    for who in ("teacher", "cpu"):
        f = SD / f"pmf_torsion_{who}.json"
        P = load(f)
        c = np.array(P["centres"])
        Fs = np.array([[np.nan if x is None else x for x in v] for v in P["F_seeds_eV"]])
        F = np.array([np.nan if x is None else x for x in P["F_eV"]])
        ok = np.all(np.isfinite(Fs), 0) & np.isfinite(F) & (F < 0.8)
        A = Fs - (Fs[:, ok] - F[ok]).mean(1, keepdims=True)
        hi = ok & (c > 160) & (c < 200)
        put(f"re.tors.spread.{who}", 1000 * float((A[:, hi].max(0) - A[:, hi].min(0)).max()), "{:.0f}",
            f"{rel(f)}: largest range over the seeds of the aligned per-seed profiles between 160 and 200 deg (meV)")
        word(f"re.nseeds.{who}", P["n_seeds"], f"{rel(f)}: n_seeds (independent runs per window)")
    if npu_pooled:
        word("re.nseeds.npu", load(SD / "pmf_torsion_npu.json")["n_seeds"], f"{rel(SD / 'pmf_torsion_npu.json')}: n_seeds")
        # the smooth torsion deviation of the processor: per pair of runs with the same seed, the difference of the per-run
        # profiles (mean offset removed over the bins of pmf_cmp) projected on the pooled difference; the text says it has
        # the same sign in every pair
        Pn, Pc = load(SD / "pmf_torsion_npu.json"), load(SD / "pmf_torsion_cpu_npuseeds.json")
        g = lambda v: np.array([np.nan if x is None else x for x in v], float)
        Fn, Fc, en, ec = g(Pn["F_eV"]), g(Pc["F_eV"]), g(Pn["err_eV"]), g(Pc["err_eV"])
        Sn, Sc = np.array([g(v) for v in Pn["F_seeds_eV"]]), np.array([g(v) for v in Pc["F_seeds_eV"]])
        ok = (np.isfinite(Fn) & np.isfinite(Fc) & np.isfinite(en) & np.isfinite(ec) & (Fc - np.nanmin(Fc) < 0.8)
              & np.all(np.isfinite(Sn - Sc), 0))
        dp = (Fn - Fc)[ok] - (Fn - Fc)[ok].mean()
        dk = (Sn - Sc)[:, ok] - (Sn - Sc)[:, ok].mean(1, keepdims=True)
        nsame = int(((dk @ dp) > 0).sum())
        assert nsame == len(dk), f"torsion deviation has the same sign in only {nsame} of {len(dk)} pairs (text says every pair)"
        put("re.md.tors.psign", 2 * 0.5 ** len(dk), "{:.3f}", "two-sided sign test: 2 x 0.5^n for the same sign in all n pairs")
        word("re.md.tors.nsame", nsame, f"{rel(SD / 'pmf_torsion_npu.json')} vs pmf_torsion_cpu_npuseeds.json: pairs of runs "
             "whose per-run profile difference projects positively on the pooled difference (text: 'in every pair')")
    # temperatures under the thermostat (24 molecules, steps_*.npz), processor minus CPU reference. With the processor seeds
    # pooled: mean over the seeds of the difference to the CPU run with the same seed (same random numbers), error = standard
    # error of that mean over the seeds
    if npu_pooled:
        npu_s = sorted(NM3.glob("perop_usb_npu_perop_2L_r4_gc_split3_s*/"))
        pairs = [(NM / "perop_usb_npu_perop_2L_r4_gc_split3", ex4)] + [
            (d, PM / "runs" / f"perop_usb_invr4_cos2L_ep800_exact_{d.name.rsplit('_', 1)[1]}") for d in npu_s]
        dT = [Tkin(a)[0] - Tkin(b)[0] for a, b in pairs]
        src = (f"{rel(NM)}/perop_usb_npu_perop_2L_r4_gc_split3 and {rel(NM3)}/..._s<seed> ({len(pairs)} runs) minus "
               f"{rel(ex4)}{{,_s<seed>}}: mean T_kin per run, paired by seed")
        assert load(SD / "pmf_torsion_npu.json")["n_seeds"] == len(pairs)
        put("re.dT.split", float(np.mean(dT)), "{:+.1f}", src + "; mean over seeds")
        put("re.dT.split.se", float(np.std(dT, ddof=1) / np.sqrt(len(dT))), "{:.1f}", src + "; standard error over seeds")
    for k, run, ref in (("split", None if npu_pooled else NM / "perop_usb_npu_perop_2L_r4_gc_split3", ex4),
                        ("full", NM / "perop_usb_npu_perop_2L_r4_gc", ex4),
                        ("n1", PM / "runs" / "perop_lgv_invr4_2L_n1", ex4), ("w1", PM / "runs" / "perop_lgv_invr4_2L_w1", ex4),
                        ("b9", PM / "runs" / "perop_lgv_invr4_2L_b9", ex4)):
        if run is None:
            continue
        (t1, e1), (t0, e0) = Tkin(run), Tkin(ref)
        src = f"{rel(run)}/steps_*.npz minus {rel(ref)}/steps_*.npz: mean T_kin, block errors (20 blocks)"
        put(f"re.dT.{k}", t1 - t0, "{:+.1f}", src)
        put(f"re.dT.{k}.se", math.hypot(e1, e0), "{:.1f}", src)
    a = load(PM / "runs" / "perop_usb_invr4_cos2L_ep800_exact" / "meta_00.json")["args"]
    put("re.us.ps", a.get("ps"), "{:.0f}", f"{rel(ex4)}/meta_00.json: args.ps")
    # window counts from files that are read (and part of the published bundle); where the trajectories are present,
    # they must agree with the number of window trajectories
    nwin = load(ex4 / "meta_00.json")["n_molecules"]
    ntors = len(load(PM / "results" / "mlip" / "perop_seeds" / "pmf_torsion_cpu.json")["n_frames"][0])
    if list(ex4.glob("*.extxyz")):
        assert (nwin, ntors) == (len(list(ex4.glob("*.extxyz"))), len(list(ex4.glob("tors_*.extxyz"))))
    put("re.us.nwin", nwin, "{:d}", f"{rel(ex4)}/meta_00.json: n_molecules (one molecule per window)")
    put("re.us.ntors", ntors, "{:d}", "photomlip/results/mlip/perop_seeds/pmf_torsion_cpu.json: number of torsion windows (n_frames per run)")


def nve():
    f = FIGDATA / "perop_nve_2L_r4.json"
    d = {r["run"].split("/")[-1]: r for r in load(f)}
    s = f"{rel(f)} (scripts/peropyrene/nve_drift_us.py on the runs named in it)"
    for k, n in (("full", "perop_nve_npu_2L_r4_backend"), ("host", "perop_nve_npu_2L_r4_host"), ("split", "perop_nve_npu_2L_r4_split3"),
                 ("n1", "perop_nve_invr4_2L_n1"), ("w1", "perop_nve_invr4_2L_w1"), ("b9", "perop_nve_invr4_2L_b9")):
        put(f"nve.{k}", d[n]["dT_drift"], "{:.1f}", f"{s}: {n}.dT_drift")
        put(f"nve.{k}.se", d[n]["dT_drift_se"], "{:.1f}", f"{s}: {n}.dT_drift_se")
    put("nve.nmol", d["perop_nve_npu_2L_r4_backend"]["n_mol"], "{:d}", f"{s}: n_mol")
    put("nve.ps", d["perop_nve_npu_2L_r4_backend"]["ps"], "{:.1f}", f"{s}: ps")
    fi = PM / "runs" / "invr4_cos2L_ep800" / "static_inject_H.json"
    si = load(fi)["results"]["runs/invr4_cos2L_ep800/model.pt"]
    for k, b in (("n1", "noise:0.01"), ("w1", "weights:0.01"), ("b9", "bits:9")):
        put(f"nve.{k}.F", si[f"backend/inject:{b}"]["F"], "{:.0f}", f"{rel(fi)}: backend/inject:{b}.F")
    # heating grows with the square of the force error, so each heating is divided by the square of its added force error
    per = {k: V[f"nve.{k}"]["value"] / V[f"nve.{k}.F"]["value"] ** 2 for k in ("n1", "w1", "b9")}
    hw = V["nve.full"]["value"] / V["st.re.H"]["value"] ** 2
    put("nve.ratio.lo", hw / max(per.values()), "{:.1f}", "(nve.full/st.re.H^2) / max over error models of nve.x/nve.x.F^2")
    put("nve.ratio.hi", hw / min(per.values()), "{:.1f}", "(nve.full/st.re.H^2) / min over error models of nve.x/nve.x.F^2")
    # local descriptors: energy drift of the NVE runs on the processor (scripts/nve_drift.py --friction 0.01, run locally)
    fl = RAW / "workstation_20261120" / "nve_drift" / "nve_local_2L.json"  # cluster runs of the adopted student (queue 12)
    dl = load(fl)
    put("nve.loc.max", max(r["dT_langevin_K"] for r in dl), "{:.1f}",
        f"{rel(fl)}: max of dT_langevin_K over {', '.join(r['run'].split('/')[-1] for r in dl)} (photomlip/scripts/nve_drift.py)")
    put("nve.loc.n", len(dl), "{:d}", f"{rel(fl)}: number of runs")


# ====================================================================================================== tolerance
LEVEL_NAME = {"noise": "random noise", "weights": "fixed weight error", "bits": "fixed point", "gain": "common gain"}


def sweep(d):
    a = load(d / "analysis.json")
    out = {}
    for g, row in a["table"].items():
        if not g.startswith("inject:"):
            continue
        _, mode, lev = g.split(":")
        f = glob.glob(str(d / "static" / f"e2_static_inject_{mode}_{lev}_projbe_*" / "summary.json"))
        out.setdefault(mode, []).append((float(lev), load(f[0])["A"]["vs_digital"]["F"] if f else np.nan, row))
    return out, a["table"]["digital"], a["groups"]["digital"]


def tolerance():
    for sysk, d, argy in (("cl", KC2 / "runs" / "precision_H_2L_hop1_baoab", False), ("ar", KC / "runs" / "precision_argy_H_2L_ep300_baoab", True),
                          ("cl1L", KC / "runs" / "precision_H_1L_raw_baoab", False), ("ar1L", KC / "runs" / "precision_argy_H_1L_ep300_baoab", True)):
        sw, dig, runs = sweep(d)
        s = rel(d)
        if argy:
            band = max(dig["dRDF_runs_vs_digital"])
        else:
            n = np.array([r["n_OO"] for r in runs])
            band = 2 * n.std(ddof=1) / 2
        put(f"tol.{sysk}.nruns.cpu", dig["n"], "{:d}", f"{s}/analysis.json: table.digital.n")
        for mode, rows in sw.items():
            rows.sort(key=lambda r: abs(r[0]) if mode != "bits" else -r[0])  # increasing error (bits: decreasing)
            passed = []
            for lev, F, r in rows:
                if r.get("T_mean") is None or r.get("blowups", 0):
                    passed.append(False)
                    continue
                dT = r["T_mean"][0] - dig["T_mean"][0]
                ok = abs(dT) <= 3.0
                if argy:
                    ok = ok and r["dRDF_vs_digital"] <= band
                else:
                    ok = ok and abs(r["n_OO"][0] - dig["n_OO"][0]) <= 2 * math.hypot(r["n_OO"][1], dig["n_OO"][1])
                passed.append(ok)
            # onset of persistent failure: the smallest level from which all larger levels fail; tolerated = the level below
            k = len(rows)
            while k > 0 and not passed[k - 1]:
                k -= 1
            ok_level, ok_F = (rows[k - 1][0], rows[k - 1][1]) if k > 0 else (None, None)
            lv = (f"{ok_level:.0f}" if mode == "bits" else f"{abs(ok_level) * 100:g}") if ok_level is not None else "none"
            put(f"tol.{sysk}.{mode}.level", None if ok_level is None else ok_level, lv,
                f"{s}/analysis.json: largest level with |dT| <= 3 K and {'dRDF <= largest single-run dRDF of the CPU runs' if argy else '|dn_OO| <= 2 combined standard errors'}, all larger levels fail (onset of persistent failure)")
            put(f"tol.{sysk}.{mode}.F", ok_F, "{:.1f}", f"{s}/static/e2_static_inject_{mode}_<level>_projbe_*/summary.json: A.vs_digital.F at that level")
    lims = [V[f"tol.{k}.{m}.F"]["value"] for k in ("cl", "ar") for m in ("noise", "weights", "bits", "gain") if V[f"tol.{k}.{m}.F"]["value"]]
    put("tol.F.lo", min(lims), "{:.0f}", "min of tol.{cl,ar}.*.F")
    put("tol.F.hi", max(lims), "{:.0f}", "max of tol.{cl,ar}.*.F")
    # processor's random error relative to the tolerated random noise
    put("tol.noise.ratio.lo", V["tol.cl.noise.level"]["value"] * 100 / V["emu.rnd"]["value"], "{:.1f}", "tol.cl.noise.level / emu.rnd")
    put("tol.noise.ratio.hi", V["tol.ar.noise.level"]["value"] * 100 / V["emu.rnd"]["value"], "{:.0f}", "tol.ar.noise.level / emu.rnd")
    # ranges over the two-layer students, as quoted in the abstract and the discussion
    for key, mode, scale, fmt in (("sys", "weights", 100, "{:g}"), ("rnd", "noise", 100, "{:g}"), ("gain", "gain", 100, "{:g}"),
                                  ("bits", "bits", 1, "{:.0f}")):
        lv = [abs(V[f"tol.{k}.{mode}.level"]["value"]) * scale for k in ("cl", "ar")]
        put(f"tol.{key}.lo", min(lv), fmt, f"min of tol.cl.{mode}.level, tol.ar.{mode}.level")
        put(f"tol.{key}.hi", max(lv), fmt, f"max of tol.cl.{mode}.level, tol.ar.{mode}.level")
        lo, hi = V[f"tol.{key}.lo"]["text"], V[f"tol.{key}.hi"]["text"]
        put(f"tol.{key}.rng", None, lo if lo == hi else f"{lo}--{hi}", f"tol.{key}.lo--tol.{key}.hi (one value if equal)")


# ====================================================================================================== FlashMD
def flashmd():
    d = KC / "runs" / "flashmd_stack_T600"
    a = load(d / "analysis.json")
    t, g = a["table"], a["groups"]
    s = rel(d / "analysis.json")
    T0 = t["digital"]["T_mean"][0]
    put("fm.T.exact", T0, "{:.1f}", f"{s}: table.digital.T_mean (exact FlashMD, the reference group)")
    put("fm.T.tea", t["teacher"]["T_mean"][0], "{:.1f}", f"{s}: table.teacher.T_mean")
    put("fm.n.exact", t["digital"]["n"], "{:d}", f"{s}: table.digital.n")
    put("fm.D.exact", t["digital"]["D_Li"][0] * 1e6, "{:.2f}", f"{s}: table.digital.D_Li")
    put("fm.D.tea", t["teacher"]["D_Li"][0] * 1e6, "{:.2f}", f"{s}: table.teacher.D_Li")
    put("fm.D.rel", (t["digital"]["D_Li"][0] / t["teacher"]["D_Li"][0] - 1) * 100, "{:+.0f}", f"{s}: D_Li exact/teacher - 1")
    put("fm.dRDF.tea", t["teacher"]["dRDF_vs_digital"], "{:.3f}", f"{s}: table.teacher.dRDF_vs_digital")
    put("fm.dRDF.runs", np.mean(t["digital"]["dRDF_runs_vs_digital"]), "{:.3f}", f"{s}: mean of table.digital.dRDF_runs_vs_digital")
    for k, lab in (("noise:0.01", "n1"), ("noise:0.02", "n2"), ("noise:0.04", "n4"), ("weights:0.0025", "w025"), ("weights:0.005", "w05"),
                   ("weights:0.01", "w1"), ("weights:0.02", "w2"), ("weights:0.04", "w4"), ("gain:-0.0005", "g005"),
                   ("gain:-0.001", "g01"), ("gain:-0.002", "g02"), ("gain:-0.004", "g04"),
                   ("weights:0.008,noise:0.004", "mix"), ("weights:0.008,noise:0.004,gain:-0.0001", "mixg")):
        r = t[f"flashmd+{k}"]
        put(f"fm.{lab}.dT", r["T_mean"][0] - T0, "{:+.1f}" if abs(r["T_mean"][0] - T0) < 10 else "{:+.0f}", f"{s}: table['flashmd+{k}'].T_mean - exact")
        put(f"fm.{lab}.se", r["T_mean"][1], "{:.0f}", f"{s}: table['flashmd+{k}'].T_mean[1] (SE over runs)")
        put(f"fm.{lab}.n", r["n"], "{:d}", f"{s}: table['flashmd+{k}'].n")
    mix = sorted(x["T_mean"] - T0 for x in g["flashmd+weights:0.008,noise:0.004"])
    put("fm.mix.min1", mix[0], "{:+.0f}", f"{s}: groups[mix] T_mean - exact, lowest")
    put("fm.mix.min2", mix[1], "{:+.0f}", f"{s}: second lowest")
    put("fm.mix.rest", max(abs(x) for x in mix[2:]), "{:.0f}", f"{s}: largest |dT| of the other runs")
    put("fm.slope", np.polyfit([-0.05, -0.1, -0.2, -0.4], [V[f"fm.{k}.dT"]["value"] for k in ("g005", "g01", "g02", "g04")], 1)[0] * 0.1,
        "{:.0f}", "linear fit of fm.g*.dT against the gain (%), K per 0.1 %")
    # requirements for a temperature shift below FM_TARGET K, by linear extrapolation
    put("fm.target", FM_TARGET, "{:d}", "criterion: constant FM_TARGET in this script")
    put("fm.req.gain", FM_TARGET / abs(V["fm.slope"]["value"]) * 0.1, "{:.2f}", f"{FM_TARGET} K / |fm.slope| x 0.1 % (residual gain, %)")
    put("fm.req.w", FM_TARGET / abs(V["fm.w025.dT"]["value"]) * 0.25, "{:.1f}", f"{FM_TARGET} K / |fm.w025.dT| x 0.25 % (fixed weight error, %)")
    nm = {(m["n_matrices_injected"], m["n_weights_injected"]) for m in map(load, d.glob("*/meta.json")) if m["n_matrices_injected"]}
    assert len(nm) == 1, nm
    (nmat, nw), = nm
    put("fm.nmat", nmat, "{:d}", f"{rel(d)}/*/meta.json: n_matrices_injected (same in all runs with errors)")
    put("fm.nw", nw / 1e6, "{:.1f}", f"{rel(d)}/*/meta.json: n_weights_injected / 1e6")
    # the two-layer student under the same error models (argyrodite sweep, BAOAB)
    ds = KC / "runs" / "precision_argy_H_2L_ep300_baoab" / "analysis.json"
    st = load(ds)["table"]
    T1 = st["digital"]["T_mean"][0]
    for k, lab in (("noise:0.01", "n1"), ("noise:0.02", "n2"), ("noise:0.04", "n4"), ("weights:0.01", "w1"), ("weights:0.02", "w2"),
                   ("weights:0.04", "w4"), ("gain:-0.004", "g04")):
        put(f"fm.stu.{lab}.dT", st[f"inject:{k}"]["T_mean"][0] - T1, "{:+.1f}", f"{rel(ds)}: table['inject:{k}'].T_mean - digital")
    put("fm.stu.sys.max", max(abs(V[f"fm.stu.{k}.dT"]["value"]) for k in ("w1", "w2", "w4", "g04")), "{:.1f}",
        "max |dT| of fm.stu.{w1,w2,w4,g04}")


def flashmd_tau():
    """thermostat time constant (gpu_cluster job 56488, runs/flashmd_tau/tau*/analysis.json; 100 fs from runs/flashmd_stack_T600)"""
    rows = []
    for tau in (25, 50, 100, 200, 400):
        f = KC / "runs" / ("flashmd_stack_T600" if tau == 100 else f"flashmd_tau/tau{tau}") / "analysis.json"
        if not f.exists():
            continue
        t = load(f)["table"]
        T0 = t["digital"]["T_mean"][0]
        for k, lab in (("gain:-0.001", "g01"), ("weights:0.008,noise:0.004", "mix")):
            r = t[f"flashmd+{k}"]
            put(f"fm.tau{tau}.{lab}.dT", r["T_mean"][0] - T0, "{:+.1f}" if abs(r["T_mean"][0] - T0) < 10 else "{:+.0f}",
                f"{rel(f)}: table['flashmd+{k}'].T_mean - table.digital.T_mean")
            put(f"fm.tau{tau}.{lab}.se", math.hypot(r["T_mean"][1], t["digital"]["T_mean"][1]), "{:.1f}", f"{rel(f)}: quadrature sum of the SEs")
        put(f"fm.tau{tau}.D", t["digital"]["D_Li"][0] * 1e6, "{:.2f}", f"{rel(f)}: table.digital.D_Li (exact FlashMD at this time constant)")
        put(f"fm.tau{tau}.D.se", t["digital"]["D_Li"][1] * 1e6, "{:.2f}", f"{rel(f)}: table.digital.D_Li[1] (SE over runs)")
        if tau == 25:  # the processor's error mix with a tight thermostat: diffusion, structure, gain requirement
            r = t["flashmd+weights:0.008,noise:0.004"]
            put("fm.tau25.mix.D", r["D_Li"][0] * 1e6, "{:.2f}", f"{rel(f)}: table['flashmd+weights:0.008,noise:0.004'].D_Li")
            put("fm.tau25.mix.D.se", r["D_Li"][1] * 1e6, "{:.2f}", f"{rel(f)}: same, D_Li[1] (SE over runs)")
            put("fm.tau25.mix.dRDF", r["dRDF_vs_digital"], "{:.4f}", f"{rel(f)}: same, dRDF_vs_digital (half L1)")
            put("fm.tau25.dRDF.runs", max(t["digital"]["dRDF_runs_vs_digital"]), "{:.4f}",
                f"{rel(f)}: max of table.digital.dRDF_runs_vs_digital (single exact runs against their mean)")
            put("fm.req.gain25", FM_TARGET / abs(V["fm.tau25.g01.dT"]["value"]) * 0.1, "{:.2f}",
                f"{FM_TARGET} K / |fm.tau25.g01.dT| x 0.1 % (residual gain, %, 25 fs time constant)")
        rows.append((tau, V[f"fm.tau{tau}.g01.dT"]["value"]))
    if len(rows) >= 3:
        x, y = np.array(rows).T
        put("fm.tau.slope", np.sum(x * y) / np.sum(x * x) * 100, "{:.0f}", "least-squares slope through the origin of fm.tau*.g01.dT against the time constant, K per 100 fs")


def photonic_cosine_md():
    """8-hour BAOAB runs with the phase-averaged photonic cosine (B6), against CPU references of the same student"""
    for k, f, lg, run in (("1L", KC / "runs" / "npu_cluster" / "pooled_pathB6_1L_b6.json", KC / "logs" / "cluster_final_ref-56491.out",
                           "cluster_final_npu_pathB6_baoab"),
                          ("2L", KC2 / "runs" / "npu_cluster" / "pooled_pathB6_2Lhop1_b6.json", KC2 / "logs" / "cluster_npu_analysis-59727.out",
                           "cluster_2L_hop1_npu_H_B6_baoab")):
        if not f.exists():
            continue
        P = load(f)
        t = P["table"]
        s = rel(f)
        put(f"pcmd.{k}.dT", t["npu"]["T"][0] - t["digital"]["T"][0], "{:+.1f}", f"{s}: table.npu.T - table.digital.T")
        put(f"pcmd.{k}.dT.se", math.hypot(t["npu"]["T"][1], t["digital"]["T"][1]), "{:.1f}", f"{s}: quadrature sum")
        put(f"pcmd.{k}.dOO", t["npu"]["dOO_vs_digital"], "{:.3f}", f"{s}: table.npu.dOO_vs_digital")
        put(f"pcmd.{k}.dOO.p", P["dOO_null"]["p_value"], "{:.2f}", f"{s}: dOO_null.p_value")
        put(f"pcmd.{k}.nOO.npu", t["npu"]["n_OO"][0], "{:.2f}", f"{s}: table.npu.n_OO")
        put(f"pcmd.{k}.nOO.cpu", t["digital"]["n_OO"][0], "{:.2f}", f"{s}: table.digital.n_OO")
        B = P["blocks"]
        put(f"pcmd.{k}.ncpu", len(P["args"]["ref"]), "{:d}", f"{s}: len(args.ref) (CPU runs of the same student)")
        word(f"pcmd.{k}.nblk", len(B["npu"]), f"{s}: len(blocks.npu)")
        put(f"pcmd.{k}.blk", P["args"]["block_ps"], "{:.0f}", f"{s}: args.block_ps")
        put(f"pcmd.{k}.nOO.p", perm_p([b["n_OO"] for b in B["npu"]], [b["n_OO"] for b in B["digital"]]), "{:.2f}",
            f"{s}: blocks; two-sided permutation test (20000 permutations, seed 0)")
        put(f"pcmd.{k}.hops.npu", t["npu"]["hops_per_ps"][0], "{:.2f}", f"{s}: table.npu.hops_per_ps")
        put(f"pcmd.{k}.hops.cpu", t["digital"]["hops_per_ps"][0], "{:.2f}", f"{s}: table.digital.hops_per_ps")
        put(f"pcmd.{k}.hops.p", perm_p([b["hops_per_ps"] for b in B["npu"]], [b["hops_per_ps"] for b in B["digital"]]), "{:.2f}",
            f"{s}: blocks; two-sided permutation test")
        txt = lg.read_text().split("== per-element temperature")[1]
        md = re.search(r"digital\s+\d+\s+([\d.]+)±([\d.]+)\s+([\d.]+)±([\d.]+)", txt)
        mn = re.search(r"npu_[AH]\s+\d+\s+([\d.]+)±([\d.]+)\s+[+-][\d.]+\s+([\d.]+)±([\d.]+)", txt)
        for el, i in (("H", 1), ("O", 3)):
            put(f"pcmd.{k}.dT.{el}", float(mn.group(i)) - float(md.group(i)), "{:+.1f}", f"{rel(lg)}: per-element temperature, npu minus digital, {el}")
        S = next(load(d / run / "summary.json") for d in (NM2, NM, KC / "runs" / "npu_cluster") if (d / run / "summary.json").exists())
        put(f"pcmd.{k}.ps", S["ps"], "{:.0f}", f"{run}/summary.json: ps")
        put(f"pcmd.{k}.calls", S["calls_per_step"], "{:.0f}", f"{run}/summary.json: calls_per_step")
        f243 = NM243 / {"1L": "drv243_cluster_final_A_B6_baoab", "2L": "drv243_cluster_2L_hop1_H_B6_baoab"}[k] / "summary.json"
        if f243.exists():  # driver 2.4.3, 5-min runs with the settings of the paper runs
            S = load(f243)
            put(f"pcmd.{k}.ms", S["ms_per_step_median"], "{:.0f}", f"{rel(f243)}: ms_per_step_median (driver 2.4.3)")
            put(f"pcmd.{k}.s", S["ms_per_step_median"] / 1000, "{:.2f}", f"{rel(f243)}: ms_per_step_median / 1000")


# ====================================================================================================== cost model, energy
def cost():
    # main text (Fig. 6): placement N, the perspective of a processor that evaluates the whole network (products,
    # periodic nonlinearity, elementwise product; one call per pass and element), the CPU keeping the descriptor part.
    # Supplementary Note 8 (Supplementary Fig. 6): placement F, full matrix offload as run (6 calls per element, cos/sin
    # and the elementwise product on the CPU). Both from the same CPU times and rates.
    fb = PM / "results" / "mlip" / "breakeven_2L_v2" / "breakeven.json"
    B = load(fb)
    rows = {(r["case"], r["place"]): r for r in B["rows"]}
    s = f"{rel(fb)} (scripts/breakeven.py --h2 1024 --rates results/mlip/breakeven_2L/rates.json --set-K argyrodite=512; CPU times from hpc jobs 117866, 123261)"
    cases = {"cl": "cluster", "clM8": "cluster, committee of 8", "ar416": "argyrodite x8", "ar3328M8": "argyrodite 3328, committee of 8"}
    tcf = lambda x: "{:.2f}".format(x) if x < 1 else "{:.1f}".format(x)  # noqa: E731
    for k, c in cases.items():
        for pl, pre in (("N", "cost"), ("F", "cost.F")):
            r = rows[(c, pl)]
            put(f"{pre}.{k}.ceil", r["ceiling"], "{:.1f}" if r["ceiling"] < 10 else "{:.0f}", f"{s}: rows['{c}', {pl}].ceiling")
            p_ = r["parts_ms"]
            tc = V["hw.tc"]["value"] * 1e-3
            put(f"{pre}.{k}.Rstar", p_[f"mac_{pl}"] / (r["T_cpu_ms"] * 1e-3 - r["host_ms"] * 1e-3 - p_[f"n_calls_{pl}"] * tc) / 1e9,
                "{:.0f}", f"{s}: rows['{c}', {pl}]: mac / (T_cpu - host - n_calls hw.tc) (break-even throughput at today's time per call, GMAC/s)")
            put(f"{pre}.{k}.tcstar", r["tc_inf_ms"], tcf(r["tc_inf_ms"]), f"{s}: rows['{c}', {pl}].tc_inf_ms")
    put("cost.F.Rstar.lo", min(V[f"cost.F.{k}.Rstar"]["value"] for k in cases), "{:.0f}", "min of cost.F.*.Rstar")
    put("cost.F.Rstar.hi", max(V[f"cost.F.{k}.Rstar"]["value"] for k in cases), "{:.0f}", "max of cost.F.*.Rstar")
    p0 = rows[("cluster, committee of 8", "N")]["parts_ms"]
    put("cost.clM8.cos.us", p0["trig"] / 64 * 1000, "{:.0f}", f"{s}: rows['cluster, committee of 8', N].parts_ms.trig / 64 atoms (us per atom, cos and sin on one core)")
    put("cost.clM8.rest.us", p0["rest"] / 64 * 1000, "{:.0f}", f"{s}: same, parts_ms.rest / 64 (descriptor part, us per atom)")
    put("cost.trig.ns", B["rates"]["trig"] * 1e9, "{:.1f}", f"{s}: rates.trig (cos + sin per element, numpy float32, one core, ns)")
    put("cost.Rstar.lo", min(V[f"cost.{k}.Rstar"]["value"] for k in cases), "{:.0f}", "min of cost.*.Rstar")
    put("cost.Rstar.hi", max(V[f"cost.{k}.Rstar"]["value"] for k in cases), "{:.0f}", "max of cost.*.Rstar")
    for n, f in (("1", 1), ("8", 8)):  # throughput gap of one channel and of eight channels at the measured rate per channel
        put(f"cost.gap{n}.lo", V["cost.Rstar.lo"]["value"] / (f * V["hw.R"]["value"]), "{:.0f}", f"cost.Rstar.lo / ({f} x hw.R)")
        put(f"cost.gap{n}.hi", V["cost.Rstar.hi"]["value"] / (f * V["hw.R"]["value"]), "{:.0f}", f"cost.Rstar.hi / ({f} x hw.R)")
    rc = max(v for k, v in B["rates"]["rate"].items() if k.startswith("W:"))
    put("cost.Rcpu", rc / 1e9, "{:.0f}", f"{s}: max of rates.rate['W:*'] (float32 matrix product, one Xeon Platinum 8368 core)")
    put("cost.Tcpu.cl", rows[("cluster", "N")]["T_cpu_ms"], "{:.1f}", f"{s}: rows['cluster', N].T_cpu_ms")
    put("cost.Tcpu.ar", rows[("argyrodite x1", "N")]["T_cpu_ms"], "{:.1f}", f"{s}: rows['argyrodite x1', N].T_cpu_ms")
    put("cost.slow.cl", V["runs.cl.ms"]["value"] * 1000 / V["cost.Tcpu.cl"]["value"], "{:.0f}", "runs.cl.ms / cost.Tcpu.cl")
    put("cost.slow.ar", V["runs.ar600.ms"]["value"] * 1000 / V["cost.Tcpu.ar"]["value"], "{:.0f}", "runs.ar600.ms / cost.Tcpu.ar")
    fs = PM / "results" / "mlip" / "breakeven_hpc" / "step_compare.json"
    sc = {x["name"]: x for x in load(fs)}
    put("cost.Tcpu.cl1L", sc["cluster"]["T"]["full step (FastStudent)"], "{:.1f}",
        f"{rel(fs)}: cluster T['full step (FastStudent)'] (one-layer student, one Xeon core, hpc job 117866)")
    fe = PM / "results" / "mlip" / "energy_cpu2" / "energy_per_step.json"
    E = load(fe)
    r = [x for x in E["runs"] if x["cpu_path"] == "fast2" and x["copies"] == 76][0]
    put("en.cpu.node", r["J_per_step"] * 1000, "{:.0f}", f"{rel(fe)}: runs[fast2, 76 copies].J_per_step (Slurm ConsumedEnergy, hpc job {E['job']})")
    put("en.cpu.copies", r["copies"], "{:d}", f"{rel(fe)}: copies")
    put("en.cpu.single", [x for x in E["runs"] if x["cpu_path"] == "fast2" and x["copies"] == 1][0]["J_per_step"], "{:.2f}",
        f"{rel(fe)}: runs[fast2, 1 copy].J_per_step")
    npuJ = V["hw.P.load"]["value"] * V["runs.cl1L.ms"]["value"] / 1000
    put("en.npu.cl1L", npuJ, "{:.1f}", "hw.P.load x runs.cl1L.ms (card power under load times step time)")
    put("en.ratio", npuJ / r["J_per_step"], "{:.0f}", "en.npu.cl1L / en.cpu.node")
    for k, ms in (("cl", "runs.cl.ms"), ("ar", "runs.ar600.ms")):
        put(f"en.npu.{k}", V["hw.P.load"]["value"] * V[ms]["value"], "{:.0f}", f"hw.P.load x {ms}")
    # two-layer students: Slurm recorded no node energy after 2026-11-10 (raw/hpc_20261115/logs/sacct_energy_20261115.txt),
    # so node power of the one-layer run (job 120076, same node) x measured time per trajectory step (hpc job 132221)
    put("en.cpu.nodeW", r["node_W"], "{:.0f}", f"{rel(fe)}: runs[fast2, 76 copies].node_W (job {E['job']})")
    d2 = H2 / "results" / "mlip" / "energy_cpu_2L"
    for k, tag, npu in (("cl", "cluster2L", "en.npu.cl"), ("ar", "argy2L", "en.npu.ar")):
        n76, n1 = load(d2 / f"energy_{tag}_n76.json"), load(d2 / f"energy_{tag}_n1.json")
        put(f"en.cpu2L.{k}.t1", 1000 / n1["steps_per_s_per_core"], "{:.1f}",
            f"{rel(d2)}/energy_{tag}_n1.json: 1000 / steps_per_s_per_core (one copy, exact engine, hpc job 132221)")
        J = r["node_W"] * n76["wall_s"] / n76["total_steps"]
        put(f"en.cpu2L.{k}", J, "{:.2f}", f"en.cpu.nodeW x {rel(d2)}/energy_{tag}_n76.json: wall_s / total_steps (76 copies)")
        put(f"en.ratio2L.{k}", V[npu]["value"] / J, "{:.0f}", f"{npu} / en.cpu2L.{k}")


def shapes():
    """Products of one MD step on the photonic processor (Supplementary Table 3, Fig. 1f discussion): rows per call (atoms
    of one element, or the molecules of the umbrella windows), weight matrices, multiply-accumulates per step, and the
    photonic computation at the measured throughput against the measured step time; the rest of a step is the fixed time
    of the calls (and the CPU part of the step)."""
    fs = PM / "results" / "mlip" / "host_opt" / "step_compare2.json"
    S = {x["name"]: x for x in load(fs)}
    R = V["hw.R"]["value"] * 1e9
    nr = V["re.near30"]["value"]
    sysd = {"cl": (S["cluster"]["rows"], "tr.cl.D", "tr.cl.K", "tr.cl.h", "runs.cl.ms", "runs.cl.calls", 0),
            "ar": (S["argyrodite x1"]["rows"], "tr.ar.D", "tr.ar.K", "tr.ar.h", "runs.ar600.ms", "runs.ar600.calls", 0),
            "re": ([int(V["runs.re.nmol"]["value"])], "re.npairs", "tr.re.K", "tr.re.h", "runs.re.ms", "runs.re.calls", nr)}
    share = {}
    for k, (rows, D, K, h, step, calls, near) in sysd.items():
        D, K, h = V[D]["value"] - near, V[K]["value"], V[h]["value"]  # short-pair split: those pairs on the CPU
        mac = 2 * sum(rows) * (D * K + K * h + h * h)
        comp = mac / R * 1e3
        t = V[step]["value"] * 1e3
        src = (f"2 x rows x (D K + K h + h^2) with rows {rows} ({rel(fs)} for cluster and electrolyte, runs.re.nmol for the "
               f"reaction), D, K, h from the student{', minus the re.near30 short pairs' if near else ''}")
        put(f"shp.{k}.rows", None, ", ".join(str(x) for x in sorted(rows)), src)
        put(f"shp.{k}.mac", mac / 1e6, "{:.0f}", src + " (millions)")
        put(f"shp.{k}.comp", comp, "{:.0f}", f"shp.{k}.mac / hw.R (ms)")
        put(f"shp.{k}.step", t, "{:.0f}", f"{step} (ms)")
        share[k] = comp / t * 100
        put(f"shp.{k}.share", share[k], "{:.0f}", f"shp.{k}.comp / shp.{k}.step (%)")
    tcs = [V[calls]["value"] * V["hw.tc"]["value"] / (V[step]["value"] * 1e3) * 100 for (_, _, _, _, step, calls, _) in sysd.values()]
    put("shp.tc.lo", min(tcs), "{:.1f}", "min over the systems of calls per step x hw.tc / step time (%)")
    put("shp.tc.hi", max(tcs), "{:.1f}", "max of the same")
    rr = [x for k in ("cl", "ar") for x in sysd[k][0]]
    put("shp.rows.lo", min(rr), "{:d}", "min of the rows per call of cluster and electrolyte")
    put("shp.rows.hi", max(rr), "{:d}", "max of the same")
    macs = [V[f"shp.{k}.mac"]["value"] for k in sysd]
    put("shp.mac.lo", min(macs), "{:.0f}", "min of shp.*.mac")
    put("shp.mac.hi", max(macs), "{:.0f}", "max of shp.*.mac")


# ====================================================================================================== training data, teachers
def training():
    for k, d in (("cl", CL_STUDENT), ("ar", "argy_final_cos2L_K512_ep300"), ("re", "invr4_cos2L_ep800"),
                 ("ar.mlp", "argy_final_mlp_K512_ep300"), ("ar.1L", "argy_final_cos1L_K512_ep300"),
                 ("re.1L", "invr4_cos_ep800"), ("re3.mlp", "invr3_mlp_ep400"), ("re3.2L", "invr3_cos2L_ep800")):
        f = kc("runs", d, "result.json")
        r = load(f)
        put(f"tr.{k}.val", r["val"]["F_rmse"], "{:.0f}", f"{rel(f)}: val.F_rmse")
        put(f"tr.{k}.ntrain", r["n"]["train"], "{:,d}".replace(",", ","), f"{rel(f)}: n.train")
        if k in ("cl", "ar", "re"):
            a = r["args"]
            put(f"tr.{k}.K", a["K"], "{:d}", f"{rel(f)}: args.K")
            put(f"tr.{k}.h", a["h"], "{:d}", f"{rel(f)}: args.h (h2 = h by default)")
            put(f"tr.{k}.nval", r["n"]["val"], "{:d}", f"{rel(f)}: n.val")
            put(f"tr.{k}.ntest", r["n"]["test"], "{:d}", f"{rel(f)}: n.test")
            put(f"tr.{k}.epochs", a["epochs"], "{:d}", f"{rel(f)}: args.epochs")
            if a.get("r_cut"):
                put(f"tr.{k}.rcut", a["r_cut"], "{:.0f}", f"{rel(f)}: args.r_cut")
    # cluster: the four seeds of the adopted recipe (all rounds and the hop round) and the two MLP baselines on the same data
    for k, names in (("cos", [f"hop1_s{i}" for i in range(4)]), ("mlp", ["hop1_mlp_s0", "hop1_mlp_s1"])):
        fs = [kc("runs", n, "result.json") for n in names]
        v = [load(f)["val"]["F_rmse"] for f in fs]
        src = f"{rel(fs[0].parent.parent)}/{{{','.join(names)}}}/result.json: val.F_rmse"
        put(f"tr.cl.{k}.lo", min(v), "{:.0f}", src + ", min")
        put(f"tr.cl.{k}.hi", max(v), "{:.0f}", src + ", max")
        assert len({str({a: b for a, b in load(f)["args"].items() if a not in ("seed", "out", "device")}) for f in fs}) == 1, k
    for k in ("ntrain",):
        for s in ("cl", "ar", "re", "re3.2L"):
            V[f"tr.{s}.{k}"]["text"] = f"{int(V[f'tr.{s}.{k}']['value']):,}".replace(",", "\\,")
    fe = KC / "runs" / "perop_ft2_f32" / "eval.json"
    e = load(fe)["splits"]["test"]
    dft, ft, fo = e["DFT_landscape"]["key"], e["ft2"]["landscape"]["key"], e["foundation"]["landscape"]["key"]
    s = rel(fe)
    put("te.dft.tors", dft["torsion_barrier"], "{:.3f}", f"{s}: splits.test.DFT_landscape.key.torsion_barrier (eV)")
    put("te.ft.tors", ft["torsion_barrier"], "{:.3f}", f"{s}: splits.test.ft2.landscape.key.torsion_barrier")
    put("te.fo.tors", fo["torsion_barrier"], "{:.2f}", f"{s}: splits.test.foundation.landscape.key.torsion_barrier")
    put("te.dft.ring", dft["ring_closure_TS"], "{:.3f}", f"{s}: DFT_landscape.key.ring_closure_TS")
    put("te.ft.ring", ft["ring_closure_TS"], "{:.3f}", f"{s}: ft2.landscape.key.ring_closure_TS")
    put("te.ft.prod", max(abs(ft[k] - dft[k]) for k in ("Z", "cis", "trans", "planar_E")), "{:.3f}",
        f"{s}: max |ft2 - DFT| over Z, cis, trans, planar_E")
    put("te.ft.F", e["ft2"]["groups"]["all"]["F_rmse_meV_A"], "{:.0f}", f"{s}: ft2.groups.all.F_rmse_meV_A")
    put("te.fo.F", e["foundation"]["groups"]["all"]["F_rmse_meV_A"], "{:.0f}", f"{s}: foundation.groups.all.F_rmse_meV_A")
    fd = KC / "data" / "peropyrene" / "ft2" / "summary.json"
    d = load(fd)
    put("te.ft.ntrain", d["train"]["n"], "{:d}", f"{rel(fd)}: train.n")
    put("te.ft.ntest", d["test"]["n"], "{:d}", f"{rel(fd)}: test.n")
    spin_projection()
    al_rounds()


def spin_projection():
    """Broken-symmetry vs Yamaguchi spin-projected density-functional barriers of the reaction, on the definitions of
    scripts/peropyrene/eval_teacher.py (relative to the twisted E isomer; torsion barrier = highest relaxed-scan frame
    between 60 and 140 degrees, ring-closure transition state = highest frame of the cis NEB)."""
    f = H2 / "runs" / "perop_dft" / "dft.jsonl"
    R = {r["name"]: r for r in map(json.loads, f.read_text().splitlines())}

    def bs(r):
        return r["E_singlet"]

    def ap(r):  # Yamaguchi: E_AP = E_BS + (E_BS - E_T) <S2>_BS / (<S2>_T - <S2>_BS); closed-shell frames unchanged
        if r["singlet"] == "rks" or r["S2_bs"] < 1e-4:
            return r["E_singlet"]
        return r["E_bs"] + (r["E_bs"] - r["E_triplet"]) * r["S2_bs"] / (r["S2_triplet"] - r["S2_bs"])

    scan = [n for n in R if n.startswith("scan_") and 60 <= float(n[5:]) <= 140]
    neb = [n for n in R if n.startswith("neb_cis_")]
    s = (f"{rel(f)} (hpc jobs 121676/121677, scripts/peropyrene/dft_check.py): E_singlet (broken symmetry) and "
         f"Yamaguchi projection with E_triplet, S2_bs, S2_triplet")
    for lab, fn in (("bs", bs), ("ap", ap)):
        put(f"te.sp.tors.{lab}", max(fn(R[n]) for n in scan) - fn(R["Etw"]), "{:.2f}",
            f"{s}: max over scan frames 60-140 deg minus Etw ({lab})")
        put(f"te.sp.ring.{lab}", max(fn(R[n]) for n in neb) - fn(R["Etw"]), "{:.2f}",
            f"{s}: max over neb_cis frames minus Etw ({lab})")
    put("te.sp.s2.max", max(R[n]["S2_bs"] for n in scan), "{:.2f}", f"{s}: max S2_bs over the scan frames 60-140 deg")


def al_rounds():
    """On-policy rounds whose teacher labels are in the training set of each paper student: committee rounds
    (al/<system>/rNN, scripts/active_learning.py) and single-student rounds (data/cluster_rN, scripts/round1c_cluster.sh)."""
    def rounds(g):  # al/cluster/r0[1-6]/... -> al/cluster/r01 ... al/cluster/r06
        m = re.match(r"(al/\w+)/r(\d*)(?:\[(\d)-(\d)\])?/", g)
        if not m:
            return []
        if m.group(3) is None:
            return [f"{m.group(1)}/r{m.group(2)}"]
        return [f"{m.group(1)}/r{m.group(2)}{i}" for i in range(int(m.group(3)), int(m.group(4)) + 1)]

    for k, d in (("cl", CL_STUDENT), ("ar", "argy_final_cos2L_K512_ep300")):
        f = kc("runs", d, "result.json")
        a = load(f)["args"]
        com = sorted({r for g in a.get("train_only") or [] for r in rounds(g)})
        one = sorted({m.group(1) for g in a.get("train_only") or [] if (m := re.match(r"(data/\w+_r\d+)/", g))})
        hop = sorted({m.group(1) for g in a.get("train_only") or [] if (m := re.match(r"(al/\w+_hop\d+)/", g))})
        src = f"{rel(f)}: args.train_only"
        word(f"al.{k}.committee", len(com), f"{src}: distinct committee rounds {com}")
        word(f"al.{k}.single", len(one), f"{src}: distinct single-student rounds {one}")
        word(f"al.{k}.hop", len(hop), f"{src}: rounds targeted at proton sharing {hop}")
        word(f"al.{k}.rounds", len(com) + len(one) + len(hop), f"{src}: committee + single-student + targeted rounds")
    for k, sysd in (("cl", "cluster"), ("ar", "argyrodite")):
        rs = sorted(glob.glob(str(H2 / "al" / sysd / "r*" / "summary.json")))
        src = f"{rel(H2 / 'al' / sysd)}/r*/summary.json"
        put(f"al.{k}.run", len(rs), "{:d}", f"{src}: rounds run with labels")
        S = [load(f) for f in rs]
        put(f"al.{k}.nlab", sum(x["n_labelled"] for x in S), "{:,d}", f"{src}: sum of n_labelled")
        V[f"al.{k}.nlab"]["text"] = V[f"al.{k}.nlab"]["text"].replace(",", "\\,")
        put(f"al.{k}.nsel", S[0]["n_selected"], "{:d}", f"{src}: n_selected per round (r00)")
        put(f"al.{k}.sig.first", S[0]["sigma_F_median_meV"], "{:.0f}", f"{src}: r00 sigma_F_median_meV (median over trajectories of the per-trajectory median committee force spread)")
        put(f"al.{k}.sig.last", S[-1]["sigma_F_median_meV"], "{:.0f}", f"{src}: last round sigma_F_median_meV")
        hF = [np.mean([m["F"] for m in x["holdout"].values()]) for x in S]
        put(f"al.{k}.hold.first", hF[0], "{:.0f}", f"{src}: r00 mean over members of holdout.F")
        put(f"al.{k}.hold.last", hF[-1], "{:.0f}", f"{src}: last round mean over members of holdout.F")
        put(f"al.{k}.collapsed", sum(x["stability"]["collapsed"] for x in S), "{:d}", f"{src}: sum of stability.collapsed")
        put(f"al.{k}.nruns", sum(x["stability"]["n"] for x in S), "{:d}", f"{src}: sum of stability.n")
        put(f"al.{k}.nmd", S[0]["stability"]["n"], "{:d}", f"{src}: stability.n (MD runs per round)")
        fc = H2 / "al" / sysd / "r00" / "config.json"
        c = load(fc)
        put(f"al.{k}.ps", float(c["md"]["args"][c["md"]["args"].index("--ps") + 1]), "{:.0f}", f"{rel(fc)}: md.args --ps")
        if k == "cl":  # the same for both systems (checked below)
            word("al.committee", c["committee"], f"{rel(fc)}: committee")
            word("al.permember", c["md"]["per_member"], f"{rel(fc)}: md.per_member")
            put("al.top", c["select"]["top"], "{:d}", f"{rel(fc)}: select.top")
            word("al.random", c["select"]["random"], f"{rel(fc)}: select.random")
            put("al.dmin", c["label"]["dmin"], "{:.1f}", f"{rel(fc)}: label.dmin")
            put("al.fmax", c["label"]["fmax"], "{:.0f}", f"{rel(fc)}: label.fmax")
            same = c
        else:
            assert (c["committee"], c["md"]["per_member"], c["select"], c["label"]) == \
                   (same["committee"], same["md"]["per_member"], same["select"], same["label"]), "AL settings differ"


# ====================================================================================================== integrator (SI)
def integrator():
    out = {}
    for k, f in (("lgv", KC / "runs" / "npu_argy" / "windows_T600.json"), ("baoab", KC / "runs" / "npu_argy" / "windows_T600_baoab2.json")):
        w = load(f)[0]
        x = {q: np.array([v[q] for v in w["windows"]]) for q in ("T", "T_Li")}
        put(f"int.{k}.cpu.T", x["T"].mean(), "{:.1f}", f"{rel(f)}: mean of windows T (CPU reference)")
        put(f"int.{k}.cpu.TLi", x["T_Li"].mean(), "{:.1f}", f"{rel(f)}: mean of windows T_Li")
        put(f"int.{k}.npu.dTLi", w["npu"]["T_Li"] - x["T_Li"].mean(), "{:+.1f}", f"{rel(f)}: npu.T_Li - mean of windows")
        put(f"int.{k}.npu.zTLi", (w["npu"]["T_Li"] - x["T_Li"].mean()) / x["T_Li"].std(ddof=1), "{:+.1f}", f"{rel(f)}: z of npu.T_Li")
    put("int.lgv.excess", (V["int.lgv.cpu.T"]["value"] / 600 - 1) * 100, "{:.1f}", "int.lgv.cpu.T / 600 K - 1")


# ====================================================================================================== reaction geometry, literature
def misc():
    import sys
    sys.path.insert(0, str(PM / "src"))
    from photomlip.invr import InvRPotential
    f = PM / "runs" / "invr4_cos2L_ep800" / "model.pt"  # identical (md5) to npu_inputs/perop_2L_r4.pt on the NPS
    m = InvRPotential.load(str(f))
    m = m[0] if isinstance(m, tuple) else m
    mean = m.precond.mean.detach().double().numpy()
    near = lambda r: int((1 / np.maximum(mean, 1e-12) < r).sum())
    s = f"{rel(f)}: descriptor mean of the student; pairs with 1/mean(1/r) below the threshold (photomlip.invr.InvREngine)"
    put("re.npairs", len(mean), "{:d}", s)
    put("re.near30", near(3.0), "{:d}", s + ", 3.0 A")
    put("re.near26", near(2.6), "{:d}", s + ", 2.6 A")
    K, h = V["tr.re.K"]["value"], V["tr.re.h"]["value"]
    put("re.near.mac", near(3.0) * K / (len(mean) * K + K * h + h * h) * 100, "{:.0f}",
        "re.near30 x K / (D K + K h + h h): share of the multiply-accumulates moved to the CPU (forward and backward alike)")
    fs = PM / "results" / "mlip" / "breakeven_hpc" / "step_compare.json"
    sc = {x["name"]: x for x in load(fs)}
    put("tr.cl.D", sc["cluster"]["D"], "{:d}", f"{rel(fs)}: cluster.D (power-spectrum length)")
    put("tr.ar.D", sc["argyrodite x1"]["D"], "{:d}", f"{rel(fs)}: argyrodite x1.D")
    # MD speed of MLIPs on one H100 (Brunken et al., arXiv:2505.22397, Table 2: 1205 atoms, 25.4-66.8 ms per step with JAX-MD)
    for k, ms in (("lo", 66.8), ("hi", 25.4)):
        put(f"lit.nsday.{k}", 86400 / (ms * 1e-3) * 1e-6, "{:.0f}", "86400 s / (ms per step) x 1 fs; ms per step from ref. mliplib2025, Table 2 (1ABT, 1205 atoms, Jax + JAX-MD)")


# ====================================================================================================== writers
def tex_escape(t):
    return t.replace("%", "\\%").replace("\u2212", "\\ensuremath{-}").replace("±", "\\ensuremath{\\pm}")


def main():
    for f in (hardware, static, driver_check, sensitivity, run_inventory, cluster_md, argy_md, reaction, nve, tolerance, flashmd, flashmd_tau, photonic_cosine_md, cost, training, integrator, misc, shapes):
        f()
    out = OUTDIR or HERE
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(V, indent=1, ensure_ascii=False))
    lines = ["% Generated by paper/numbers/make_numbers.py; do not edit. \\val{key} prints a value, sources in SOURCES.md.",
             "% Unsourced values are printed in red."]
    for k, v in V.items():
        txt = tex_escape(v["text"])
        if v["source"] == "UNSOURCED":
            txt = "\\textcolor{red}{" + txt + "}"
        lines.append(f"\\defval{{{k}}}{{{txt}}}  % {v['source'][:150]}")
    tex = OUTDIR or (HERE.parent / "manuscript" if (HERE.parent / "manuscript").is_dir() else HERE)
    (tex / "numbers.tex").write_text("\n".join(lines) + "\n")
    md = ["# Sources of the numbers in the manuscript", "",
          "Generated by `make_numbers.py` from the raw outputs (see its docstring for the raw-data folders).", "",
          "| key | value | source |", "|---|---|---|"]
    for k, v in V.items():
        md.append(f"| `{k}` | {v['text']} | {v['source'].replace('|', '/')} {('(' + v['note'] + ')') if v['note'] else ''} |")
    (out / "SOURCES.md").write_text("\n".join(md) + "\n")
    n_un = sum(v["source"] == "UNSOURCED" for v in V.values())
    print(f"{len(V)} values, {n_un} unsourced")


if __name__ == "__main__":
    main()
