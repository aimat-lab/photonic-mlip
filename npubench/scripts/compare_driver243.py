"""Compare the driver check of 2026-12-08 (driver 2.4.3, shorter calls) with the paper sessions (driver 2.4.0)
and the 2.4.1 check of 2026-11-26: product accuracy (b1_linear, b3_tcos), call timing (b5_latency, strace_switch),
force errors on fixed frames (e2_static, invr_static), and MD step times.
Usage: python npubench/scripts/compare_driver243.py raw/photonic_20261208   (writes compare_driver243.json next to it)
"""

import glob
import json
import pathlib
import re
import sys

import numpy as np
from ml_dtypes import bfloat16

ROOT = pathlib.Path(__file__).resolve().parents[2]
NEW = pathlib.Path(sys.argv[1]).resolve()
OLD = ROOT / "raw" / "photonic_20261115" / "results"
OLD2 = ROOT / "raw" / "photonic_20261117" / "results" / "mlip"
V241 = ROOT / "raw" / "photonic_20261126" / "results" / "m2"
OUT = {}


def load(p):
    return json.load(open(p))


def newest(pattern):
    f = sorted(glob.glob(str(NEW / pattern)))
    return pathlib.Path(f[-1]) if f else None


bf = lambda a: np.asarray(a, np.float32).astype(bfloat16).astype(np.float64)  # noqa: E731


def b1_stats(d):
    S, z = load(d / "summary.json"), np.load(d / "data.npz")
    out = {}
    for k in [k for k in S if k.startswith("a_N")]:
        x, w, ys = z[f"{k}_x"], z[f"{k}_w"], z[f"{k}_ys"].astype(np.float64)
        y = bf(x) @ bf(w).T
        e = ys.mean(0) - y
        g = (e * y).sum() / (y * y).sum()
        out[k] = dict(tot=S[k]["total_rel_std"] * 100, sys_ng=float(np.sqrt(((e - g * y) ** 2).mean()) / y.std() * 100),
                      rnd=S[k]["noise"] / S[k]["ref_std"] * 100, gain=float(g * 100), x=x, e=e)
    return out


def b1():
    d = newest("results/m2/b1_linear_qant_*")
    if d is None:
        return
    runs = {"2.4.0": b1_stats(OLD / "m2" / "b1_linear_qant_20261030_133453"),
            "2.4.1": b1_stats(V241 / "b1_linear_qant_20261126_101211"), "2.4.3": b1_stats(d)}
    print("\n== product accuracy (b1_linear), % of the output s.d.; ranges over sizes, a_N256_K256 in brackets")
    k0 = "a_N256_K256"
    res = {}
    for v, r in runs.items():
        row = {q: (min(x[q] for x in r.values()), max(x[q] for x in r.values()), r[k0][q]) for q in ("tot", "sys_ng", "rnd", "gain")}
        res[v] = row
        print(f"  {v}: " + "  ".join(f"{q} {a:.2f}-{b:.2f} [{c:.2f}]" for q, (a, b, c) in row.items()))
    o, n = runs["2.4.0"], runs["2.4.3"]
    corr = {k: float(np.corrcoef(o[k]["e"].ravel(), n[k]["e"].ravel())[0, 1]) for k in o
            if k in n and np.array_equal(o[k]["x"], n[k]["x"])}
    c241 = {k: float(np.corrcoef(o[k]["e"].ravel(), runs["2.4.1"][k]["e"].ravel())[0, 1]) for k in corr}
    print(f"  correlation of the systematic error pattern with 2.4.0: 2.4.3 {min(corr.values()):.3f}-{max(corr.values()):.3f}, "
          f"2.4.1 {min(c241.values()):.3f}-{max(c241.values()):.3f}; split-half ceiling 2.4.0 "
          f"{load(OLD / 'm2' / 'b1_linear_qant_20261030_133453' / 'summary.json')['c_permutation']['split_half_corr_ceiling']:.3f}")
    OUT["b1"] = dict(runs=res, corr_243=corr, corr_241=c241, dir=str(d.relative_to(NEW)))


def b3():
    d = newest("results/m2/b3_tcos_qant_*")
    if d is None:
        return
    o = load(OLD / "m2" / "b3_tcos_qant_20261030_133533" / "summary.json")["a_sweep"]["1.0"]["noise_rms_rel_v"] * 100
    n = load(d / "summary.json")["a_sweep"]["1.0"]["noise_rms_rel_v"] * 100
    print(f"\n== nonlinearity noise (b3_tcos a_sweep 1.0): 2.4.0 {o:.2f} %, 2.4.3 {n:.2f} %")
    OUT["b3"] = dict(old=o, new=n)


def b5():
    d = newest("results/m2/b5_latency_qant_*")
    if d is None:
        return
    res = {}
    print("\n== call timing (b5_latency, median wall ms; host CPU ms in brackets)")
    for v, b in (("2.4.0", load(OLD / "m2" / "b5_latency_qant_20261030_132835" / "summary.json")), ("2.4.3", load(d / "summary.json"))):
        small = {"linear resident 1 row": b["linear_preloaded_weights_n256_vs_batch"]["1"],
                 "linear all on device": b["linear_preloaded_all_n256_b16"],
                 "mul 16": b["mul_vs_len"]["16"], "tcos 16": b["tcos_vs_len"]["16"],
                 "linear weights sent": b["linear_b1_vs_n"]["256"],
                 "upload 16x256": b["upload_features_n256_b16"], "download 16x256": b["download_n256_b16"]}
        big = b["linear_preloaded_weights_n256_vs_batch"]["1000"]["wall_ms"]
        R = 256 * 256 * 999 / ((big - small["linear resident 1 row"]["wall_ms"]) * 1e-3) / 1e9
        R2 = 1024 * 1024 * 64 / (b["linear_preloaded_weights_n1024_b64"]["wall_ms"] * 1e-3) / 1e9
        res[v] = {k: (x["wall_ms"], x.get("cpu_ms")) for k, x in small.items()} | {"R_GMAC": R, "R_n1024_GMAC": R2,
                                                                                  "chain10_ms_per_call": b.get("chain10_preloaded_ms_per_call")}
        print(f"  {v}: " + "; ".join(f"{k} {x[0]:.2f} [{x[1]:.2f}]" for k, x in res[v].items() if isinstance(x, tuple))
              + f"; R {R:.3f} GMAC/s (n1024: {R2:.3f}); chain10 {res[v]['chain10_ms_per_call']}")
    OUT["b5"] = res


def strace():
    f = newest("results/m2/strace_strace_switch_*.txt")
    if f is None:
        return
    t = f.read_text()
    req = re.findall(r"clock_nanosleep\(CLOCK_\w+, 0, \{tv_sec=(\d+), tv_nsec=(\d+)\}", t)
    durs = [int(a) + int(b) * 1e-9 for a, b in req]
    n5 = sum(1 for x in durs if abs(x - 0.005) < 1e-6)
    print(f"\n== strace of strace_switch ({f.name}): {len(durs)} clock_nanosleep calls, {n5} of exactly 5 ms "
          f"(2.4.1 trace: {sum(1 for a, b in re.findall(r'clock_nanosleep[(]CLOCK_[A-Z_]+, 0, [{]tv_sec=(\d+), tv_nsec=(\d+)[}]', (V241 / 'strace_strace_switch_20261126_101111.txt').read_text()) if int(a) == 0 and int(b) == 5000000)})")
    hist = {}
    for x in durs:
        hist[f"{x * 1e3:.3g} ms"] = hist.get(f"{x * 1e3:.3g} ms", 0) + 1
    print("   requested durations:", dict(sorted(hist.items(), key=lambda kv: -kv[1])[:8]))
    js = [p for p in sorted(glob.glob(str(NEW / "results/m2/strace_switch_*.json")))]
    OUT["strace"] = dict(file=f.name, n_sleep=len(durs), n_5ms=n5, hist=hist)
    if js:
        print("   switch patterns (median wall / host CPU ms per call over the 8 calls of a phase, run without strace): 2.4.1 -> 2.4.3")
        new = load(js[-1])
        old = load(V241 / "strace_switch_20261126_101119.json")

        def phases(j):
            out = {}
            for c in j["calls"]:
                ph = c["phase"] + (f"/{c['kind']}" if "kind" in c else "")
                out.setdefault(ph, []).append((c["wall_ms"], c["cpu_ms"]))
            return {k: (float(np.median([w for w, _ in v])), float(np.median([c for _, c in v])), len(v)) for k, v in out.items()}
        po, pn = phases(old), phases(new)
        OUT["switch"] = dict(old=po, new=pn, file=pathlib.Path(js[-1]).name, versions_new=new.get("versions"))
        for k in pn:
            o = po.get(k, (float("nan"),) * 3)
            print(f"     {k:28s} wall {o[0]:7.2f} -> {pn[k][0]:7.2f}   cpu {o[1]:6.2f} -> {pn[k][1]:6.2f}   (n {pn[k][2]})")


def static():
    print("\n== force errors on fixed frames vs the digital student (meV/A): total, systematic (noise-corrected), random")
    pairs = {"cluster, network-only (A)": ("e2_static_qant_20261117_162007", "host", "cluster_2L_hop1"),
             "cluster, full offload (H)": ("e2_static_qant_projbe_20261117_162233", "backend", "cluster_2L_hop1"),
             "electrolyte, network-only (A)": ("e2_static_qant_20261110_000002", "host", "argy_final"),
             "electrolyte, full offload (H)": ("e2_static_qant_projbe_20261110_000637", "backend", "argy_final")}
    news = [pathlib.Path(p) for p in sorted(glob.glob(str(NEW / "results/mlip/driver243/e2_static_qant*")))]
    res = {}
    for name, (old, proj, model) in pairs.items():
        od = (OLD2 / old) if (OLD2 / old).exists() else (OLD / "mlip" / old)
        o = load(od / "summary.json")
        cand = [d for d in news if load(d / "summary.json")["proj"] == proj and model in load(d / "summary.json")["model"]]
        if not cand:
            continue
        n = load(cand[-1] / "summary.json")
        row = {}
        for v, s in (("2.4.0", o), ("2.4.3", n)):
            a = s["A"]
            row[v] = dict(F=a["vs_digital"]["F"], sys=a["systematic_F_corrected"], rnd=a["noise_F"], gain=a.get("lin_gain"),
                          wall_s=float(np.median(a["wall_s"])), calls=a["timing"]["calls"])
        res[name] = row
        print(f"  {name:32s} " + "   ".join(f"{v}: {r['F']:.1f} / {r['sys']:.1f} / {r['rnd']:.1f} (gain {r['gain'] * 100:.2f} %, {r['wall_s']:.0f} s per pass)"
                                            for v, r in row.items()))
    fo = OLD / "mlip" / "invr_static_mitig_perop_2L_r4_20261113_1033.json"
    fn = newest("results/mlip/driver243/invr_static_perop_2L_r4_*.json")
    if fn is not None:
        o, n = load(fo)["results"]["npu_inputs/perop_2L_r4.pt"], load(fn)["results"]["npu_inputs/perop_2L_r4.pt"]
        for c, lab in (("backend", "full offload (H)"), ("backend;pt_near=3.0;p_near=3.0", "short-pair split 3.0 A (as run)"), ("host", "network-only (A)")):
            k = f"qant/{c}"
            if k in o and k in n:
                row = {v: dict(F=s[k]["F"], sys=s[k]["systematic_F"], rnd=s[k]["noise_F"], gain=s[k].get("lin_gain")) for v, s in (("2.4.0", o), ("2.4.3", n))}
                res[f"reaction, {lab}"] = row
                print(f"  {'reaction, ' + lab:32s} " + "   ".join(f"{v}: {r['F']:.1f} / {r['sys']:.1f} / {r['rnd']:.1f} (gain {r['gain'] * 100:.2f} %)" for v, r in row.items()))
    OUT["static"] = res


def md():
    print("\n== MD (10 min on 2.4.3 vs the paper runs on 2.4.0)")
    cases = {"cluster": ("drv243_cluster_2L_hop1_H_baoab_s41", [OLD2 / f"cluster_2L_hop1_npu_H_baoab_s4{i}" for i in (1, 2, 3, 4)]),
             "electrolyte 600 K": ("drv243_argy_final_H_T600_baoab", [OLD / "mlip" / "argy_final_npu_H_T600_baoab", OLD / "mlip" / "argy_final_npu_H_T600_baoab_s2"])}
    res = {}
    for name, (nd, olds) in cases.items():
        f = NEW / "results/mlip/driver243" / nd / "summary.json"
        if not f.exists():
            continue
        s = load(f)
        O = [load(d / "summary.json") for d in olds]
        seg0 = [x["segments"][0] for x in O if x.get("segments")]
        res[name] = dict(new=dict(ms=s["ms_per_step_median"], ms_npu=s.get("ms_npu_per_step_median"), calls=s["calls_per_step"],
                                  steps=s["steps"], T=s.get("T_mean"), faults=s.get("segments", [{}])[-1].get("device_faults")),
                         old=dict(ms=float(np.mean([x["ms_per_step_median"] for x in O])), ms_npu=float(np.mean([x["ms_npu_per_step_median"] for x in O])),
                                  calls=float(np.mean([x["calls_per_step"] for x in O])), T=float(np.mean([x["T_mean"] for x in O])),
                                  ms_seg0=float(np.mean([x["ms_per_step_median"] for x in seg0])) if seg0 else None))
        r = res[name]
        print(f"  {name:20s} step {r['old']['ms']:.0f} -> {r['new']['ms']:.0f} ms (first segment of the paper runs {r['old']['ms_seg0']:.0f}), "
              f"calls per step {r['old']['calls']:.2f} -> {r['new']['calls']:.2f}, T {r['old']['T']:.1f} (8 h) / {r['new']['T']:.1f} K (10 min, {r['new']['steps']} steps), faults {r['new']['faults']}")
    nd = NEW / "results/mlip/driver243/drv243_perop_usb_2L_r4_gc_split3"
    m = sorted(nd.glob("meta_*.json"))
    if m:
        n = load(m[-1])
        O = [load(f) for f in sorted((OLD / "mlip" / "perop_usb_npu_perop_2L_r4_gc_split3").glob("meta_*.json"))]
        res["reaction"] = dict(new=dict(ms=n["ms_per_step_median"], calls=n["calls_per_step"], steps=n["steps"], T=n.get("T_mean"), faults=n.get("device_faults")),
                               old=dict(ms=float(np.median([x["ms_per_step_median"] for x in O])), calls=float(np.median([x["calls_per_step"] for x in O])),
                                        T=float(np.mean([x["T_mean"] for x in O]))))
        r = res["reaction"]
        print(f"  {'reaction (24 windows)':20s} step {r['old']['ms']:.0f} -> {r['new']['ms']:.0f} ms, calls per step {r['old']['calls']:.2f} -> {r['new']['calls']:.2f}, "
              f"T {r['old']['T']:.1f} / {r['new']['T']:.1f} K ({r['new']['steps']} steps), faults {r['new']['faults']}")
    OUT["md"] = res


def versions():
    ms = sorted(glob.glob(str(NEW / "results/mlip/driver243/**/meta*.json"), recursive=True))
    if ms:
        m = load(ms[0])
        d = m.get("driver_info", "")
        print("versions in run metadata: toolkit", m.get("toolkit"), "| driver",
              re.search(r"driver:\s*\n\s*version:\s*(\S+)", d).group(1) if "driver" in d else "?", "| config sha", m.get("device_configs_sha256"))


if __name__ == "__main__":
    versions()
    for f in (b1, b3, b5, strace, static, md):
        try:
            f()
        except Exception as e:  # report and go on: partial results are still useful
            print(f"  [{f.__name__}: {type(e).__name__}: {e}]")
    (NEW / "compare_driver243.json").write_text(json.dumps(OUT, indent=1, default=float))
