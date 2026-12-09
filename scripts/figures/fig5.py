"""Figure 5: how much precision MD needs (two-layer students, full matrix offload, BAOAB).

a, b  Temperature shift (4 runs per level minus the CPU reference) against the force error each emulated error adds on
      held-out frames: random noise, fixed weight error, fixed-point arithmetic and common gain on every matrix product.
c, d  Structural change: cluster O-O coordination number; argyrodite Li-S distribution (half L1 distance).
      Processor runs (stars) at their measured added force error.
e     Largest tolerated level per error type (relative error per product) and the processor's measured level.
Data: raw/gpu_cluster_20261120/runs/precision_H_2L_hop1_baoab and runs/precision_argy_H_2L_ep300_baoab (analysis.json, static/*/summary.json),
processor runs as in Fig. 4.
"""

import glob

import numpy as np

from common import C_CPU, C_NPU, C_TEA, DATA, ERR, ERR_MARK, GRID, INK2, PM, RAW, RES, SYS, W2, letter, load, num, plt, save, style

style()
fig = plt.figure(figsize=(W2, 100 / 25.4))
LAB = {"noise": "random noise", "weights": "fixed weight error", "bits": "fixed point", "gain": "common gain"}


def sweep(d):
    a = load(d / "analysis.json")["table"]
    out = {}
    for g, row in a.items():
        if not g.startswith("inject:"):
            continue
        _, mode, lev = g.split(":")
        f = glob.glob(str(d / "static" / f"e2_static_inject_{mode}_{lev}_projbe_*" / "summary.json"))
        if not f:
            continue
        F = load(f[0])["A"]["vs_digital"]["F"]
        out.setdefault(mode, []).append((float(lev), F, row))
    return {m: sorted(v, key=lambda t: t[1]) for m, v in out.items()}, a["digital"]


CL = RAW / "gpu_cluster_20261120" / "runs" / "precision_H_2L_hop1_baoab"  # adopted cluster student hop1_s3
cl, cl_dig = sweep(CL)
ar, ar_dig = sweep(PM / "runs" / "precision_argy_H_2L_ep300_baoab")
pj = load(RAW / "gpu_cluster_20261120" / "runs" / "npu_cluster" / "pooled_hop1_s41-44_b6.json")
def argy_win(tag):
    f = RAW / "gpu_cluster_20261115" / "runs" / "npu_argy" / f"windows_T600_baoab2{'' if tag == 's1' else '_s2'}.json"
    w = load(f)[0]
    return w["npu"], {q: np.array([v[q] for v in w["windows"]]) for q in w["npu"]}


AW = [argy_win(t_) for t_ in ("s1", "s2")]
nOO_runs = np.array([r["n_OO"] for r in load(CL / "analysis.json")["groups"]["digital"]])

pos = {"a": [0.07, 0.56, 0.24, 0.38], "b": [0.385, 0.56, 0.24, 0.38],
       "c": [0.07, 0.10, 0.24, 0.38], "d": [0.385, 0.10, 0.24, 0.38], "e": [0.72, 0.10, 0.27, 0.84]}
for key, data, dig, ylab, getter, npu in (
        ("a", cl, cl_dig, "temperature shift (K)", lambda r, d: (r["T_mean"][0] - d["T_mean"][0], np.hypot(r["T_mean"][1], d["T_mean"][1])),
         [(num("st.cl.H"), pj["table"]["npu"]["T"][0] - pj["table"]["digital"]["T"][0], np.hypot(pj["table"]["npu"]["T"][1], pj["table"]["digital"]["T"][1]))]),
        ("b", ar, ar_dig, "temperature shift (K)", lambda r, d: (r["T_mean"][0] - d["T_mean"][0], np.hypot(r["T_mean"][1], d["T_mean"][1])),
         [(num("st.ar.H"), n["T"] - w["T"].mean(), w["T"].std(ddof=1)) for n, w in AW]),
        ("c", cl, cl_dig, "change of O–O coordination number", lambda r, d: (r["n_OO"][0] - d["n_OO"][0], np.hypot(r["n_OO"][1], d["n_OO"][1])),
         [(num("st.cl.H"), pj["table"]["npu"]["n_OO"][0] - pj["table"]["digital"]["n_OO"][0], np.hypot(pj["table"]["npu"]["n_OO"][1], pj["table"]["digital"]["n_OO"][1]))]),
        ("d", ar, ar_dig, "Li–S distribution change (half L1)", lambda r, d: (r["dRDF_vs_digital"], 0.0),
         [(num("st.ar.H"), n["dRDF"], 0.0) for n, w in AW])):
    ax = fig.add_axes(pos[key])
    for mode in ("noise", "weights", "bits", "gain"):
        v = [t for t in data.get(mode, []) if t[1] < 400]
        if not v:
            continue
        x = np.array([t[1] for t in v])
        y, e = np.array([getter(t[2], dig) for t in v]).T
        ax.errorbar(x, y, yerr=e if key != "d" else None, marker=ERR_MARK[mode], ms=3, color=ERR[mode], lw=0.8,
                    capsize=1.2, label=LAB[mode], mfc="white" if mode == "gain" else ERR[mode])
    if key in "ab":
        ax.axhspan(-3, 3, color=GRID, lw=0, zorder=0)
        ax.set_yscale("symlog", linthresh=5)
        ax.set_ylim(-60, 300)
        ax.set_yticks([-50, -5, 0, 5, 50], ["−50", "−5", "0", "5", "50"])
    if key == "c":
        sd = nOO_runs.std(ddof=1) / 2
        ax.axhspan(-2 * sd, 2 * sd, color=GRID, lw=0, zorder=0)
        ax.set_ylim(-0.6, 0.3)
    if key == "d":
        q = np.array(ar_dig["dRDF_runs_vs_digital"])  # one CPU-reference run (100 ps) against the mean of all eight
        ax.axhspan(1e-3, q.max(), color=GRID, lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(1e-3, 0.3)
        # sampling noise of one CPU window of the processor run's length (31.6 ps)
        wd = AW[0][1]["dRDF"]
        ax.plot([npu[0][0]] * 2, [wd.mean() - 2 * wd.std(ddof=1), wd.mean() + 2 * wd.std(ddof=1)], color=C_TEA, lw=1.4, zorder=3)
    for j, (xs, ys, es) in enumerate(npu):
        ax.errorbar(xs * (1 + 0.04 * (j - 0.5) * (len(npu) > 1)), ys, yerr=es if es else None, fmt="*", ms=7, color=C_NPU,
                    mec="white", mew=0.5, capsize=1.5, lw=0.8, zorder=5, label="photonic processor" if j == 0 else None)
    ax.axvline({"a": num("st.cl.student"), "b": num("st.ar.student"), "c": num("st.cl.student"), "d": num("st.ar.student")}[key],
               color=C_TEA, ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(3, 400)
    ax.set_ylabel(ylab)
    if key in "cd":
        ax.set_xlabel("added force error (meV Å$^{-1}$)")
    else:
        ax.tick_params(labelbottom=False)
        ax.text(0.03, 0.97, {"a": "H$^+$(H$_2$O)$_{21}$", "b": "Li$_6$PS$_5$Cl, 600 K"}[key], transform=ax.transAxes,
                va="top", fontsize=6.8, color=SYS["cluster" if key == "a" else "argyrodite"])
    letter(ax, key, x=-0.30, y=1.08)
    if key == "c":
        ax.legend(loc="lower left", fontsize=5.8)

# ------------------------------------------------------------------ e: requirement spec ------------------------------
ax = fig.add_axes(pos["e"])
types = ["random noise", "fixed weight\nerror", "common gain"]
tol = {s: [num(f"tol.{k}.noise.level") * 100, num(f"tol.{k}.weights.level") * 100, abs(num(f"tol.{k}.gain.level")) * 100]
       for s, k in (("cluster", "cl"), ("argyrodite", "ar"))}
hw = [num("emu.rnd"), num("emu.sys"), abs(num("hw.gain"))]
xx = np.arange(3)
for j, (s, c) in enumerate((("cluster", SYS["cluster"]), ("argyrodite", SYS["argyrodite"]))):
    ax.bar(xx + (j - 0.5) * 0.32, tol[s], 0.3, color=c, alpha=0.85,
           label={"cluster": "tolerated, H$^+$(H$_2$O)$_{21}$", "argyrodite": "tolerated, Li$_6$PS$_5$Cl"}[s])
ax.plot(xx, hw, "*", ms=8, color=C_NPU, mec="white", mew=0.5, label="photonic processor")
ax.set_yscale("log")
ax.set_ylim(0.1, 20)  # headroom: legend at the top left, fixed-point note at the right above the bars
ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks(xx, types)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("relative error per matrix product (%)")
ax.legend(loc="upper left", fontsize=6.0)
ax.text(0.98, 0.79, f"fixed point: ≥ {num('tol.cl.bits.level'):.0f} bits (cluster),\n≥ {num('tol.ar.bits.level'):.0f} bits (Li$_6$PS$_5$Cl)", transform=ax.transAxes, ha="right",
        va="center", fontsize=6.0, color=INK2)
letter(ax, "e", x=-0.22, y=1.04)
save(fig, "fig5")
