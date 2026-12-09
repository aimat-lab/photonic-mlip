"""Supplementary Figure: tolerance curves of the one-layer students (full matrix offload, BAOAB), as Fig. 5a-d.

a, b  Temperature shift (4 runs per level minus the CPU reference) against the force error each emulated error adds on
      held-out frames: random noise, fixed weight error, fixed-point arithmetic and common gain on every matrix product.
c, d  Structural change: cluster O-O coordination number; argyrodite Li-S distribution (half L1 distance).
      Processor runs (stars) at their measured added force error.
e     Largest tolerated level per error type (relative error per product) and the processor's measured level.
Data: runs/precision_H_2L_pcp0_baoab and runs/precision_argy_H_2L_ep300_baoab (analysis.json, static/*/summary.json),
processor runs as in Fig. 4.
"""

import glob

import numpy as np

from common import num, C_CPU, C_NPU, C_TEA, DATA, ERR, ERR_MARK, GRID, INK2, PM, RES, SYS, W2, letter, load, plt, save, style

style()
fig = plt.figure(figsize=(W2 * 0.68, 100 / 25.4))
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


cl, cl_dig = sweep(PM / "runs" / "precision_H_1L_raw_baoab")
ar, ar_dig = sweep(PM / "runs" / "precision_argy_H_1L_ep300_baoab")
pj = load(RES / "npu_long_2L_H_baoab" / "pooled_s41-44_b6.json")
w6 = load(DATA / "argy_windows_T600_baoab2.json")[0]
nOO_runs = np.array([r["n_OO"] for r in load(PM / "runs" / "precision_H_1L_raw_baoab" / "analysis.json")["groups"]["digital"]])

pos = {"a": [0.11, 0.56, 0.36, 0.38], "b": [0.60, 0.56, 0.36, 0.38],
       "c": [0.11, 0.10, 0.36, 0.38], "d": [0.60, 0.10, 0.36, 0.38]}
for key, data, dig, ylab, getter, npu in (
        ("a", cl, cl_dig, "temperature shift (K)", lambda r, d: (r["T_mean"][0] - d["T_mean"][0], np.hypot(r["T_mean"][1], d["T_mean"][1])),
         (16.7, pj["table"]["npu"]["T"][0] - pj["table"]["digital"]["T"][0], np.hypot(pj["table"]["npu"]["T"][1], pj["table"]["digital"]["T"][1]))),
        ("b", ar, ar_dig, "temperature shift (K)", lambda r, d: (r["T_mean"][0] - d["T_mean"][0], np.hypot(r["T_mean"][1], d["T_mean"][1])),
         (18.7, w6["T"]["npu"] - w6["T"]["mean"], w6["T"]["sd"])),
        ("c", cl, cl_dig, "change of O–O coordination number", lambda r, d: (r["n_OO"][0] - d["n_OO"][0], np.hypot(r["n_OO"][1], d["n_OO"][1])),
         (16.7, pj["table"]["npu"]["n_OO"][0] - pj["table"]["digital"]["n_OO"][0], np.hypot(pj["table"]["npu"]["n_OO"][1], pj["table"]["digital"]["n_OO"][1]))),
        ("d", ar, ar_dig, "Li–S distribution change (half L1)", lambda r, d: (r["dRDF_vs_digital"], 0.0),
         (18.7, w6["dRDF"]["npu"], 0.0))):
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
    ax.axvline({"a": num("st.cl1L.student"), "b": num("st.ar1L.student"), "c": num("st.cl1L.student"), "d": num("st.ar1L.student")}[key], color=C_TEA, ls=":", lw=0.8)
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

save(fig, "figS1")
