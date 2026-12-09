"""Figure of the precision-tolerance experiment (scripts/precision_sweep.py): how much matmul error MD of the
H+(H2O)21 student absorbs. x: the force error each injected level adds to the digital student on held-out frames
(static, from the sweep log); (a) kinetic temperature shift against the digital student, (b) change of the O-O
distance distribution against the digital student (half L1 of the normalized histograms). The band in (b) is the
sampling noise of 4-run averages (the three lowest levels, which add <= 15 meV/A); the dashed line is the digital
student's own distance to the teacher. The NPU's added force error (path A, static) is the vertical line; with
--npu-json (scripts/npu_long_analysis.py output) the long NPU MD run is the star in both panels, with its block standard
error in (a) and in (b) the 95 % sampling noise of a digital run of the same length (short bar).
--npu-F 0: no NPU line (a student not measured on the NPU, e.g. the two-layer one). --layout: label placement per data
set (1L: the one-layer final student; 2L: the two-layer one; 1L-H: the one-layer raw-PCA student in placement H).
Usage: python scripts/plot_precision.py results/mlip/precision --npu-F 16.2 [--npu-json npu_long_b12.json] --out fig.png
"""

import argparse
import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = {"noise": ("random noise, new every call (0.25–16 %)", "#2a78d6", "o"),
          "weights": ("fixed weight error (0.25–16 %)", "#eb6834", "s"),
          "bits": ("fixed point x, W, y (14 → 6 bit)", "#1baf7a", "^")}
# (panel, level, text, dx, dy, ha): only where the label does not collide with another series
LABELS = {"noise": [("a", 0.01, "1 %", -6, 6, "right"), ("a", 0.02, "2 %", -6, 6, "right"),
                    ("a", 0.04, "4 %", -6, 6, "right")],
          "weights": [("b", 0.01, "1 %", -5, 5, "right"), ("b", 0.02, "2 %", 6, -3, "left")],
          "bits": [("b", 7, "7 bit", -6, 2, "right"), ("a", 6, "6 bit", 6, -3, "left")]}
# --layout 2L (the two-layer student): level labels and the texts of (b) placed clear of its data
LABELS_2L = {"noise": [("a", 0.01, "1 %", -6, 6, "right"), ("a", 0.02, "2 %", -6, 6, "right"),
                       ("a", 0.04, "4 %", -6, 6, "right")],
             "weights": [("b", 0.01, "1 %", -5, 5, "right"), ("a", 0.04, "4 %", 6, -6, "left")],
             "bits": [("b", 7, "7 bit", -6, 2, "right"), ("a", 6, "6 bit", 6, -3, "left")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="directory with analysis.json and precision_sweep.log")
    ap.add_argument("--npu-F", type=float, default=16.2, help="NPU added force error, meV/A (static, path A)")
    ap.add_argument("--npu-json", help="block statistics of the long NPU run (scripts/npu_long_analysis.py)")
    ap.add_argument("--layout", default="1L", choices=["1L", "2L", "1L-H"], help="label placement for that data set")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    table = json.loads((d / "analysis.json").read_text())["table"]
    F = {}
    for ln in (d / "precision_sweep.log").read_text().splitlines():
        m = re.match(r"inject_(\w+?)_([\d.]+) path A: vs digital F ([\d.]+) meV/A", ln)
        if m:
            F[(m.group(1), float(m.group(2)))] = float(m.group(3))
    T0, eT0 = table["digital"]["T_mean"]
    base = [table[f"inject:{m}:{v}"]["dOO_vs_digital"] for m, v in (("noise", 0.0025), ("weights", 0.0025),
                                                                      ("bits", 14))]
    d_teacher = table["digital"]["dOO_vs_teacher"]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": 0.8, "font.family": "DejaVu Sans"})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 6.2), sharex=True, gridspec_kw=dict(hspace=0.08))
    for ax in (a1, a2):
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if args.npu_F > 0:
            ax.axvline(args.npu_F, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for mode, (label, color, marker) in SERIES.items():
        rows = []
        for key, row in table.items():
            if key.startswith(f"inject:{mode}:"):
                v = float(key.split(":")[2])
                rows.append((F[(mode, v)], v, row))
        rows.sort()
        ok = [(x, v, r) for x, v, r in rows if r["blowups"] == 0]
        x = np.array([x for x, _, _ in ok])
        dT = np.array([r["T_mean"][0] - T0 for _, _, r in ok])
        edT = np.array([np.hypot(r["T_mean"][1], eT0) for _, _, r in ok])
        dOO = np.array([r["dOO_vs_digital"] for _, _, r in ok])
        kw = dict(color=color, marker=marker, ms=5.5, lw=1.5, mec="white", mew=0.8, zorder=3)
        a1.errorbar(x, dT, yerr=edT, label=label, capsize=2, elinewidth=1.0, **kw)
        a2.plot(x, dOO, label=label, **kw)
        for xb, v, r in rows:  # blow-ups: marked at the top of (a)
            if r["blowups"]:
                a1.plot(xb, 3000, marker="x", color=color, ms=7, mew=1.8, ls="none", zorder=3)
        for ax, lv, text, dx, dy, ha in (LABELS_2L if args.layout == "2L" else LABELS).get(mode, []):  # selective level labels at the thresholds
            if lv not in [v for _, v, _ in ok]:  # every run of that level blew up
                continue
            k = [v for _, v, _ in ok].index(lv)
            y = (dT if ax == "a" else dOO)[k]
            (a1 if ax == "a" else a2).annotate(text, (x[k], y), xytext=(dx, dy), textcoords="offset points",
                                               fontsize=7.5, color=INK2, ha=ha)
    if args.npu_json:
        nj = json.loads(pathlib.Path(args.npu_json).read_text())
        tn, td = nj["table"]["npu"], nj["table"]["digital"]
        ps = tn["n_blocks"] * nj["args"]["block_ps"]
        star = dict(marker="*", ms=12, color=INK, mec="white", mew=0.8, ls="none", zorder=4)
        a1.errorbar(args.npu_F, tn["T"][0] - td["T"][0], yerr=np.hypot(tn["T"][1], td["T"][1]), capsize=2,
                    elinewidth=1.0, label=f"NPU in MD, 8 h ({ps:.0f} ps analysed)", **star)
        a2.plot(args.npu_F, tn["dOO_vs_digital"], **star)
        q95 = nj["dOO_null"]["q95"]
        a2.hlines(q95, args.npu_F / 1.35, args.npu_F * 1.35, color=INK2, lw=1.4, zorder=2)
        a2.annotate(f"95 % sampling noise\nof one {ps:.0f} ps run", (args.npu_F / 1.35, q95), xytext=(-3, 3),
                    textcoords="offset points", fontsize=7.5, color=INK2, ha="right", va="bottom")
    a1.text({"1L": 420, "2L": 360, "1L-H": 260}[args.layout], 3000, "blew up", va="center", ha="right", fontsize=7.5,
            color=INK2)
    a1.set_yscale("symlog", linthresh=2.0, linscale=0.8)
    a1.set_ylim(-3, 6000)
    a1.set_yticks([-2, 0, 2, 10, 100, 1000])
    a1.set_yticklabels(["−2", "0", "2", "10", "100", "1000"])
    a1.set_ylabel("temperature shift vs digital (K)")
    if args.npu_F > 0:
        a1.text(args.npu_F * 1.06, -1.75, "NPU (static error)", fontsize=8, color=INK, va="center")
    h, lab = a1.get_legend_handles_labels()  # above the figure, clear of the data and the NPU line
    if args.npu_json:  # the NPU star last
        h, lab = h[1:] + h[:1], lab[1:] + lab[:1]
    a1.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              frameon=False, fontsize=7.5, columnspacing=1.5)
    a1.text(-0.11, 1.0, "a", transform=a1.transAxes, fontsize=11, fontweight="bold", va="top")

    a2.axhspan(0, max(base), color=GRID, alpha=0.7, lw=0, zorder=0)
    a2.axhline(d_teacher, color=MUTED, lw=1.0, ls=(0, (2, 2)), zorder=1)
    if args.layout == "1L":
        a2.text(1.6, max(base) * 0.55, "sampling noise (4 runs)", fontsize=7.5, color=INK2, va="center")
        a2.text(1050, d_teacher * 1.12, "digital student vs teacher", fontsize=7.5, color=INK2, ha="right")
    elif args.layout == "1L-H":
        a2.text(1050, max(base) * 0.4, "sampling noise (4 runs)", fontsize=7.5, color=INK2, ha="right", va="center")
        a2.text(1.6, d_teacher * 1.08, "digital student vs teacher", fontsize=7.5, color=INK2, ha="left", va="bottom")
    else:
        a2.text(1050, d_teacher * 1.06, "digital vs teacher", fontsize=7.5, color=INK2, ha="right", va="bottom")
        a2.text(1050, max(base) * 0.32, "sampling noise (4 runs)", fontsize=7.5, color=INK2, ha="right", va="center")
    a2.set_ylim(0, 0.085)
    a2.set_ylabel("O–O distance distribution:\nchange vs digital (half L1)")
    a2.set_xscale("log")
    a2.set_xlim(1.5, 1100)
    a2.set_xlabel("force error added to the digital student (meV/Å, held-out frames)")
    a2.text(-0.11, 1.0, "b", transform=a2.transAxes, fontsize=11, fontweight="bold", va="top")
    fig.savefig(args.out, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
