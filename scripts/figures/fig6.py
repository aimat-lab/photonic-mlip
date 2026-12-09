"""Figure 6 and Supplementary Fig. 6: what the hardware must deliver (cost model calibrated on the measured CPU and
processor times for the two-layer students; one Xeon Platinum 8368 core in float32 as the reference).

Fig. 6 (main text, perspective): a photonic processor that evaluates the whole network, including the periodic
nonlinearity and the elementwise product, in one call per pass and element (placement N of scripts/breakeven.py). The
CPU keeps neighbour list, descriptor, its derivative and the chain rule, repulsion and integrator.
Supplementary Fig. 6: full matrix offload as run here (placement F: six calls per element, cosines, sines and the
elementwise product on the CPU); open triangles repeat the ceilings of Fig. 6.

a  Break-even line in the plane of processor throughput R and time per call t_c: below a line the processor is faster
   than the CPU core for that system. Markers: today's unit (one channel) and the 8-channel unit at today's time per
   call (driver 2.4.3). Dotted: one CPU core's matrix-product rate.
b  Speed-up over the CPU core against R at today's time per call; triangles at the right: ceiling of the line of the same colour
   for R -> infinity, t_c -> 0 (the host part that stays on the CPU); the calls keep the lines below them.
c  (Fig. 6 only) CPU time per atom and step on one core, split into the part that stays on the CPU (descriptor, its
   derivative, chain rule, repulsion) and the parts the processor takes over in the perspective (matrix products;
   cosines, sines and elementwise product); numbers: ceilings, in parentheses with cosines and elementwise product on
   the CPU (Supplementary Fig. 6).
Data: photomlip/results/mlip/breakeven_2L_v2/breakeven.json (scripts/breakeven.py).
"""

import numpy as np

from common import C_CPU, C_NPU, INK2, RES, SYS, W2, letter, load, plt, save, style, today

style()
B = load(RES / "breakeven_2L_v2" / "breakeven.json")
rows = {(r["case"], r["place"]): r for r in B["rows"]}
R_cpu = max(v for k, v in B["rates"]["rate"].items() if k.startswith("W:"))
CASES = [("cluster", "H$^+$(H$_2$O)$_{21}$, 64 atoms", SYS["cluster"], "-"),
         ("cluster, committee of 8", "H$^+$(H$_2$O)$_{21}$, committee of 8", SYS["cluster"], "--"),
         ("argyrodite x8", "Li$_6$PS$_5$Cl, 416 atoms", SYS["argyrodite"], "-"),
         ("argyrodite 3328, committee of 8", "Li$_6$PS$_5$Cl, 3328 atoms, committee of 8", SYS["argyrodite"], "--")]
R = np.logspace(8, 12.5, 400)
R_today, TC_today = today()


def t_npu(r, pl, R, tc):
    p = r["parts_ms"]
    return r["host_ms"] * 1e-3 + p[f"n_calls_{pl}"] * tc + p[f"mac_{pl}"] / R


def bars(fig):
    """c: where the CPU time of one step goes (per atom, one core), and what the processor could take over"""
    ax = fig.add_axes([0.235, 0.08, 0.62, 0.235])
    order = [("cluster", "H$^+$(H$_2$O)$_{21}$, 64 atoms"), ("argyrodite x8", "Li$_6$PS$_5$Cl, 416 atoms"),
             ("cluster, committee of 8", "H$^+$(H$_2$O)$_{21}$, committee of 8"),
             ("argyrodite 3328, committee of 8", "Li$_6$PS$_5$Cl, 3328 atoms,\ncommittee of 8")]
    segs = [("rest", "descriptor, its derivative, chain rule, repulsion (CPU)", "#B3B3B3", 1.0),
            ("dense", "matrix products ($P$, $W_1$, $W_2$ and transposes)", C_NPU, 1.0),
            ("trig", "cosines and sines", C_NPU, 0.55),
            ("mul", "elementwise product", C_NPU, 0.3)]
    for i, (case, lab) in enumerate(order):
        r, n = rows[(case, "N")], rows[(case, "N")]["N"]
        p = dict(rows[(case, "N")]["parts_ms"])
        p["dense"] = p["proj"] + p["net"]
        x0 = 0.0
        for k, slab, c, a in segs:
            w = p[k] / n * 1e3
            ax.barh(i, w, left=x0, height=0.62, color=c, alpha=a, edgecolor="white", lw=0.6, label=slab if i == 0 else None)
            x0 += w
        assert abs(x0 - r["T_cpu_ms"] / n * 1e3) < 1e-6 * x0  # the segments add up to the CPU step of the cost model
        f = rows[(case, "F")]["ceiling"]
        fmt = lambda x: f"{x:.0f}×" if x >= 10 else f"{x:.1f}×"  # noqa: E731
        ax.text(x0 + 6, i, f"{fmt(r['ceiling'])} ({fmt(f)})", va="center", ha="left", fontsize=6.0, color=INK2)
    ax.set_yticks(range(len(order)), [lab for _, lab in order])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 640)
    ax.set_xlabel("CPU time per atom and step on one core (µs)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.08), fontsize=6.0, frameon=False, handlelength=1.2)
    letter(ax, "c", x=-0.375, y=1.02)


def make(pl, name, ref=None, with_bars=False):
    """pl: placement drawn; ref: placement whose ceilings are repeated as open triangles in b; with_bars: panel c"""
    H = 112 if with_bars else 72  # mm
    fig = plt.figure(figsize=(W2, H / 25.4))
    y0, hh = (1 - 0.70 * 72 / H, 0.66 * 72 / H) if with_bars else (0.30, 0.66)
    ax = fig.add_axes([0.075, y0, 0.38, hh])
    for case, lab, c, ls in CASES:
        r = rows[(case, pl)]
        p = r["parts_ms"]
        tc = (r["T_cpu_ms"] * 1e-3 - r["host_ms"] * 1e-3 - p[f"mac_{pl}"] / R) / p[f"n_calls_{pl}"]
        ok = tc > 0
        ax.plot(R[ok] / 1e9, tc[ok] * 1e3, color=c, ls=ls, lw=1.0, label=lab)
    marks = [("today (1 channel)", R_today, TC_today, "*", 8, (-8, 6)),
             ("8 channels", 8 * R_today, TC_today, "o", 4, (4, -9))]
    for lab, r_, t_, m, ms, off in marks:
        ax.plot(r_ / 1e9, t_ * 1e3, marker=m, ms=ms, color=C_NPU, mec="white", mew=0.5, ls="none", zorder=5)
        ax.annotate(lab, (r_ / 1e9, t_ * 1e3), textcoords="offset points", xytext=off, fontsize=6.0, color=C_NPU)
    ax.axvline(R_cpu / 1e9, color=INK2, lw=0.6, ls=":")
    ax.text(R_cpu / 1e9 / 1.15, 0.0013, "one CPU core,\nfloat32", fontsize=6.0, color=INK2, va="bottom", ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 3000)
    ax.set_ylim(1e-3, 300)
    ax.set_xlabel("throughput $R$ of photonic processor (GMAC s$^{-1}$)")
    ax.set_ylabel("time per call $t_c$ (ms)")
    ax.text(0.98, 0.04, "photonic\nprocessor faster\nbelow the line", transform=ax.transAxes, ha="right", fontsize=6.0,
            color=INK2)
    letter(ax, "a", x=-0.19, y=1.02)

    ax = fig.add_axes([0.585, y0, 0.38, hh])
    for case, lab, c, ls in CASES:
        r = rows[(case, pl)]
        S = r["T_cpu_ms"] * 1e-3 / np.array([t_npu(r, pl, x, TC_today) for x in R])
        ax.plot(R / 1e9, S, color=c, ls=ls, lw=1.0, label=lab)
        ax.plot(3000, r["ceiling"], marker="<", ms=4, color=c, clip_on=False, zorder=5)
        if ref:
            ax.plot(3000, rows[(case, ref)]["ceiling"], marker="<", ms=4, mfc="white", mec=c, mew=0.7, clip_on=False,
                    zorder=5)
    for lab, r_ in (("today", R_today), ("8 channels", 8 * R_today)):
        ax.axvline(r_ / 1e9, color=C_NPU, lw=0.6, ls=(0, (2, 2)))
        ax.text(r_ / 1e9 * 1.1, 2.0, lab, fontsize=6.0, color=C_NPU, rotation=90, va="bottom")
    ax.axhline(1, color=C_CPU, lw=0.6)
    ax.axvline(R_cpu / 1e9, color=INK2, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 3000)
    ax.set_ylim(3e-3, 100)
    ax.set_xlabel("throughput $R$ of photonic processor (GMAC s$^{-1}$)")
    ax.set_ylabel("speed-up over one CPU core")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.0, bbox_to_anchor=(0.5, y0 - 0.30 * 72 / H),
               columnspacing=1.2)
    letter(ax, "b", x=-0.19, y=1.02)
    if with_bars:
        bars(fig)
    save(fig, name)
    for case, *_ in CASES:
        r = rows[(case, pl)]
        print(name, case, "ceiling", round(r["ceiling"], 1), "R* (t_c today)",
              round(r["parts_ms"][f"mac_{pl}"] / (r["T_cpu_ms"] * 1e-3 - r["host_ms"] * 1e-3 - r["parts_ms"][f"n_calls_{pl}"] * TC_today) / 1e9, 1),
              "tc* (R inf, ms)",
              round(r["tc_inf_ms"], 2))


make("N", "fig6", with_bars=True)
make("F", "figS6", ref="N")
print("R_cpu", R_cpu / 1e9)
