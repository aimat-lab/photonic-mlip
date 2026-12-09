"""Figure 3: static accuracy on the photonic processor.

a  Force error added by the processor (rms difference to the CPU reference on held-out frames), per system and offload
   scheme, with its systematic and random parts; grey: the student's own error against the teacher.
b  Mean-force error along the forming C-C distance of the reaction (two-layer student, full matrix offload), without and
   with gain correction (stored umbrella-sampling forces re-evaluated in exact arithmetic).
c  Resulting change of the free-energy profile of the ring-closing reaction (processor minus CPU reference, same random numbers).
Data: the static values from paper/numbers/numbers.json (e2_static and invr_static summaries in raw/photonic_20261115 and raw/photonic_20261117, see
SOURCES.md), the umbrella runs of 2026-11-09 for b and c.
"""

import numpy as np

from common import C_CPU, C_NPU, C_TEA, INK2, PM, RES, SYS, W2, letter, load, num, plt, save, style

style()
fig = plt.figure(figsize=(W2, 62 / 25.4))

# (system, student vs teacher, [(scheme, total, systematic, random)])  meV/A, all from paper/numbers/numbers.json
q = lambda k: (num(f"st.{k}"), num(f"st.{k}.sys"), num(f"st.{k}.rnd"))
rows = [
    ("cluster", num("st.cl.student"), [("network-only", *q("cl.A")), ("full matrix", *q("cl.H"))]),
    ("argyrodite", num("st.ar.student"), [("network-only", *q("ar.A")), ("full matrix", *q("ar.H"))]),
    ("reaction", num("st.re.student"), [("network-only", *q("re.A")), ("full matrix", *q("re.H")),
                                        ("full matrix,\nshort-pair split", *q("mit.split"))]),
]
ax = fig.add_axes([0.065, 0.13, 0.40, 0.70])
x, ticks, labs = 0.0, [], []
STY = {0: dict(alpha=0.45, hatch=None), 1: dict(alpha=0.95, hatch=None), 2: dict(alpha=0.95, hatch="//////")}
for sysname, stu, sch in rows:
    ax.bar(x, stu, 0.75, color="#E3E3E3", ec=C_TEA, lw=0.5)
    x0 = x
    for j, (name, tot, sy, rnd) in enumerate(sch):
        x += 1
        ax.bar(x, tot, 0.75, color=SYS[sysname], alpha=STY[j]["alpha"], hatch=STY[j]["hatch"], ec="white", lw=0)
        if sy is not None:
            ax.plot(x - 0.15, sy, "s", ms=3, mfc="white", mec=C_CPU, mew=0.6)
            ax.plot(x + 0.15, rnd, "^", ms=3, mfc="white", mec=C_CPU, mew=0.6)
    ticks.append((x0 + x) / 2)
    labs.append({"cluster": "H$^+$(H$_2$O)$_{21}$", "argyrodite": "Li$_6$PS$_5$Cl", "reaction": "C$_{26}$H$_{16}$"}[sysname])
    x += 1.6
ax.set_xticks(ticks, labs)
ax.tick_params(axis="x", length=0, pad=3)
for t, sysname in zip(ax.get_xticklabels(), [r[0] for r in rows]):
    t.set_color(SYS[sysname])
ax.set_ylim(0, 70)
ax.set_xlim(-0.6, x - 1.0)
ax.set_ylabel("force error (meV Å$^{-1}$)")
from matplotlib.patches import Patch  # noqa: E402
h = [Patch(fc="#E3E3E3", ec=C_TEA, lw=0.5, label="student vs teacher"),
     Patch(fc="#8A8A8A", alpha=0.45, label="added: network-only offload"),
     Patch(fc="#8A8A8A", label="added: full matrix offload"),
     Patch(fc="#8A8A8A", hatch="//////", ec="white", lw=0, label="added: full, short-pair split")]
h += [plt.Line2D([], [], ls="none", marker="s", ms=3, mfc="white", mec=C_CPU, mew=0.6, label="systematic part"),
      plt.Line2D([], [], ls="none", marker="^", ms=3, mfc="white", mec=C_CPU, mew=0.6, label="random part")]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 1.17), ncol=3, fontsize=5.8, columnspacing=1.0,
          handlelength=1.3)
letter(ax, "a", x=-0.13, y=1.17)

# ------------------------------------------------------------------ b: mean-force error -------------------------------
ax = fig.add_axes([0.56, 0.20, 0.17, 0.70])
for f, c, ls, lab in ((RES / "perop_npu" / "force_bias_2L_H.json", C_NPU, "-", "no correction"),
                      (RES / "perop_npu" / "force_bias_2L_H_gc.json", C_NPU, "--", "gain-corrected")):
    w = load(f)["windows"]["dform_cis"]
    s = np.array([v["s_mean"] for v in w])
    m = np.array([v["dmf"] for v in w]) * 1e3
    o = np.argsort(s)
    ax.plot(s[o], m[o], ls=ls, marker="o", ms=2.5, color=c, mfc="white" if ls == "--" else c, label=lab)
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_xlabel("forming C–C distance (Å)")
ax.set_ylabel("mean-force error (meV Å$^{-1}$)")
ax.legend(loc="upper right", fontsize=6.0)
letter(ax, "b", x=-0.42, y=1.10)

# ------------------------------------------------------------------ c: free-energy change -----------------------------
ax = fig.add_axes([0.81, 0.20, 0.17, 0.70])


def prof(d):
    j = load(d / "pmf_dform_cis.json")
    f = lambda v: np.array([np.nan if x is None else x for x in v], float)
    return np.array(j["centres"], float), f(j["F_eV"]), f(j["err_eV"])


c0, F0, e0 = prof(PM / "runs" / "perop_usb_invr3_cos2L_ep800_exact")
for d, ls, lab in ((RES / "perop_npu" / "dl_20261109" / "perop_usb_npu_perop_2L", "-", "no correction"),
                   (RES / "perop_npu" / "dl_20261109" / "perop_usb_npu_perop_2L_gc", "--", "gain-corrected")):
    c, F, e = prof(d)
    ok = np.isfinite(F) & np.isfinite(F0) & (F0 < 0.8)
    dF = (F - F0)[ok]
    dF -= dF.mean()
    err = np.hypot(e, e0)[ok]
    ax.plot(c[ok], dF * 1e3, ls=ls, color=C_NPU, label=lab)
    if ls == "-":
        ax.fill_between(c[ok], -err * 1e3, err * 1e3, color=C_TEA, alpha=0.25, lw=0)
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_xlabel("forming C–C distance (Å)")
ax.set_ylabel("free-energy change (meV)")
letter(ax, "c", x=-0.42, y=1.10)
save(fig, "fig3")
