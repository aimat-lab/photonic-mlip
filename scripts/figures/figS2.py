"""Supplementary Figure (1/r case): non-conservative hardware error and its mitigation (two-layer reaction student).

a  Heating implied by the energy drift without thermostat (24 molecules, 1.4 ps, expressed as the excess temperature a
   Langevin thermostat with 0.01 fs^-1 friction would hold) against the static added force error: emulated random noise
   (1 %), fixed weight error (1 %) and 9-bit fixed point with full matrix offload, and the processor with network-only
   offload, full matrix offload and full matrix offload with the short-pair split.
b  Temperature excess observed under the thermostat against the excess predicted from the energy drift.
c  Added force error of the processor for the mitigation steps (1000 test frames, gain-corrected).
Data: data/perop_nve_2L_r4.json (scripts/peropyrene/nve_drift_us.py), runs/invr4_cos2L_ep800/static_inject_H.json;
thermostat excesses and the mitigation series from the processor runs of 2026-11-11 and 2026-11-13 (project notes).
"""

import numpy as np

from common import C_CPU, C_NPU, DATA, ERR, ERR_MARK, INK2, SYS, W2, letter, load, num, plt, save, style

style()
nve = {r["run"].split("/")[-1]: r for r in load(DATA / "perop_nve_2L_r4.json")}
pts = [  # label, static added F, NVE key, observed thermostat excess (K, s.e.; None: no thermostatted run), kind
    ("random noise 1 %", num("nve.n1.F"), "perop_nve_invr4_2L_n1", (num("re.dT.n1"), num("re.dT.n1.se")), "noise"),
    ("fixed weights 1 %", num("nve.w1.F"), "perop_nve_invr4_2L_w1", (num("re.dT.w1"), num("re.dT.w1.se")), "weights"),
    ("fixed point 9 bits", num("nve.b9.F"), "perop_nve_invr4_2L_b9", (num("re.dT.b9"), num("re.dT.b9.se")), "bits"),
    ("processor, network-only", num("st.re.A"), "perop_nve_npu_2L_r4_host", (None, None), "npu"),
    ("processor, full matrix", num("st.re.H"), "perop_nve_npu_2L_r4_backend", (num("re.dT.full"), num("re.dT.full.se")), "npu"),
    ("processor, full + split", num("st.mit.split"), "perop_nve_npu_2L_r4_split3", (num("re.dT.split"), num("re.dT.split.se")), "npu"),
]
fig = plt.figure(figsize=(W2, 62 / 25.4))
mk = {"processor, network-only": "o", "processor, full matrix": "*", "processor, full + split": "D"}
ax = fig.add_axes([0.07, 0.18, 0.25, 0.74])
ax2 = fig.add_axes([0.41, 0.18, 0.25, 0.74])
for lab, F, key, (obs, oe), kind in pts:
    r = nve[key]
    c = C_NPU if kind == "npu" else ERR[kind]
    m = mk.get(lab, ERR_MARK.get(kind, "o"))
    ms = 7 if m == "*" else 3.5
    ax.errorbar(F, r["dT_drift"], yerr=r["dT_drift_se"], fmt=m, ms=ms, color=c, mec="white", mew=0.4, capsize=1.5,
                lw=0.7, label=lab)
    if obs is not None:
        ax2.errorbar(r["dT_drift"], obs, xerr=r["dT_drift_se"], yerr=oe, fmt=m, ms=ms, color=c, mec="white", mew=0.4,
                 capsize=1.5, lw=0.7)
ax.set_xlabel("added force error (meV Å$^{-1}$)")
ax.set_ylabel("heating from energy drift (K)")
ax.set_xlim(0, 70)
ax.set_ylim(0, 14)
ax.legend(loc="upper left", fontsize=5.8)
letter(ax, "a", x=-0.26, y=1.04)
xx = np.array([-2, 14])
ax2.plot(xx, xx, color=C_CPU, lw=0.5, ls="--")
ax2.set_xlim(-1, 14)
ax2.set_ylim(-4, 14)
ax2.set_xlabel("heating from energy drift (K)")
ax2.set_ylabel("excess under the thermostat (K)")
letter(ax2, "b", x=-0.26, y=1.04)

ax = fig.add_axes([0.75, 0.18, 0.24, 0.74])
steps = [("full\nmatrix", num("st.mit.full")), ("$P^\\top$ split\n2.6 Å", num("st.mit.pt26")), ("both split\n2.6 Å", num("st.mit.both26")),
         ("both split\n3.0 Å", num("st.mit.split")), ("network-\nonly", num("st.mit.host"))]
ax.bar(range(len(steps)), [s[1] for s in steps], 0.7, color=SYS["reaction"], alpha=0.85)
ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=5.6)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("added force error (meV Å$^{-1}$)")
ax.axhline(22.7, color=INK2, ls=":", lw=0.7)
ax.text(1.5, 23.5, "student vs teacher", fontsize=5.8, ha="left", color=INK2)
letter(ax, "c", x=-0.26, y=1.04)
save(fig, "figS2")
