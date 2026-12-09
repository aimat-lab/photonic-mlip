"""Supplementary Figure (photonic nonlinearity): activations from the processor's periodic nonlinearity.
a  Added force error of the one-layer cluster student (CPU projection) when the cosines come from the processor, with M
   phase-shifted copies combined per call (M = 1: photonic nonlinearity; M = 6: phase-averaged photonic nonlinearity), two sessions
   (2026-11-03, 2026-11-04); dashed: matrix products only (CPU cosine). Filled: total; open: systematic part.
b  Two-layer cluster student with full matrix offload: CPU cosine, photonic nonlinearity, phase-averaged photonic nonlinearity
   (processor test of 2026-11-13, project notes).
Data: results/mlip/e2_static_qant_20261103_111654, accidental_20261104/e2_static_qant_20261104_154109.
"""

import numpy as np

from common import num, C_CPU, C_NPU, RES, SYS, W2, letter, load, plt, save, style

style()
fig = plt.figure(figsize=(W2 * 0.62, 58 / 25.4))
ax = fig.add_axes([0.11, 0.2, 0.38, 0.72])
for f, m in (("e2_static_qant_20261103_111654", "o"), ("accidental_20261104/e2_static_qant_20261104_154109", "s")):
    s = load(RES / f / "summary.json")
    Ms = [1, 2, 3, 4, 5, 6]
    keys = ["B"] + [f"B{k}" for k in Ms[1:]]
    tot = [s[k]["vs_digital"]["F"] for k in keys]
    sy = [s[k]["systematic"]["F"] for k in keys]
    ax.plot(Ms, tot, marker=m, ms=3, color=C_NPU, lw=0.9)
    ax.plot(Ms, sy, marker=m, ms=3, color=C_NPU, mfc="white", lw=0.6, ls=":")
    ax.axhline(s["A"]["vs_digital"]["F"], color=C_CPU, ls="--", lw=0.6)
ax.set_xticks([1, 2, 3, 4, 5, 6])
ax.set_ylim(0, 140)
ax.set_xlabel("phase-shifted copies per call $M$")
ax.set_ylabel("added force error (meV Å$^{-1}$)")
letter(ax, "a", x=-0.30, y=1.04)
ax = fig.add_axes([0.66, 0.2, 0.32, 0.72])
vals = [("CPU\ncosine", num("st.pc2L.cpu")), ("photonic\nnonlinearity", num("st.pc2L.B")), ("phase-\naveraged", num("st.pc2L.B6"))]
ax.bar(range(3), [v[1] for v in vals], 0.65, color=SYS["cluster"], alpha=0.85)
ax.set_xticks(range(3), [v[0] for v in vals], fontsize=6.0)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 70)
ax.axhline(67.2, color="#8C8C8C", ls=":", lw=0.7)
ax.text(2.4, 64.5, "student vs teacher", fontsize=5.8, ha="right", color="#4D4D4D")
ax.set_ylabel("added force error (meV Å$^{-1}$)")
letter(ax, "b", x=-0.36, y=1.04)
save(fig, "figS3")
