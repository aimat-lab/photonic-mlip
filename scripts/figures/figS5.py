"""Supplementary Figure (integrator): temperature of light and heavy atoms in argyrodite at 600 K with ASE's Langevin
integrator (fixcm=True) and with Langevin BAOAB: CPU reference (8 x 100 ps) and processor run with full matrix offload
(one 8 h run each), excess over the target or over the CPU reference windows of the same length.
Values from the analyses of 2026-11-11/12 (gpu_cluster 55846, 55866, 56102; project notes).
"""

from common import num, C_CPU, C_NPU, W1, letter, plt, save, style

style()
fig = plt.figure(figsize=(W1, 55 / 25.4))
ax = fig.add_axes([0.2, 0.2, 0.36, 0.72])
# CPU reference: mean T and T_Li minus 600 K
ax.bar([0, 1], [num("int.lgv.cpu.T") - 600, num("int.lgv.cpu.TLi") - 600], 0.35, color="#BDBDBD", label="ASE Langevin")
ax.bar([0.38, 1.38], [num("int.baoab.cpu.T") - 600, num("int.baoab.cpu.TLi") - 600], 0.35, color=C_CPU, label="BAOAB")
ax.set_xticks([0.19, 1.19], ["all atoms", "Li"])
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_ylim(-8, 26)
ax.set_ylabel("$T - 600$ K (K)")
ax.legend(loc="upper left", fontsize=5.8)
letter(ax, "a", x=-0.45, y=1.04)
ax = fig.add_axes([0.66, 0.2, 0.32, 0.72])
ax.bar([0], [num("int.lgv.npu.dTLi")], 0.35, color="#F2B48C", label="ASE Langevin")
ax.bar([0.38], [num("int.baoab.npu.dTLi")], 0.35, color=C_NPU, label="BAOAB")
ax.set_xticks([0.19], ["Li"])
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_ylim(-8, 26)
ax.set_ylabel("$T_{\\mathrm{processor}} - T_{\\mathrm{CPU}}$ (K)")
ax.legend(loc="upper right", fontsize=5.8)
letter(ax, "b", x=-0.55, y=1.04)
save(fig, "figS5")
