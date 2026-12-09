"""Figure 1: machine-learned MD with the matrix products on a photonic processor, and the processor's error and timing.

a  MD loop for full matrix offload: what runs on the CPU and what on the photonic processor in one step.
b  The cosine network (student) and the operations it needs.
c  Error of one matrix product against the exact product (K = 256, N = 256, 64 inputs, 20 repeats).
d  Product error vs input length K: total, systematic part without the common gain, and random part, % of the
   output's spread (the common gain of panel c makes up the rest of the total).
e  Shape of the processor's periodic nonlinearity relative to cos(u) in eight calibration states (25 min run).
f  Time per call vs rows per call (256 x 256 weights resident on the device).
Data: results/m2 (hardware benchmarks b1 and b4 of 2026-10-30, driver and toolkit 2.4.0) and raw/photonic_20261208 (b5, driver
2.4.3, with which all times of the paper were measured).
"""

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import C_CPU, C_NPU, GRID, INK2, M2, M243, W2, letter, load, plt, save, style, today

style()


def bf16(a):
    a = np.asarray(a, np.float32).copy()
    b = a.view(np.uint32)
    b += 0x7FFF + ((b >> 16) & 1)
    b &= 0xFFFF0000
    return a.astype(np.float64)


fig = plt.figure(figsize=(W2, 118 / 25.4))

# ---------------------------------------------------------------- a: MD loop ------------------------------------------
ax = fig.add_axes([0.0, 0.50, 0.56, 0.48])
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=6.3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None,
            linespacing=1.15)


def arrow(p, q, c=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=c,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


ax.text(1, 27.0, "CPU", fontsize=7, fontweight="bold", va="center")
ax.text(1, 21.0, "photonic processor", fontsize=7, fontweight="bold", va="top", color=C_NPU)
ax.axhline(24.5, xmin=0.01, xmax=0.99, color=GRID, lw=0.8, ls=(0, (3, 2)))
cpu_fc, npu_fc = "#F2F2F2", "#FBE3D3"
box(2, 30, 15, 12, "positions\n$\\mathbf{r}(t)$", cpu_fc, C_CPU)
box(22, 30, 16, 12, "descriptor\n$\\mathbf{q}(\\mathbf{r})$", cpu_fc, C_CPU)
box(43, 30, 15, 12, "cosine\nactivations", cpu_fc, C_CPU)
box(63, 30, 16, 12, "forces\n$-\\partial E/\\partial\\mathbf{r}$", cpu_fc, C_CPU)
box(84, 30, 14, 12, "integrator\n(BAOAB)", cpu_fc, C_CPU)
box(22, 4, 16, 12, "projection\n$P\\mathbf{q}$", npu_fc, C_NPU)
box(43, 4, 15, 12, "layer\nproducts\n$W_1, W_2$", npu_fc, C_NPU)
box(63, 4, 16, 12, "backward\nproducts\n$W_2^\\top, W_1^\\top, P^\\top$", npu_fc, C_NPU, fs=6.0)
arrow((17.5, 36), (21.5, 36))
arrow((30, 29.5), (30, 16.5), C_NPU)
arrow((38.5, 10), (42.5, 10), C_NPU)
arrow((50.5, 16.5), (50.5, 29.5), C_NPU)
arrow((58.5, 34), (64, 16.5), C_NPU)
arrow((71, 16.5), (71, 29.5), C_NPU)
arrow((79.5, 36), (83.5, 36))
arrow((91, 42.5), (9.5, 42.5), INK2, rad=0.22)
ax.text(50, 53.5, "next time step (0.5–1 fs), 10$^4$–10$^5$ steps per run", ha="center", fontsize=6.0,
        color=INK2)
R_lab, tc_lab = today()  # driver 2.4.3, as hw.R and hw.tc
ax.text(89, 10, f"bf16 in and out\n{tc_lab * 1e3:.2f} ms per call\n{R_lab / 1e9:.1f} GMAC s$^{{-1}}$", ha="center", va="center", fontsize=6.0,
        color=C_NPU, linespacing=1.2)
letter(ax, "a", x=0.005, y=1.0)

# ---------------------------------------------------------------- b: cosine network -----------------------------------
ax = fig.add_axes([0.585, 0.50, 0.415, 0.48])
ax.set_xlim(0, 100)
ax.set_ylim(0, 52)
ax.axis("off")
cols = [(6, 9, "descriptor\n$\\mathbf{q}$"), (28, 6, "$\\tilde{\\mathbf{x}}$"), (50, 8, "$\\cos$"), (72, 8, "$\\cos$"),
        (93, 1, "$E_i$")]
ys = {}
for x, n, lab in cols:
    yy = np.linspace(14, 42, n) if n > 1 else np.array([28.0])
    ys[x] = yy
    for y in yy:
        ax.add_patch(plt.Circle((x, y), 1.3, fc="white", ec=C_CPU, lw=0.6, zorder=3))
    ax.text(x, 9.5, lab, ha="center", va="top", fontsize=6.3, linespacing=1.1)
for (x0, _, _), (x1, _, _), lab, onchip in zip(cols[:-1], cols[1:], ["$P$", "$W_1$", "$W_2$", "$\\mathbf{a}$"],
                                               [True, True, True, False]):
    for y0 in ys[x0]:
        for y1 in ys[x1]:
            ax.plot([x0, x1], [y0, y1], color=C_NPU if onchip else INK2, lw=0.25, alpha=0.55, zorder=1)
    ax.text((x0 + x1) / 2, 46.5, lab, ha="center", fontsize=7, color=C_NPU if onchip else C_CPU)
ax.text(50, 51.5, "$E_i = \\mathbf{a}\\cdot\\cos(W_2\\cos(W_1 P\\mathbf{q}_i + \\mathbf{b}_1) + \\mathbf{b}_2)$"
        " $+\\ \\mathbf{a}_1\\cdot\\cos(W_1P\\mathbf{q}_i + \\mathbf{b}_1)$", ha="center", fontsize=6.3)
letter(ax, "b", x=-0.02, y=1.0)

# ---------------------------------------------------------------- c: error vs exact product ---------------------------
z = np.load(M2 / "b1_linear_qant_20261030_133453" / "data.npz")
x, w, ysr = z["a_N256_K256_x"], z["a_N256_K256_w"], z["a_N256_K256_ys"].astype(np.float64)
y = bf16(x) @ bf16(w).T
err = ysr.mean(0) - y
sd = y.std()
g = float((err * y).sum() / (y * y).sum())
ax = fig.add_axes([0.075, 0.085, 0.165, 0.33])
sel = np.random.default_rng(0).choice(y.size, 4000, replace=False)
ax.plot(y.ravel()[sel] / sd, err.ravel()[sel] / sd * 100, ".", ms=1.2, color=C_NPU, alpha=0.35, mew=0, rasterized=True)
yy = np.array([-3.5, 3.5])
ax.plot(yy, g * yy * 100, color=C_CPU, lw=0.9)
# mean error in bins of the exact product: the line follows the conditional mean. The long axis of the cloud is twice
# as steep (-0.80 against -0.41 in plotted units) because the scatter about the line (input-dependent systematic error,
# 0.81 % s.d.) is twice the spread of the gain term; the regression line of a cloud with correlation -0.45 is flatter
# than its long axis. Fit over all points: excluding |product| > 2.5 s.d. (150 of 16384 points) changes the gain from
# -0.406 to -0.411 %. Standard errors of the bin means (0.01-0.10 %) are smaller than the markers.
Y, E = y.ravel() / sd, err.ravel() / sd * 100
edges = np.arange(-3.0, 3.01, 0.5)
k = np.digitize(Y, edges)
bm = [(Y[k == i].mean(), E[k == i].mean()) for i in range(1, len(edges)) if (k == i).sum() >= 20]
ax.plot(*np.array(bm).T, "o", ms=2.6, mfc="white", mec=C_CPU, mew=0.7, ls="none")
ax.text(0.97, 0.06, f"common gain {g * 100:.2f} %", transform=ax.transAxes, ha="right", fontsize=6.0)
ax.set_xlim(-3.5, 3.5)
ax.set_xlabel("exact product (output s.d.)")
ax.set_ylabel("error of photonic processor\n(% of output s.d.)")
letter(ax, "c", x=-0.40, y=1.08)

# ---------------------------------------------------------------- d: error vs K ---------------------------------------
s = load(M2 / "b1_linear_qant_20261030_133453" / "summary.json")
Ks = [16, 64, 256, 1024, 2048]
tot = [s[f"a_N256_K{k}"]["total_rel_std"] * 100 for k in Ks]


def sys_without_gain(k):
    """systematic part without the common gain: rms of (mean of the calls - (1 + g) exact), g fitted per size, in % of
    the output s.d. (the summary's sys contains the gain term)"""
    xk, wk, yk = z[f"a_N256_K{k}_x"], z[f"a_N256_K{k}_w"], z[f"a_N256_K{k}_ys"].astype(np.float64)
    y0 = bf16(xk) @ bf16(wk).T
    e = yk.mean(0) - y0
    gk = (e * y0).sum() / (y0 * y0).sum()
    return float(np.sqrt(((e - gk * y0) ** 2).mean()) / y0.std() * 100)


sysr = [sys_without_gain(k) for k in Ks]
noi = [s[f"a_N256_K{k}"]["noise"] / s[f"a_N256_K{k}"]["ref_std"] * 100 for k in Ks]
ax = fig.add_axes([0.31, 0.085, 0.17, 0.33])
ax.plot(Ks, tot, "o-", color=C_NPU, label="total")
ax.plot(Ks, sysr, "s--", color=C_NPU, mfc="white", label="systematic")
ax.plot(Ks, noi, "^:", color=C_NPU, mfc="white", label="random")
ax.set_xscale("log", base=2)
ax.set_xticks(Ks, ["16", "64", "256", "", "2048"])
ax.minorticks_off()
ax.set_ylim(0, 1.2)
ax.set_xlabel("input length $K$")
ax.set_ylabel("product error (% of output s.d.)")
ax.legend(loc="center right", fontsize=6.0)
letter(ax, "d", x=-0.36, y=1.08)

# ---------------------------------------------------------------- e: periodic nonlinearity ----------------------------
z4 = np.load(M2 / "b4_drift_qant_20261030_133550" / "data.npz")
t, yt, u = z4["t"].astype(float), z4["y_tcos"].astype(float), z4["u"].astype(float)
lat = z4["latency"].astype(float)
slow = np.where(lat.max(1) > 1.0)[0]                 # calls that triggered a calibration
edges = list(slow) + [len(t)]
ax = fig.add_axes([0.56, 0.085, 0.17, 0.33])
uu = np.linspace(-np.pi, np.pi, 400)
cmap = plt.get_cmap("Oranges")
harm = np.arange(1, 10, 2)                           # odd harmonics; even ones are below 0.3 %
Phi = np.cos(np.outer(u, harm))
for i, (a0, a1) in enumerate(zip(edges[:-1], edges[1:])):
    seg = yt[a0 + 1:a1] if a1 - a0 > 2 else yt[a0:a1]
    c = np.linalg.lstsq(Phi, seg.mean(0), rcond=None)[0]
    dev = np.cos(np.outer(uu, harm[1:])) @ c[1:] / c[0]
    ax.plot(uu, dev * 100, color=cmap(0.35 + 0.6 * i / max(len(edges) - 2, 1)), lw=0.8)
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_xlim(-np.pi, np.pi)
ax.set_xticks([-np.pi, 0, np.pi], ["$-\\pi$", "0", "$\\pi$"])
ax.set_xlabel("argument $u$")
ax.set_ylabel("deviation from $a\\cos u$ (% of $a$)")
letter(ax, "e", x=-0.36, y=1.08)

# ---------------------------------------------------------------- f: time per call ------------------------------------
s5 = load(M243 / "b5_latency_qant_20261208_123201" / "summary.json")
R_today, _ = today()
d = s5["linear_preloaded_weights_n256_vs_batch"]
rows = np.array(sorted(int(k) for k in d))
wall = np.array([d[str(r)]["wall_ms"] for r in rows])
ax = fig.add_axes([0.81, 0.085, 0.17, 0.33])
ax.plot(rows, wall, "o-", color=C_NPU, label="measured")
rr = np.logspace(0, 3, 50)
ax.plot(rr, 256 * 256 * rr / R_today * 1e3, color=INK2, lw=0.7, ls="--",
        label=f"throughput limit\n({R_today / 1e9:.1f} GMAC s$^{{-1}}$)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(0.1, 300)
ax.set_xlabel("rows per call ($256\\times256$ weights)")
ax.set_ylabel("time per call (ms)")
ax.legend(loc="upper left", fontsize=5.8, bbox_to_anchor=(0.0, 1.02))
letter(ax, "f", x=-0.36, y=1.08)

save(fig, "fig1")
print(f"gain {g:.5f}; error total {np.sqrt((err ** 2).mean()) / sd:.4f}; calibration states {len(edges) - 1}")
