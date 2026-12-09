"""Figure 4: molecular dynamics with full matrix offload to the photonic processor (BAOAB), against the CPU reference
(same student in exact arithmetic) and the teacher.

a  Cluster, O-O distance distribution: four 8 h processor runs pooled (4 x ~28 ps), CPU reference (16 x 50 ps), teacher.
b  Cluster, proton hops per ps and O-O coordination number: windows of the CPU reference of the length of one processor
   run (cl.win.ps, grey dots, left) and each processor run (diamonds, right); open circle: pooled mean +- s.e.
c  Argyrodite, Li-S distance distribution at 600 and 900 K: two 8 h processor runs pooled per temperature, CPU reference,
   teacher.
d  Argyrodite, Li diffusion coefficient at 600 and 900 K: CPU-reference windows (left) and processor runs (right).
e, f  Reaction, free-energy profiles at 500 K, independent runs pooled per window: processor (gain correction, short-pair
      split, seeds 0 and 2-9), CPU reference (same seeds), teacher (as Fig. 2); shading s.e. from the spread between runs.
g  Temperature of the processor runs minus the CPU reference (all atoms and per element).
h  Cluster, mean temperature in consecutive 15 min intervals over the 8 h of each of the four processor runs.
"""

import numpy as np

from common import C_CPU, C_NPU, C_TEA, DATA, GRID, INK2, PM, RAW, RES, W2, letter, load, num, plt, save, style

style()
fig = plt.figure(figsize=(W2, 118 / 25.4))
rng = np.random.default_rng(1)
cols = [0.065, 0.315, 0.565, 0.815]
wid, top, bot, hgt = 0.165, 0.565, 0.085, 0.36


def strip(ax, x, vals, npu, dx=0.22, unit_scale=1.0):
    """CPU-reference windows (grey dots, 2.5th and 97.5th percentiles as lines) at x - dx, processor runs (diamonds) at
    x + dx; the horizontal spread within each group only separates the points"""
    v = np.asarray(vals) * unit_scale
    ax.plot(x - dx + rng.uniform(-0.12, 0.12, len(v)), v, ".", ms=2.2, color=C_TEA, alpha=0.7, mew=0)
    q = np.percentile(v, [2.5, 97.5])
    ax.plot([x - dx - 0.17, x - dx + 0.17], [q[0]] * 2, color=C_TEA, lw=0.6)
    ax.plot([x - dx - 0.17, x - dx + 0.17], [q[1]] * 2, color=C_TEA, lw=0.6)
    n = np.atleast_1d(np.asarray(npu) * unit_scale)
    ax.plot(x + dx + (np.linspace(-0.08, 0.08, len(n)) if len(n) > 1 else 0), n, "D", ms=3, color=C_NPU, mec="white",
            mew=0.4, zorder=4)


def argy_win(T, tag):
    """processor run against CPU windows of the same length (scripts/argy_npu_windows.py output in the gpu_cluster snapshot)"""
    f = RAW / "gpu_cluster_20261115" / "runs" / "npu_argy" / f"windows_T{T}_baoab2{'' if tag == 's1' else '_s2'}.json"
    w = load(f)[0]
    return w["npu"], {q: np.array([v[q] for v in w["windows"]]) for q in w["npu"]}


# ------------------------------------------------------------------ a: cluster O-O ------------------------------------
pj = load(RAW / "gpu_cluster_20261120" / "runs" / "npu_cluster" / "pooled_hop1_s41-44_b6.json")  # adopted student hop1_s3
bins = np.arange(0.0, 8.0001, 0.05)
r = 0.5 * (bins[1:] + bins[:-1])
ax = fig.add_axes([cols[0], top, wid, hgt])
for k, c, ls, lab in (("teacher", C_TEA, "--", "teacher"), ("digital", C_CPU, "-", "CPU reference"),
                      ("npu", C_NPU, "-", "photonic processor")):
    h = np.array(pj["hist"][k])
    ax.plot(r, h / h.sum() / 0.05, color=c, ls=ls, lw=0.9 if k != "npu" else 1.0, label=lab)
ax.set_xlim(2.2, 8)
ax.set_ylim(0, 0.38)
ax.set_xlabel("O–O distance (Å)")
ax.set_ylabel("probability density (Å$^{-1}$)")
ax.legend(loc="upper right", fontsize=6.0)
letter(ax, "a", x=-0.34, y=1.08)

# ------------------------------------------------------------------ b: hops and coordination --------------------------
dig = {}
for b in pj["blocks"]["digital"]:
    dig.setdefault(b["run"], []).append(b)
win = {"hops_per_ps": [], "n_OO": []}
for rs in dig.values():
    rs = sorted(rs, key=lambda b: b["block"])
    nb = int(num("cl.win.nblk"))  # windows as long as one processor run
    for i in range(0, len(rs) - nb + 1, nb):
        for k in win:
            win[k].append(np.mean([b[k] for b in rs[i:i + nb]]))
per = pj["per_run"]
for j, (k, lab, sl) in enumerate((("hops_per_ps", "proton hops (ps$^{-1}$)", (0.4, 2.6)),
                                  ("n_OO", "O–O coordination number", (2.2, 3.1)))):
    ax = fig.add_axes([cols[1] + j * 0.115, top, 0.055, hgt])
    strip(ax, 0, win[k], [v[k][0] for v in per.values()], dx=0.5)
    t = pj["table"]["npu"][k]
    ax.errorbar(0.85, t[0], yerr=t[1], fmt="o", ms=2.5, color=C_NPU, mfc="white", capsize=1.5, lw=0.7)
    ax.set_xlim(-0.85, 1.1)
    ax.set_xticks([-0.5, 0.5], ["CPU", "photonic"], rotation=90, fontsize=6.0)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylim(*sl)
    ax.set_ylabel(lab)
    if j == 0:
        letter(ax, "b", x=-1.0, y=1.08)

# ------------------------------------------------------------------ c: argyrodite Li-S --------------------------------
ax = fig.add_axes([cols[2], top, wid, hgt])
for T, off in ((600, 0.0), (900, 1.6)):
    aj = load(DATA / f"argy_analysis_T{T}_baoab2.json")
    b = np.array(aj["bins"])
    rc = 0.5 * (b[1:] + b[:-1])
    for k, c, ls in (("teacher", C_TEA, "--"), ("digital", C_CPU, "-")):
        h = np.array(aj["reference"][k]["hist"])
        ax.plot(rc, h / h.sum() / np.diff(b) + off, color=c, ls=ls, lw=0.9)
    nj = load(DATA / f"argy_npu_rdf_T{T}.json")
    h, bn = np.array(nj["hist"]), np.array(nj["bins"])
    ax.plot(0.5 * (bn[1:] + bn[:-1]), h / h.sum() / np.diff(bn) + off, color=C_NPU, lw=1.0)
    ax.text(rc[-1], off + 0.28, f"{T} K", ha="right", fontsize=6.5)
ax.set_xlabel("Li–S distance (Å)")
ax.set_ylabel("probability density (Å$^{-1}$, offset)")
ax.set_ylim(0, None)
letter(ax, "c", x=-0.34, y=1.08)

# ------------------------------------------------------------------ d: D_Li -------------------------------------------
ax = fig.add_axes([cols[3], top, wid, hgt])
for x, T in ((0, 600), (1, 900)):
    n1, w1 = argy_win(T, "s1")
    n2, _ = argy_win(T, "s2")
    strip(ax, x, w1["D_Li"], [n1["D_Li"], n2["D_Li"]])
ax.set_xticks([0, 1], ["600 K", "900 K"])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.55, 1.55)
for x in (0, 1):  # group labels: CPU-reference windows left, processor runs right
    for dx, lab in ((-0.22, "CPU"), (0.22, "photonic")):
        ax.text(x + dx, 0.215, lab, ha="center", va="bottom", rotation=90, fontsize=5.5, color=INK2)
ax.set_yscale("log")
ax.set_ylim(0.2, 4)
ax.set_yticks([0.3, 1, 3], ["0.3", "1", "3"])
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_ylabel("$D_{\\mathrm{Li}}$ (10$^{-5}$ cm$^2$ s$^{-1}$)")
letter(ax, "d", x=-0.34, y=1.08)

# ------------------------------------------------------------------ e, f: reaction ------------------------------------
# independent runs pooled per window (scripts/peropyrene/pmf_seeds.py): processor and CPU reference with the same seeds,
# teacher as in Fig. 2
SEEDS = RES / "perop_seeds"
for j, (cv, xl) in enumerate((("torsion", "torsion angle (°)"), ("dform_cis", "forming C–C distance (Å)"))):
    ax = fig.add_axes([cols[j], bot, wid, hgt])
    tea = SEEDS / "pmf_torsion_teacher.json" if cv == "torsion" else DATA / f"perop_teacher_baoab_pmf_{cv}.json"
    runs = ((tea, C_TEA, "--", "teacher"), (SEEDS / f"pmf_{cv}_cpu_npuseeds.json", C_CPU, "-", "CPU reference"),
            (SEEDS / f"pmf_{cv}_npu.json", C_NPU, "-", "photonic processor"))
    for f, c, ls, lab in runs:  # shading as in Fig. 2: s.e. from the spread between runs (block s.e. for the single run)
        d = load(f)
        x = np.array(d["centres"], float)
        F = np.array([np.nan if v is None else v for v in d["F_eV"]], float)
        e = np.array([np.nan if v is None else v for v in d["err_eV"]], float)
        F[~np.isfinite(e)] = np.nan  # as Fig. 2
        F -= np.nanmin(F)
        z = {C_CPU: 1, C_TEA: 2, C_NPU: 3}[c]
        ax.fill_between(x, F - e, F + e, color=c, alpha=0.2, lw=0, zorder=z)
        ax.plot(x, F, color=c, ls=ls, lw=0.9 if c != C_NPU else 1.0, label=lab, zorder=z + 0.5)
    if cv == "torsion":
        ax.set_xlim(0, 215)
        ax.set_xticks([0, 60, 120, 180])
    else:
        ax.set_xlim(1.5, 2.65)
    ax.set_ylim(0, None)
    ax.set_xlabel(xl)
    ax.set_ylabel("free energy (eV)")
    letter(ax, "ef"[j], x=-0.34, y=1.08)

# ------------------------------------------------------------------ g: temperatures -----------------------------------
tn, td = pj["table"]["npu"]["T"], pj["table"]["digital"]["T"]
items = [  # label, [(delta, uncertainty)] (s.e. of the difference, or s.d. of one CPU window for single runs)
    ("H$^+$(H$_2$O)$_{21}$", [(tn[0] - td[0], np.hypot(tn[1], td[1]))]),
    ("H$^+$(H$_2$O)$_{21}$ H", [(num("cl.dT.H"), num("cl.dT.H.se"))]),
    ("H$^+$(H$_2$O)$_{21}$ O", [(num("cl.dT.O"), num("cl.dT.O.se"))]),
]
for T in (600, 900):
    for q, lab in (("T", ""), ("T_Li", " Li")):
        pts = []
        for tag in ("s1", "s2"):
            n, w = argy_win(T, tag)
            pts.append((n[q] - w[q].mean(), w[q].std(ddof=1)))
        items.append((f"argyr.\n{T} K{lab}", pts))
items.append(("C$_{26}$H$_{16}$", [(num("re.dT.split"), num("re.dT.split.se"))]))
ax = fig.add_axes([cols[2] + 0.04, bot, wid - 0.04, hgt])
n = len(items)
for i, (lab, pts) in enumerate(items):
    for j, (dT, e) in enumerate(pts):
        y = n - 1 - i + (0.17 * (j - 0.5) * 2 if len(pts) > 1 else 0)
        ax.errorbar(dT, y, xerr=e, fmt="D", ms=2.6, color=C_NPU, mec="white", mew=0.4, capsize=1.3, lw=0.6)
ax.axvline(0, color=C_CPU, lw=0.5)
ax.set_yticks(range(n), [i[0].replace("\n", " ").replace("argyr.", "Li$_6$PS$_5$Cl") for i in items][::-1], fontsize=6.0)
ax.tick_params(axis="y", length=0, pad=2)
ax.set_xlim(-14, 14)
ax.set_xlabel("$T_{\\mathrm{photonic}} - T_{\\mathrm{CPU}}$ (K)")
letter(ax, "g", x=-0.62, y=1.08)

# ------------------------------------------------------------------ h: stability over 8 h -----------------------------
ax = fig.add_axes([cols[3], bot, wid, hgt])
allT = []
for i, (k, Ts) in enumerate(sorted(pj["T_segments"].items())):
    Ts = np.array(Ts)
    allT += list(Ts)
    ax.plot((np.arange(len(Ts)) + 0.5) * 0.25, Ts, color=C_NPU, lw=0.5, alpha=0.4 + 0.15 * i)
ax.axhline(td[0], color=C_CPU, lw=0.7)
ax.axhspan(td[0] - np.std(allT), td[0] + np.std(allT), color=GRID, lw=0, zorder=0)
ax.set_xlim(0, 8.3)
ax.set_xticks([0, 2, 4, 6, 8])
ax.set_ylim(270, 330)
ax.set_xlabel("time on photonic processor (h)")
ax.set_ylabel("mean temperature per 15 min (K)")
letter(ax, "h", x=-0.34, y=1.08)
save(fig, "fig4")
print("segment T sd", np.std(allT), "n", len(allT))
