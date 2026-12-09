"""Supplementary Figure (FlashMD): do long-stride integration and analog matrix products stack?
FlashMD (pet-omatpes-v2, 16 fs stride, Langevin thermostat with 100 fs time constant), argyrodite at 600 K, 100 ps per run,
errors on all 72 dense weight matrices; changes relative to exact FlashMD (8 runs).
a  Temperature shift against the error level per product: random noise, fixed weight error, common gain (magnitude of a
   negative gain); FlashMD (filled, solid) and the two-layer student under the same error models (open, dashed).
b  Temperature shift of each run for fixed weight errors and for the processor's error mix (fixed 0.8 % + random 0.4 %,
   without and with a residual gain of -0.01 %); same seed = same error realization.
c  Li-S distribution change (half L1) and d  Li diffusion coefficient relative to exact FlashMD; grey: range of single
   exact runs. Error bars: standard error over runs.
Data: data/flashmd_analysis.json (gpu_cluster 56320, 56381); student: runs/precision_argy_H_2L_ep300_baoab/analysis.json.
"""

import numpy as np

from common import num, C_CPU, C_NPU, DATA, ERR, ERR_MARK, GRID, INK2, PM, W2, letter, load, plt, save, style

style()
F = load(DATA / "flashmd_analysis.json")
tab, grp = F["table"], F["groups"]
S = load(PM / "runs" / "precision_argy_H_2L_ep300_baoab" / "analysis.json")["table"]
T0, Ts0 = tab["digital"]["T_mean"][0], S["digital"]["T_mean"][0]
fig = plt.figure(figsize=(W2, 112 / 25.4))
LAB = {"noise": "random noise", "weights": "fixed weight error", "gain": "common gain"}

ax = fig.add_axes([0.065, 0.60, 0.40, 0.37])
for mode in ("noise", "weights", "gain"):
    rows = []
    for k, v in tab.items():
        if k.startswith(f"flashmd+{mode}:") and "," not in k:
            lev = abs(float(k.split(":")[1])) * 100
            rows.append((lev, v["T_mean"][0] - T0, v["T_mean"][1]))
    rows.sort()
    x, y, e = np.array(rows).T
    ax.errorbar(x, y, yerr=e, marker=ERR_MARK[mode], ms=3, color=ERR[mode], lw=0.9, capsize=1.2, label=LAB[mode])
    srows = []
    for k, v in S.items():
        if k.startswith(f"inject:{mode}:"):
            lev = abs(float(k.split(":")[2])) * 100
            if lev >= 0.2:
                srows.append((lev, v["T_mean"][0] - Ts0, v["T_mean"][1]))
    srows.sort()
    if srows:
        x, y, e = np.array(srows).T
        ax.errorbar(x, y, yerr=e, marker=ERR_MARK[mode], ms=3, color=ERR[mode], mfc="white", lw=0.7, ls="--",
                    capsize=1.2)
ax.axhspan(-2, 2, color=GRID, lw=0, zorder=0)
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_xscale("log")
ax.set_xlim(0.03, 6)
ax.set_xticks([0.05, 0.1, 0.5, 1, 4], ["0.05", "0.1", "0.5", "1", "4"])
ax.set_xlabel("error level per product (%)")
ax.set_ylabel("temperature shift (K)")
ax.legend(loc="lower left", fontsize=5.8)
letter(ax, "a", x=-0.15, y=1.04)

ax = fig.add_axes([0.56, 0.60, 0.42, 0.37])
sets = [("fixed\n0.25 %", "flashmd+weights:0.0025"), ("fixed\n0.5 %", "flashmd+weights:0.005"),
        ("fixed\n1 %", "flashmd+weights:0.01"), ("processor\nerror mix", "flashmd+weights:0.008,noise:0.004"),
        ("mix + gain\n−0.01 %", "flashmd+weights:0.008,noise:0.004,gain:-0.0001")]
cmap = plt.get_cmap("tab10")
for i, (lab, k) in enumerate(sets):
    for r in grp[k]:
        sd = int(r["run"].split("_s")[-1])
        ax.plot(i + (sd - 3.5) * 0.06, r["T_mean"] - T0, "o", ms=2.8, color=cmap(sd), mec="white", mew=0.3)
    ax.errorbar(i + 0.33, tab[k]["T_mean"][0] - T0, yerr=tab[k]["T_mean"][1], fmt="_", ms=6, color=C_CPU, lw=0.8,
                capsize=1.5)
ax.axhspan(-2, 2, color=GRID, lw=0, zorder=0)
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_xticks(range(len(sets)), [s[0] for s in sets], fontsize=5.5)
ax.set_xlim(-0.5, len(sets) - 0.3)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("temperature shift (K)")
letter(ax, "b", x=-0.15, y=1.04)

ex = np.array(tab["digital"]["dRDF_runs_vs_digital"])
D0 = tab["digital"]["D_Li"][0]
for j, (key, ylab) in enumerate((("dRDF_vs_digital", "Li–S distribution change (half L1)"),
                                 ("D_Li", "$D_{\\mathrm{Li}}$ / $D_{\\mathrm{Li}}$(exact FlashMD)"))):
    ax = fig.add_axes([0.105 + j * 0.30, 0.09, 0.20, 0.36])
    for mode in ("noise", "weights", "gain"):
        rows = []
        for k, v in tab.items():
            if k.startswith(f"flashmd+{mode}:") and "," not in k:
                lev = abs(float(k.split(":")[1])) * 100
                if key == "D_Li":
                    rows.append((lev, v["D_Li"][0] / D0, v["D_Li"][1] / D0))
                else:
                    rows.append((lev, v[key], 0.0))
        rows.sort()
        x, y, e = np.array(rows).T
        ax.errorbar(x, y, yerr=e if key == "D_Li" else None, marker=ERR_MARK[mode], ms=3, color=ERR[mode], lw=0.9,
                    capsize=1.2)
    if key == "D_Li":
        ax.axhline(1, color=C_CPU, lw=0.5)
        ax.set_ylim(0.5, 1.6)
    else:
        ax.axhspan(0, ex.max(), color=GRID, lw=0, zorder=0)
        ax.set_ylim(0, 0.014)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 6)
    ax.set_xticks([0.1, 1], ["0.1", "1"])
    ax.set_xlabel("error level (%)")
    ax.set_ylabel(ylab)
    letter(ax, "cd"[j], x=-0.42, y=1.04)
# ------------------------------------------------------------------ e: thermostat time constant -----------------------
ax = fig.add_axes([0.70, 0.09, 0.28, 0.36])
num("fm.T.exact")  # loads the numbers file
taus = [x for x in (25, 50, 100, 200, 400) if f"fm.tau{x}.g01.dT" in num._d]
for lab, k, c, m in (("common gain $-0.1$ %", "g01", ERR["gain"], "D"), ("processor error mix", "mix", C_NPU, "*")):
    y = np.array([num(f"fm.tau{x}.{k}.dT") for x in taus])
    e = np.array([num(f"fm.tau{x}.{k}.se") for x in taus])
    ax.errorbar(taus, y, yerr=e, fmt=m + "-", ms=4 if m == "D" else 6, color=c, mec="white", mew=0.4, lw=0.8, capsize=1.5,
                label=lab)
ax.axhspan(-2, 2, color=GRID, lw=0, zorder=0)
ax.axhline(0, color=C_CPU, lw=0.5)
ax.set_xscale("log")
ax.set_xticks(taus, [str(x) for x in taus])
ax.minorticks_off()
ax.set_xlabel("thermostat time constant (fs)")
ax.set_ylabel("temperature shift (K)")
ax.legend(loc="lower left", fontsize=6.0)
letter(ax, "e", x=-0.28, y=1.04)

save(fig, "figS4")
