"""Figure 2: the three test systems and the validation of their students against the teachers (all MD with BAOAB).

a  H+(H2O)21 (64 atoms), proton transfer; b  Li6PS5Cl cell (52 atoms), lithium diffusion;
c  C26H16: twisted E isomer, Z isomer and cis dihydroperopyrene, with the two reaction coordinates.
d  O-O distance distribution of the cluster at 300 K: CPU reference (16 x 50 ps) and teacher (8 x 50 ps).
e  Li-S distance distribution of the argyrodite at 600 and 900 K: CPU reference and teacher (8 x 100 ps each).
f, g  Free-energy profiles of the reaction at 500 K (umbrella sampling, WHAM): torsion and forming C-C distance.
"""

import numpy as np
from ase.data.colors import jmol_colors
from ase.io import read

from common import (C_CPU, C_TEA, DATA, PM, RES, SYS, W2, letter, load, plt, save, style)

style()
fig = plt.figure(figsize=(W2, 108 / 25.4))


def rotmat(rot):
    """rotation matrix for an ASE rotation string such as '10x,20y,0z'"""
    from ase.utils import rotate
    return rotate(rot)


RADIUS = {1: 0.30, 3: 0.55, 6: 0.48, 8: 0.55, 15: 0.62, 16: 0.66, 17: 0.62}
COLOR = {1: (1.0, 1.0, 1.0), 3: tuple(jmol_colors[3]), 6: (0.55, 0.55, 0.55), 8: (0.90, 0.10, 0.10),
         15: tuple(jmol_colors[15]), 16: tuple(jmol_colors[16]), 17: tuple(jmol_colors[17])}


def draw(ax, atoms, rot, bonds=(), dashed=(), cell=False, scale=1.0, lw=0.5):
    """atoms as circles and bonds as lines, painted back to front in the projection given by rot"""
    R = rotmat(rot)
    p = (atoms.positions - atoms.positions.mean(0)) @ R
    items = []
    for i, j, ls in [(i, j, "-") for i, j in bonds] + [(i, j, (0, (2, 1.5))) for i, j in dashed]:
        items.append((min(p[i, 2], p[j, 2]) - 0.01, "bond", (i, j, ls)))
    for k in range(len(atoms)):
        items.append((p[k, 2], "atom", k))
    for _, kind, x in sorted(items, key=lambda s: s[0]):
        if kind == "bond":
            i, j, ls = x
            ax.plot(p[[i, j], 0], p[[i, j], 1], color="#3A3A3A", lw=0.9 if ls == "-" else 0.6, ls=ls,
                    solid_capstyle="round", zorder=1)
        else:
            z = atoms.numbers[x]
            ax.add_patch(plt.Circle(p[x, :2], RADIUS[z] * scale, fc=COLOR[z], ec="#202020", lw=lw, zorder=2))
            ax.patches[-1].set_zorder(2 + p[x, 2] * 1e-3)
    if cell:
        c = atoms.cell.array
        corners = np.array([[a, b, d] for a in (0, 1) for b in (0, 1) for d in (0, 1)], float) @ c
        q = (corners - atoms.positions.mean(0)) @ R
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count("1") == 1:
                    ax.plot(q[[a, b], 0], q[[a, b], 1], color="#202020", lw=0.6, ls=":", zorder=0.5)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")


def covalent(atoms, pairs):
    """bonded pairs: element pairs with a distance cutoff, e.g. {(1, 8): 1.25, (6, 6): 1.75}"""
    d = atoms.get_all_distances()
    out = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            key = tuple(sorted((atoms.numbers[i], atoms.numbers[j])))
            if key in pairs and d[i, j] < pairs[key]:
                out.append((i, j))
    return out


def hbonds(atoms, rmin=1.3, rmax=2.3):
    """O...H contacts of H atoms that are not covalently bound to that O (proton-transfer paths)"""
    d = atoms.get_all_distances()
    O, H = np.flatnonzero(atoms.numbers == 8), np.flatnonzero(atoms.numbers == 1)
    out = []
    for h in H:
        own = O[np.argmin(d[h, O])]
        for o in O:
            if o != own and rmin < d[h, o] < rmax:
                out.append((h, o))
    return out


# ------------------------------------------------------------------ structures ----------------------------------------
cl = read(PM / "npu_inputs" / "hw21_T300_s12_every50.extxyz", 0)
ax = fig.add_axes([0.0, 0.55, 0.22, 0.42])
draw(ax, cl, "10x,20y,0z", bonds=covalent(cl, {(1, 8): 1.25}), dashed=hbonds(cl), scale=0.62, lw=0.45)
ax.text(0.5, -0.04, "H$^+$(H$_2$O)$_{21}$, proton transfer", transform=ax.transAxes, ha="center", va="top",
        color=SYS["cluster"], fontsize=6.8)
letter(ax, "a", x=0.0, y=1.02)

ar = read(PM / "data" / "ref_argy" / "argy_n52_T1100_strain+0.000_swap0_s13_matpes-r2scan-0.extxyz", 0)
ax = fig.add_axes([0.25, 0.55, 0.22, 0.42])
draw(ax, ar, "15x,25y,0z", cell=True, scale=0.85)
ax.text(0.5, -0.04, "Li$_6$PS$_5$Cl, lithium diffusion", transform=ax.transAxes, ha="center", va="top",
        color=SYS["argyrodite"], fontsize=6.8)
letter(ax, "b", x=0.0, y=1.02)

st = {a.info["window"]: a for a in read(PM / "data" / "peropyrene" / "perop_us_starts.extxyz", ":")}
names = [("tors_150", "twisted E"), ("tors_000", "Z"), ("dform_1.60", "cis product")]
for i, (k, lab) in enumerate(names):
    ax = fig.add_axes([0.50 + i * 0.17, 0.60, 0.15, 0.34])
    a = st[k].copy()
    draw(ax, a, "0x,0y,0z" if k != "tors_150" else "0x,40y,0z", bonds=covalent(a, {(6, 6): 1.75, (1, 6): 1.25}),
         scale=0.75, lw=0.4)
    ax.text(0.5, -0.06, lab, transform=ax.transAxes, ha="center", va="top", fontsize=6.8)
fig.text(0.665, 0.955, "torsion", ha="center", fontsize=6.5, color=SYS["reaction"])
fig.text(0.835, 0.955, "ring closing ($d_{\\mathrm{CC}}$)", ha="center", fontsize=6.5, color=SYS["reaction"])
for x0 in (0.645, 0.815):
    fig.patches.append(plt.matplotlib.patches.FancyArrowPatch((x0 - 0.01, 0.935), (x0 + 0.05, 0.935),
                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6, lw=0.7, color=SYS["reaction"]))
letter(None, "c", x=0.495, y=0.99, fig=fig)
fig.text(0.84, 0.555, "C$_{26}$H$_{16}$, ring-closing reaction", ha="center", fontsize=6.8, color=SYS["reaction"])

# ------------------------------------------------------------------ d: O-O --------------------------------------------
HR = load(DATA / "hist_runs.json")


def band(ax, bins, runs, c, ls, lab=None, off=0.0, z=2):
    """mean of the per-run normalized histograms (density) with +-1 standard error over runs"""
    b = np.array(bins)
    w = np.diff(b)
    H = np.array(runs) / w
    m, se = H.mean(0), H.std(0, ddof=1) / np.sqrt(len(H))
    x = 0.5 * (b[1:] + b[:-1])
    ax.fill_between(x, m - se + off, m + se + off, color=c, alpha=0.25, lw=0, zorder=z - 0.5)
    ax.plot(x, m + off, color=c, ls=ls, lw=0.9, label=lab, zorder=z)
    return x


ax = fig.add_axes([0.06, 0.09, 0.19, 0.36])
band(ax, HR["OO"]["bins"], HR["OO"]["cpu"], C_CPU, "-", "student (CPU)", z=2)
band(ax, HR["OO"]["bins"], HR["OO"]["teacher"], C_TEA, (0, (3, 1.5)), "teacher", z=3)
ax.set_xlim(2.2, 8)
ax.set_ylim(0, None)
ax.set_xlabel("O–O distance (Å)")
ax.set_ylabel("probability density (Å$^{-1}$)")
ax.legend(loc="upper left")
letter(ax, "d", x=-0.32, y=1.08)

# ------------------------------------------------------------------ e: Li-S -------------------------------------------
ax = fig.add_axes([0.31, 0.09, 0.19, 0.36])
for T, off in ((600, 0.0), (900, 1.6)):
    hh = HR[f"LiS{T}"]
    x = band(ax, hh["bins"], hh["cpu"], C_CPU, "-", "student (CPU)" if T == 600 else None, off=off, z=2)
    band(ax, hh["bins"], hh["teacher"], C_TEA, (0, (3, 1.5)), "teacher" if T == 600 else None, off=off, z=3)
    ax.text(x[-1], off + 0.28, f"{T} K", ha="right", fontsize=6.5)
ax.set_xlabel("Li–S distance (Å)")
ax.set_ylabel("probability density (Å$^{-1}$, offset)")
ax.set_ylim(0, None)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47))
letter(ax, "e", x=-0.32, y=1.08)

# ------------------------------------------------------------------ f, g: free energies -------------------------------
# independent runs pooled per window (scripts/peropyrene/pmf_seeds.py; shading: s.e. from the spread between runs); the
# teacher's ring-closure profile is the single reference run (block s.e.)
SEEDS = RES / "perop_seeds"
for j, (cv, xl, sl) in enumerate((("torsion", "torsion angle (°)", slice(None)),
                                  ("dform_cis", "forming C–C distance (Å)", slice(None)))):
    ax = fig.add_axes([0.57 + j * 0.23, 0.09, 0.18, 0.36])
    tea = SEEDS / "pmf_torsion_teacher.json" if cv == "torsion" else DATA / f"perop_teacher_baoab_pmf_{cv}.json"
    for f, c, ls, lab in ((SEEDS / f"pmf_{cv}_cpu.json", C_CPU, "-", "student (CPU)"),
                          (tea, C_TEA, "--", "teacher")):
        d = load(f)
        x = np.array(d["centres"], float)
        F = np.array([np.nan if v is None else v for v in d["F_eV"]], float)
        e = np.array([np.nan if v is None else v for v in d["err_eV"]], float)
        F[~np.isfinite(e)] = np.nan  # edge bins not sampled by every run (or block) have no error and are left out
        F -= np.nanmin(F)
        ax.fill_between(x, F - e, F + e, color=c, alpha=0.2, lw=0, zorder=1 if c == C_CPU else 2)
        ax.plot(x, F, color=c, ls=(0, (3, 1.5)) if ls == "--" else ls, lw=0.9, label=lab, zorder=2 if c == C_CPU else 3)
    if cv == "torsion":
        ax.set_xlim(0, 215)
        ax.set_xticks([0, 60, 120, 180])
    else:
        ax.set_xlim(1.5, 2.65)
    ax.set_ylim(0, None)
    ax.set_xlabel(xl)
    ax.set_ylabel("free energy (eV)")
    letter(ax, "fg"[j], x=-0.34, y=1.08)
    ax.legend(loc="upper right" if j == 0 else "lower right")

save(fig, "fig2")
