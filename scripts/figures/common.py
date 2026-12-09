"""Shared paths, Nature-style settings and colours for the paper figures.

Every figure is one composed file (PDF for LaTeX, PNG for checking), 180 mm wide for two columns or 88 mm for one,
Liberation Sans (metric-compatible with Arial) at 7 pt, bold lowercase panel letters at 8 pt, no panel titles.
Run a figure script with the photomlip venv: ../../photomlip/.venv/bin/python fig1.py
Environment (optional): PHOTOMLIP_DATA, the root of the input files (default: the project root; for the published
data, the unpacked paper_bundle of the Zenodo record); PHOTOMLIP_OUT, a directory for numbers.json and the figures
(default: ../numbers and ./out).
"""

import json
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(os.environ.get("PHOTOMLIP_DATA", HERE.parents[1])).resolve()  # project root or unpacked bundle
PM = ROOT / "photomlip"                   # code, runs and NPU results
RES = PM / "results" / "mlip"
M2 = ROOT / "results" / "m2"              # hardware characterization (2026-10-30)
M243 = ROOT / "raw" / "photonic_20261208" / "results" / "m2"  # call timing with driver 2.4.3 (2026-12-08), used for all times
DATA = ROOT / "paper" / "figures" / "data"  # compact copies of cluster-side analysis files
OUT = pathlib.Path(os.environ["PHOTOMLIP_OUT"]) / "figures" if "PHOTOMLIP_OUT" in os.environ else HERE / "out"

MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM                # two-column and one-column widths

# entities keep one colour in all figures (Okabe-Ito based)
C_NPU = "#D55E00"       # photonic processor
C_CPU = "#1A1A1A"       # CPU reference (same network in exact arithmetic)
C_TEA = "#8C8C8C"       # teacher
SYS = {"cluster": "#0072B2", "argyrodite": "#009E73", "reaction": "#CC79A7"}
ERR = {"noise": "#56B4E9", "weights": "#E69F00", "bits": "#7F4F24", "gain": "#5E5E5E"}
ERR_MARK = {"noise": "o", "weights": "s", "bits": "^", "gain": "D"}
INK2 = "#4D4D4D"
GRID = "#E6E6E6"


def style():
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "lines.linewidth": 1.0,
        "lines.markersize": 3.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.handlelength": 1.6, "legend.borderaxespad": 0.3, "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "pdf.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
    })


def letter(ax, s, x=-0.16, y=1.0, fig=None):
    """bold lowercase panel letter at the top left of an axes (or of a figure position if fig is given)"""
    if fig is not None:
        fig.text(x, y, s, fontsize=8, fontweight="bold", va="top", ha="left")
    else:
        ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="left")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    print("wrote", OUT / f"{name}.pdf")


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def half_l1(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()


NUMBERS = (pathlib.Path(os.environ["PHOTOMLIP_OUT"]) if "PHOTOMLIP_OUT" in os.environ else HERE.parent / "numbers") / "numbers.json"  # make_numbers.py


def num(key):
    """a value from the numbers file (the same values the manuscript prints)"""
    if not hasattr(num, "_d"):
        num._d = json.loads(NUMBERS.read_text())
    return num._d[key]["value"]


RAW = ROOT / "raw"                                   # raw-data snapshots (not in the paper repository)


def today():
    """throughput R (MAC/s) and fixed time per product call t_c (s) of today's photonic processor (driver 2.4.3,
    256 x 256 weights resident; as hw.R and hw.tc in paper/numbers/make_numbers.py)"""
    d = load(M243 / "b5_latency_qant_20261208_123201" / "summary.json")["linear_preloaded_weights_n256_vs_batch"]
    R = 256 * 256 * 999 / ((d["1000"]["wall_ms"] - d["1"]["wall_ms"]) * 1e-3)
    return R, d["1"]["wall_ms"] * 1e-3 - 256 * 256 / R
