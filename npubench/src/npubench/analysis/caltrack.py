"""Plot B4 calibration tracking: tcos amplitude and harmonics, linear gain and error, and temperatures vs time.

Usage: python -m npubench.analysis.caltrack <b4 run dir> [<b4 run dir> ...] --out fig.png [--title ...]
Several run directories (e.g. back-to-back processes) share one time axis; each process start is marked.
"""

import argparse
import datetime
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..metrics import harmonic_content, rms

SLOW_S = 0.2
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # reference palette slots 1-3 (all-pairs CVD-safe)


def load(run_dir):
    d = pathlib.Path(run_dir)
    meta, summ = json.loads((d / "meta.json").read_text()), json.loads((d / "summary.json").read_text())
    z = np.load(d / "data.npz")
    t0 = summ.get("t0_unix") or datetime.datetime.strptime(meta["time_start"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    u, y_tc = z["u"].astype(np.float64), z["y_tcos"].astype(np.float64)
    rel = np.array([harmonic_content(u, y)[2] for y in y_tc])
    a1 = np.array([harmonic_content(u, y)[0][1] for y in y_tc])
    x, W = z["x"].astype(np.float64), z["W"].astype(np.float64)
    y_ref = x @ W.T
    yl = z["y_lin"].astype(np.float64)
    gain = np.array([y.ravel() @ y_ref.ravel() / (y_ref.ravel() @ y_ref.ravel()) - 1 for y in yl])
    err = np.array([rms(y - y_ref) for y in yl]) / rms(np.abs(x) @ np.abs(W).T)
    keys = summ["sensor_keys"]
    temps = {k: z["sensors"][:, keys.index(k)] for k in ("temp_pd1", "temp_pd2", "temp_pd3") if k in keys}
    return dict(t0=t0, t=z["t"].astype(np.float64), slow=z["latency"].max(1) > SLOW_S, a1=a1, rel=rel,
                gain=gain, err=err, temps=temps, name=d.name)


def plot(runs, out, title):
    T0 = min(r["t0"] for r in runs)
    fig, ax = plt.subplots(5, 1, figsize=(10, 11), sharex=True, facecolor=SURFACE,
                           gridspec_kw=dict(height_ratios=[1, 1.4, 0.8, 0.8, 0.9], hspace=0.12))
    for ir, r in enumerate(runs):
        m = (r["t0"] - T0 + r["t"]) / 60
        ok = ~r["slow"]
        ax[0].plot(m, r["a1"], color=INK2, lw=1.5)
        for k, (n, c) in enumerate(zip((3, 5, 7), SERIES)):
            ax[1].plot(m, 100 * r["rel"][:, n], color=c, lw=1.5, label=(f"{n}th" if n > 3 else "3rd") if ir == 0 else None)
        ax[2].plot(m[ok], 100 * r["gain"][ok], color=INK2, lw=1.5)
        ax[3].plot(m[ok], 100 * r["err"][ok], color=INK2, lw=1.5)
        for (k, v), c in zip(r["temps"].items(), SERIES):
            ax[4].plot(m, v, color=c, lw=1.5, label=k.replace("temp_", "").upper() if ir == 0 else None)
        for a in ax:
            for tc in m[r["slow"]]:
                a.axvline(tc, color=MUTED, lw=0.8, zorder=0)
            a.axvline(m[0], color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=0)
    labels = ["tcos fundamental\namplitude a1", "tcos harmonics\n(% of a1)", "linear gain\ndeviation (%)",
              "linear error\n(% of full scale)", "photodiode\ntemperature (°C)"]
    for a, lab in zip(ax, labels):
        a.set_facecolor(SURFACE)
        a.set_ylabel(lab, color=INK2, fontsize=9)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.tick_params(colors=INK2, labelsize=8.5, length=3)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(MUTED)
    ax[1].set_ylim(0, 1.25 * ax[1].get_ylim()[1])
    ax[1].legend(loc="upper right", fontsize=8.5, frameon=False, ncol=3, labelcolor=INK2)
    if runs[0]["temps"]:
        ax[4].legend(loc="center right", fontsize=8.5, frameon=False, ncol=3, labelcolor=INK2)
    ax[-1].set_xlabel("time since first process start (min)", color=INK2, fontsize=9)
    start = datetime.datetime.fromtimestamp(T0).strftime("%Y-%m-%d %H:%M")
    ax[0].set_title(f"{title}\nstart {start}; grey lines: calibration events (slow calls); dashed: process start",
                    loc="left", color=INK, fontsize=10)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="B4 calibration tracking")
    args = ap.parse_args()
    plot([load(r) for r in sorted(args.runs)], args.out, args.title)


if __name__ == "__main__":
    main()
