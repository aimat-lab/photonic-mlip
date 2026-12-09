"""B4: drift and calibration events.

A fixed sentinel (one linear call and one tcos sweep) is measured every B4_INTERVAL seconds (default 10), with latency
and sensors. Slow calls mark calibration events (slow-DAC calibration every 3 min, encoding calibration every 5 min per
the device config; on 2.4.0 they run lazily at the first call after 180 s and at the first call of each process).
The questions: does the systematic error move over time or jump at calibrations, and how do the tcos amplitude and
harmonics change between calibration states? That decides whether an emulator fitted once stays valid, and how often
hardware-aware models need re-fitting. Each sample stores the tcos Fourier fit and the linear gain and error.

Duration in minutes via the environment variable B4_MINUTES (default 25; the NPS rule is 30 min per run).
"""

import os
import time

import numpy as np

from ..metrics import full_scale, harmonic_content, pattern_corr, rms
from ..runner import run
from .common import uniform

N_HARM = 9
SLOW_S = 0.2  # a call slower than this is a calibration event


def body(be, ref, rng, quick):
    minutes = 0.5 if quick else float(os.environ.get("B4_MINUTES", 25))
    interval = float(os.environ.get("B4_INTERVAL", 10))
    W, x = uniform(rng, 256, 256), uniform(rng, 16, 256)
    u, v = uniform(rng, 2048, scale=4 * np.pi), np.ones(2048)
    y_ref, t_ref = ref.linear(x, W), ref.tcos(u, v)
    fs = full_scale(x.astype(np.float64), W.astype(np.float64))

    t, y_lin, y_tc, lat, sens = [], [], [], [], []
    t_start = time.time()
    t_end = t_start + 60 * minutes
    while time.time() < t_end:
        t0 = time.time()
        a = time.perf_counter()
        y_lin.append(be.linear(x, W))
        b = time.perf_counter()
        y_tc.append(be.tcos(u, v))
        c = time.perf_counter()
        t.append(t0)
        lat.append((b - a, c - b))
        sens.append(be.sensors() or {})
        time.sleep(max(0.0, interval - (time.time() - t0)))

    t0_unix = t[0]
    t, y_lin, y_tc, lat = np.array(t) - t0_unix, np.array(y_lin), np.array(y_tc), np.array(lat)
    keys = sorted(sens[0]) if sens[0] else []
    S = np.array([[d.get(k, np.nan) for k in keys] for d in sens]) if keys else np.zeros((len(t), 0))

    e_lin, e_tc = y_lin - y_ref, y_tc - t_ref
    yr = y_ref.astype(np.float64).ravel()
    lin_gain = np.array([y.astype(np.float64).ravel() @ yr / (yr @ yr) - 1 for y in y_lin])
    lin_err = np.array([rms(e) for e in e_lin]) / rms(fs)
    fits = [harmonic_content(u, y, N_HARM) for y in y_tc]
    fa, fb, frel = (np.array([f[i] for f in fits]) for i in range(3))

    n0 = min(5, len(t))
    p_lin, p_tc = e_lin[:n0].mean(0), e_tc[:n0].mean(0)  # early error patterns
    slow = np.where(lat.max(1) > SLOW_S)[0]
    seg = np.searchsorted(slow, np.arange(len(t)), side="right")  # segment index: calibrations seen so far
    segments = []
    for s in np.unique(seg):
        m = (seg == s) & (lat.max(1) <= SLOW_S)  # the slow sample itself is already in the new state, but keep it out
        if m.sum() < 2:
            continue
        segments.append({
            "t_start_s": float(t[seg == s][0]), "n": int(m.sum()),
            "a1": [float(fa[m, 1].mean()), float(fa[m, 1].std())],
            **{f"h{n}": [float(frel[m, n].mean()), float(frel[m, n].std())] for n in (2, 3, 4, 5, 7)},
            "linear_gain": float(lin_gain[m].mean()), "linear_err_rel_fs": float(lin_err[m].mean()),
        })
    summary = {
        "n_samples": len(t),
        "duration_min": float(t[-1] / 60),
        "interval_s": interval,
        "t0_unix": t0_unix,
        "segments": segments,
        "linear_err_rel_fs_first_last": [float(lin_err[0]), float(lin_err[-1])],
        "linear_err_rel_fs_min_max": [float(lin_err.min()), float(lin_err.max())],
        "linear_pattern_corr_vs_start": [pattern_corr(e, p_lin) for e in e_lin],
        "linear_mean_shift_rel_fs": [rms(y - y_lin[:n0].mean(0)) / rms(fs) for y in y_lin],
        "tcos_err_rms_first_last": [rms(e_tc[0]), rms(e_tc[-1])],
        "tcos_pattern_corr_vs_start": [pattern_corr(e, p_tc) for e in e_tc],
        "tcos_gain_vs_time": [float(y @ t_ref / (t_ref @ t_ref)) for y in y_tc],
        "slow_calls": [{"t_s": float(t[i]), "linear_s": float(lat[i, 0]), "tcos_s": float(lat[i, 1])} for i in slow],
        "latency_median_s": np.median(lat, 0).tolist(),
        "sensor_keys": keys,
        "sensor_min": np.nanmin(S, 0).tolist() if keys else [],
        "sensor_max": np.nanmax(S, 0).tolist() if keys else [],
    }
    arrays = {"t": t, "y_lin": y_lin, "y_tcos": y_tc, "latency": lat, "sensors": S, "W": W, "x": x, "u": u,
              "tcos_fourier_a": fa, "tcos_fourier_b": fb, "tcos_rel": frel, "linear_gain": lin_gain,
              "linear_err_rel_fs": lin_err}
    return summary, arrays


if __name__ == "__main__":
    run("b4_drift", body, default_seed=44)
