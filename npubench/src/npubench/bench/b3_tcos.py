"""B3: the periodic nonlinearity tcos(u) * v.

a) dense sweep of u over [-4pi, 4pi] for several v: Fourier model per v, amplitude linearity in v, and the
   noise as a function of u. The noise model sigma(u)^2 = s0^2 + s_phase^2 sin^2(u) + s_amp^2 cos^2(u) separates
   additive noise, phase noise and amplitude noise; comparing v tells whether noise scales with v.
b) constant u, long arrays: noise distribution, correlation between neighbouring elements, common mode per call
c) large arguments u0 + 2 pi m: how far can |u| go before the error grows (beyond bf16 rounding of u)?
d) force path: tcos(u + pi/2) vs d/du tcos(u) from the fitted series (equal for an exact cosine)
"""

import numpy as np

from ..dtypes import bf, f64
from ..metrics import fourier_fit, rms
from ..runner import run
from .common import repeat_tcos

N_HARM = 9


def body(be, ref, rng, quick):
    R = 4 if quick else 10
    n = 1024 if quick else 4096
    s, arr = {}, {}

    # a) sweep
    u = bf(np.linspace(-4 * np.pi, 4 * np.pi, n))
    uu = f64(u)
    sweep = {}
    for v in (1.0, -1.0, 0.5, 0.25, 0.1):
        ys = repeat_tcos(be, u, np.full(n, v), R)
        arr[f"a_v{v}"] = ys
        m = ys.mean(0) / v
        a, b = fourier_fit(uu, m, N_HARM)
        amp = np.hypot(a, b)
        sig2 = ys.var(0, ddof=1) / v**2  # noise variance per point, in units of v
        A = np.stack([np.ones_like(uu), np.sin(uu) ** 2, np.cos(uu) ** 2], 1)
        c, *_ = np.linalg.lstsq(A, sig2, rcond=None)
        sweep[v] = {
            "dc": float(a[0]),
            "fundamental_amp": float(amp[1]),
            "fundamental_phase_rad": float(np.arctan2(-b[1], a[1])),
            "harmonics_rel_fundamental": (amp[2:] / amp[1]).tolist(),
            "fit_resid_rms": rms(m - _series(uu, a, b)),
            "noise_rms_rel_v": float(np.sqrt(sig2.mean())),
            "noise_model_s0_sphase_samp": np.sqrt(np.clip(c, 0, None)).tolist(),
            "max_dev_from_cos_rel_v": float(np.abs(m - np.cos(uu)).max()),
        }
        if v == 1.0:
            a1, b1 = a, b
    s["a_sweep"] = sweep

    # b) constant u: noise statistics
    L = 2048 if quick else 8192
    bnoise = {}
    for u0 in (0.0, np.pi / 4, np.pi / 2, np.pi):
        ys = repeat_tcos(be, np.full(L, u0), np.ones(L), R)
        arr[f"b_u{u0:.3f}"] = ys
        dev = ys - ys.mean()
        within = ys - ys.mean(1, keepdims=True)
        lag1 = float(np.mean([np.corrcoef(w[:-1], w[1:])[0, 1] for w in within]))
        z = (dev / dev.std()).ravel()
        bnoise[f"{u0:.4f}"] = {
            "mean": float(ys.mean()),
            "noise_rms": float(dev.std()),
            "per_call_mean_std": float(ys.mean(1).std(ddof=1)),
            "expected_if_independent": float(dev.std() / np.sqrt(L)),
            "lag1_autocorr": lag1,
            "excess_kurtosis": float(np.mean(z**4) - 3),
        }
    s["b_constant_u"] = bnoise

    # c) large arguments: error against cos of the bf16-rounded argument
    base = np.linspace(-np.pi, np.pi, 512)
    big = {}
    for m_ in (0, 1, 4, 16, 64, 256, -16):
        uL = bf(base + 2 * np.pi * m_)
        ys = repeat_tcos(be, uL, np.ones(len(base)), max(R // 2, 2))
        err = ys.mean(0) - np.cos(f64(uL))
        big[m_] = {"abs_u_max": float(np.abs(f64(uL)).max()),
                   "bf16_step_at_u": float(2.0 ** (np.floor(np.log2(np.abs(f64(uL)).max())) - 7)),
                   "err_rms": rms(err),
                   "err_vs_model_rms": rms(ys.mean(0) - _series(f64(uL), a1, b1))}
    s["c_large_arguments"] = big

    # d) force path from the v = 1 fit: tcos(u + pi/2) vs tcos'(u)
    shifted = _series(uu + np.pi / 2, a1, b1)
    deriv = _series_deriv(uu, a1, b1)
    s["d_force_path"] = {"rms_diff": rms(shifted - deriv), "rms_deriv": rms(deriv), "rel": rms(shifted - deriv) / rms(deriv)}
    s["fourier_v1"] = {"a": a1.tolist(), "b": b1.tolist()}
    return s, arr


def _series(u, a, b):
    n = np.arange(len(a))
    return np.cos(np.outer(u, n)) @ a + np.sin(np.outer(u, n)) @ b


def _series_deriv(u, a, b):
    n = np.arange(len(a))
    return -np.sin(np.outer(u, n)) @ (n * a) + np.cos(np.outer(u, n)) @ (n * b)


if __name__ == "__main__":
    run("b3_tcos", body, default_seed=33)
