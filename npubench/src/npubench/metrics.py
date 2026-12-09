"""Error metrics. Analog error scales with the signal range, so errors are reported relative to the
full scale fs = |x| @ |W|.T as well as to the spread of the exact outputs."""

import numpy as np


def rms(a):
    a = np.asarray(a, dtype=np.float64)  # bf16 inputs would otherwise be squared and summed in bf16
    return float(np.sqrt(np.mean(np.square(a))))


def full_scale(x, w):
    return np.abs(x) @ np.abs(w).T


def repeat_stats(ys, y_ref, fs=None):
    """Split the error of R repeated outputs ys (R, ...) for identical inputs into systematic and noise parts.

    sys: rms of (mean over repeats - exact), corrected for the noise left in the mean.
    noise: rms deviation of single outputs from their mean (unbiased).
    """
    R = ys.shape[0]
    mean = ys.mean(0)
    total = rms(ys - y_ref)
    noise = rms(ys - mean) * np.sqrt(R / (R - 1)) if R > 1 else float("nan")
    sys2 = rms(mean - y_ref) ** 2 - (noise**2 / R if R > 1 else 0.0)
    sys = float(np.sqrt(max(sys2, 0.0)))
    out = {"total": total, "sys": sys, "noise": noise, "ref_std": float(np.std(y_ref))}
    out["total_rel_std"] = total / out["ref_std"]
    out["bits_vs_std"] = float(np.log2(out["ref_std"] / total)) if total > 0 else float("inf")
    if fs is not None:
        s = rms(fs)
        out.update(total_rel_fs=total / s, sys_rel_fs=sys / s, noise_rel_fs=noise / s)
    return out


def pattern_corr(a, b):
    """Correlation of two error patterns (e.g. systematic errors of two runs)."""
    a, b = np.ravel(a) - np.mean(a), np.ravel(b) - np.mean(b)
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else float("nan")


def gain_offset_residual(mean, y_ref):
    """Fraction of the systematic error left after a per-output (last axis) gain and offset fit."""
    m, r = mean.reshape(-1, mean.shape[-1]), y_ref.reshape(-1, y_ref.shape[-1])
    resid = np.empty_like(m)
    for j in range(m.shape[1]):
        A = np.stack([r[:, j], np.ones(len(r))], 1)
        coef, *_ = np.linalg.lstsq(A, m[:, j], rcond=None)
        resid[:, j] = m[:, j] - A @ coef
    e = rms(m - r)
    return rms(resid) / e if e > 0 else float("nan")


def fourier_fit(u, y, n_harm):
    """Least-squares fit y = a0 + sum_n a_n cos(n u) + b_n sin(n u). Returns (a, b) with a[0] the DC term."""
    cols = [np.ones_like(u)]
    for n in range(1, n_harm + 1):
        cols += [np.cos(n * u), np.sin(n * u)]
    coef, *_ = np.linalg.lstsq(np.stack(cols, 1), y, rcond=None)
    a = np.concatenate([[coef[0]], coef[1::2]])
    b = np.concatenate([[0.0], coef[2::2]])
    return a, b


def harmonic_content(u, y, n_harm=9):
    """Fourier fit of a tcos sweep on the wrapped phase. Returns (a, b, rel): rel[0] = a0 / a1 and
    rel[n] = sqrt(a_n^2 + b_n^2) / a1, so rel[1] is the phase error and rel[3] the 3rd harmonic."""
    u = np.angle(np.exp(1j * np.asarray(u, dtype=np.float64)))
    a, b = fourier_fit(u, np.asarray(y, dtype=np.float64), n_harm)
    rel = np.hypot(a, b) / a[1]
    rel[0], rel[1] = a[0] / a[1], b[1] / a[1]
    return a, b, rel
