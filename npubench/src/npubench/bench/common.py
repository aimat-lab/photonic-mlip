import numpy as np

from ..dtypes import bf
from ..metrics import pattern_corr


def uniform(rng, *shape, scale=1.0):
    """bf16-rounded U(-scale, scale) array."""
    return bf(rng.uniform(-scale, scale, shape))


def repeat_linear(be, x, w, R):
    return np.stack([be.linear(x, w) for _ in range(R)])


def repeat_tcos(be, u, v, R):
    return np.stack([be.tcos(u, v) for _ in range(R)])


def split_half_corr(ys, y_ref):
    """Correlation of the systematic error estimated from two halves of the repeats: the ceiling for any
    pattern correlation computed from noisy means of this many repeats."""
    h = ys.shape[0] // 2
    a, b = ys[:h].mean(0) - y_ref, ys[h:2 * h].mean(0) - y_ref
    return pattern_corr(a, b)
