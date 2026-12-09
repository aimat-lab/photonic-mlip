import numpy as np
from ml_dtypes import bfloat16


def bf(a):
    """Round to a C-contiguous bfloat16 array (the NPU's input format)."""
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32).astype(bfloat16))


def f32(a):
    return np.asarray(a, dtype=np.float32)


def f64(a):
    return np.asarray(a, dtype=np.float64)
