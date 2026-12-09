"""B2: dynamic range and scaling.

Is the error absolute, or relative to each input vector, the whole batch, each weight row or the whole matrix?
This decides how inputs and weights must be normalized. Also: is the computation linear (superposition)?

a) scale x or W by 2^k (exact in bf16) and compare error size and error pattern with k = 0
b) mixed batch: rows of x at different scales in one call, compared with homogeneous batches
c) mixed weight rows: rows of W at different scales in one matrix
d) one large element among small ones, in x and in W
e) superposition y(x1 + x2) vs y(x1) + y(x2)
f) input distributions: uniform, Laplace, Student-t, sparse
"""

import numpy as np

from ..dtypes import bf, f64
from ..metrics import full_scale, pattern_corr, repeat_stats, rms
from ..runner import run
from .common import repeat_linear, uniform


def body(be, ref, rng, quick):
    R = 4 if quick else 10
    B, N, K = (20, 32, 32) if quick else (80, 256, 256)
    W, x0 = uniform(rng, N, K), uniform(rng, B, K)
    s, arr = {}, {}

    def measure(x, w, key):
        ys = repeat_linear(be, x, w, R)
        y_ref = ref.linear(x, w)
        arr[key] = ys
        return ys, y_ref, full_scale(f64(x), f64(w))

    # a) homogeneous scaling
    for which in ("x", "W"):
        out, pat0 = {}, None
        for k in (0, -12, -8, -6, -4, -2, 2, 4):
            x, w = (x0 * 2.0**k, W) if which == "x" else (x0, W * 2.0**k)
            ys, y_ref, fs = measure(bf(x), bf(w), f"a_{which}_{k}")
            st = repeat_stats(ys, y_ref, fs)
            pat = (ys.mean(0) - y_ref) / 2.0**k
            if k == 0:
                pat0 = pat
            st["sys_pattern_corr_with_k0"] = pattern_corr(pat, pat0)
            out[k] = st
        s[f"a_scale_{which}"] = out

    # b) mixed scales across the rows of one batch
    scales = np.array([0, -2, -4, -6, -8])
    row_s = scales[np.arange(B) % len(scales)]
    ys, y_ref, fs = measure(bf(x0 * 2.0 ** row_s[:, None]), W, "b_mixed_batch")
    s["b_mixed_batch"] = {
        int(k): {"total_rel_fs": rms((ys - y_ref)[:, row_s == k]) / rms(fs[row_s == k]),
                 "homogeneous_total_rel_fs": s["a_scale_x"][int(k)]["total_rel_fs"]}
        for k in scales}

    # c) mixed scales across the rows of W
    w_s = scales[np.arange(N) % len(scales)]
    ys, y_ref, fs = measure(x0, bf(W * 2.0 ** w_s[:, None]), "c_mixed_rows")
    s["c_mixed_weight_rows"] = {
        int(k): {"total_rel_fs": rms((ys - y_ref)[..., w_s == k]) / rms(fs[:, w_s == k]),
                 "homogeneous_total_rel_fs": s["a_scale_W"][int(k)]["total_rel_fs"]}
        for k in scales}

    # d) one large element among small ones
    d = {}
    small = bf(x0 / 64)
    x_out = small.copy()
    x_out[:, 0] = bf(np.sign(rng.uniform(-1, 1, B)))
    for key, x, w in (("x_full", x0, W), ("x_small", small, W), ("x_small_plus_outlier", x_out, W)):
        ys, y_ref, fs = measure(x, w, f"d_{key}")
        d[key] = {"abs_total": rms(ys - y_ref), "abs_sys": repeat_stats(ys, y_ref)["sys"]}
    W_small = bf(W / 64)
    W_out = W_small.copy()
    W_out[:, 0] = bf(np.sign(rng.uniform(-1, 1, N)))
    for key, w in (("W_small", W_small), ("W_small_plus_outlier_column", W_out)):
        ys, y_ref, fs = measure(x0, w, f"d_{key}")
        d[key] = {"abs_total": rms(ys - y_ref), "abs_sys": repeat_stats(ys, y_ref)["sys"]}
    s["d_outliers"] = d

    # e) superposition
    x1, x2 = uniform(rng, B, K, scale=0.5), uniform(rng, B, K, scale=0.5)
    x12 = bf(f64(x1) + f64(x2))  # the sum may round in bf16; the reference terms below remove that rounding
    y1, _, _ = measure(x1, W, "e_y1")
    y2, _, _ = measure(x2, W, "e_y2")
    y12, _, fs12 = measure(x12, W, "e_y12")
    lin_dev = y12.mean(0) - y1.mean(0) - y2.mean(0) - (ref.linear(x12, W) - ref.linear(x1, W) - ref.linear(x2, W))
    noise = np.sqrt(sum(repeat_stats(y, y.mean(0))["noise"] ** 2 for y in (y1, y2, y12)) / R)
    s["e_superposition"] = {"nonlinearity_rel_fs": rms(lin_dev) / rms(fs12), "noise_floor_rel_fs": noise / rms(fs12),
                            "sys_y12_rel_fs": repeat_stats(y12, ref.linear(x12, W), fs12)["sys_rel_fs"]}

    # f) input distributions, all with the rms of U(-1, 1)
    target = 1 / np.sqrt(3)
    dists = {
        "uniform": x0,
        "laplace": rng.laplace(0, 1, (B, K)),
        "student_t3": rng.standard_t(3, (B, K)),
        "sparse_10pct": rng.uniform(-1, 1, (B, K)) * (rng.uniform(0, 1, (B, K)) < 0.1),
    }
    f = {}
    for key, x in dists.items():
        x = bf(f64(x) * target / np.sqrt(np.mean(f64(x) ** 2)))
        ys, y_ref, fs = measure(x, W, f"f_{key}")
        st = repeat_stats(ys, y_ref, fs)
        st["max_abs_x"] = float(np.abs(f64(x)).max())
        f[key] = st
    s["f_distributions"] = f
    return s, arr


if __name__ == "__main__":
    run("b2_range", body, default_seed=22)
