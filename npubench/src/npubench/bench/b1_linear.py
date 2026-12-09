"""B1: linear accuracy and the structure of its error.

a) size sweep (N, K): does the error grow with the inner dimension K (per-product error) or not (per-output)?
b) effective weights: one-hot inputs measure W_eff. If W_eff predicts the systematic error for random inputs,
   the hardware acts as a fixed linear map with wrong weights, which calibration or hardware-aware training can absorb.
   A one-hot amplitude scan tests the input encoding for nonlinearity.
c) permutations: does the systematic error follow the values, the position along K, or the output row?
d) identity and diagonal weights; preloaded-weights path vs weights sent with the call.
"""

import numpy as np

from ..backends.bf16 import Bf16Backend
from ..dtypes import f64
from ..metrics import full_scale, gain_offset_residual, pattern_corr, repeat_stats, rms
from ..runner import run
from .common import repeat_linear, split_half_corr, uniform


def body(be, ref, rng, quick):
    R = 6 if quick else 20
    B = 16 if quick else 64
    s, arr = {}, {}
    be_bf16 = Bf16Backend()

    def case(key, x, w, reps=R, store=True):
        ys = repeat_linear(be, x, w, reps)
        y_ref = ref.linear(x, w)
        st = repeat_stats(ys, y_ref, full_scale(f64(x), f64(w)))
        st["bf16_floor_rel_fs"] = rms(be_bf16.linear(x, w) - y_ref) / rms(full_scale(f64(x), f64(w)))
        st["gain_offset_residual"] = gain_offset_residual(ys.mean(0), y_ref)
        st["split_half_corr"] = split_half_corr(ys, y_ref)
        s[key] = st
        if store:
            arr[f"{key}_x"], arr[f"{key}_w"], arr[f"{key}_ys"] = x, w, ys
        return ys, y_ref

    # a) size sweep
    shapes = [(32, 16), (32, 64)] if quick else [(256, 16), (256, 64), (256, 256), (256, 1024), (256, 2048),
                                                 (64, 256), (1024, 256)]
    for N, K in shapes:
        case(f"a_N{N}_K{K}", uniform(rng, B, K), uniform(rng, N, K))

    # b) effective weights from one-hot probes, tested on random inputs
    N = K = 32 if quick else 256
    W = uniform(rng, N, K)
    P = repeat_linear(be, np.eye(K), W, R)  # P[r, k, j] = output j for input e_k
    W_eff = P.mean(0).T
    var_eff = P.var(0, ddof=1).T / R  # variance of the W_eff estimate
    x = uniform(rng, B, K)
    ys, y_ref = case("b_random", x, W)
    m = ys.mean(0)
    pred = f64(x) @ W_eff.T
    dW = W_eff - f64(W)
    b = {
        "sys_rms": rms(m - y_ref),
        "resid_after_W_eff_rms": rms(m - pred),
        "noise_in_mean_rms": rms(ys - m) / np.sqrt(R),
        "noise_in_pred_rms": float(np.sqrt(np.mean(f64(x) ** 2 @ var_eff.T))),
        "dW_rel_rms": rms(dW) / rms(W),
        "dW_noise_floor_rel": float(np.sqrt(var_eff.mean())) / rms(W),
        "dW_row_gain_offset_residual": gain_offset_residual(W_eff.T, f64(W).T),
        "dW_col_gain_offset_residual": gain_offset_residual(W_eff, f64(W)),
    }
    # odd polynomial in the weight value: dW = c1 W + c3 W^3 (modulator nonlinearity)
    A = np.stack([f64(W).ravel(), f64(W).ravel() ** 3], 1)
    c, *_ = np.linalg.lstsq(A, dW.ravel(), rcond=None)
    b["dW_fit_c1_c3"] = c.tolist()
    b["dW_resid_after_c1_c3_frac"] = rms(dW.ravel() - A @ c) / rms(dW) if rms(dW) > 0 else float("nan")
    bins = np.linspace(0, 1, 6)
    absW = np.abs(f64(W))
    b["dW_rms_vs_absW_bins"] = [rms(dW[(absW >= lo) & (absW < hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
    sv = np.linalg.svd(dW, compute_uv=False) ** 2
    b["dW_sv_energy_top1_top5"] = [float(sv[0] / sv.sum()), float(sv[:5].sum() / sv.sum())]
    s["b_effective_weights"] = b
    arr["b_P"], arr["b_W"] = P, W

    # one-hot amplitude scan: y(a e_k) / a compared with W_eff (a = 1)
    nk = 16 if quick else 64
    scan = {}
    for a in (1.0, 0.5, 0.25, 0.125, 1 / 64, -1.0, -0.5):
        ya = repeat_linear(be, a * np.eye(K)[:nk], W, max(R // 2, 3)).mean(0) / a  # (nk, N)
        ref_a = f64(W)[:, :nk].T
        scan[str(a)] = {
            "gain_vs_W_eff": float(np.sum(ya * W_eff[:, :nk].T) / np.sum(W_eff[:, :nk].T ** 2)),
            "err_rel_W": rms(ya - ref_a) / rms(ref_a),
            "err_pattern_corr_with_dW": pattern_corr(ya - ref_a, dW[:, :nk].T),
        }
        arr[f"b_scan_{a}"] = ya
    s["b_onehot_amplitude_scan"] = scan

    # c) permutations of the same computation
    base_sys = m - y_ref
    pK, pN = rng.permutation(K), rng.permutation(N)
    ysK = repeat_linear(be, x[:, pK], W[:, pK], R)
    ysN = repeat_linear(be, x, W[pN], R)
    unpermN = np.empty_like(ysN.mean(0))
    unpermN[:, pN] = ysN.mean(0)
    Wh = be.upload(W)
    ysP = repeat_linear(be, x, Wh, R)
    s["c_permutation"] = {
        "split_half_corr_ceiling": split_half_corr(ys, y_ref),
        "corr_sys_K_permuted": pattern_corr(base_sys, ysK.mean(0) - y_ref),
        "corr_sys_rows_permuted": pattern_corr(base_sys, unpermN - y_ref),
        "corr_sys_preloaded_weights": pattern_corr(base_sys, ysP.mean(0) - y_ref),
        "preloaded_stats": repeat_stats(ysP, y_ref, full_scale(f64(x), f64(W))),
    }
    arr["c_ysK"], arr["c_ysN"], arr["c_ysP"], arr["c_pK"], arr["c_pN"] = ysK, ysN, ysP, pK, pN

    # e) block permutations along K: shuffle only inside blocks of size c, or only the order of the blocks.
    # If the hardware accumulates in tiles of size T, shuffles inside a tile keep the error and shuffles across
    # tiles change it.
    e = {}
    for c in (4, 8, 16, 32) if quick else (2, 4, 8, 16, 32, 64, 128):
        blocks = np.arange(K).reshape(-1, c)
        within = np.concatenate([rng.permutation(blk) for blk in blocks])
        order = blocks[rng.permutation(len(blocks))].ravel()
        e[c] = {}
        for kind, p in (("shuffle_within_blocks", within), ("shuffle_block_order", order)):
            ys_p = repeat_linear(be, x[:, p], W[:, p], R)
            e[c][kind] = pattern_corr(base_sys, ys_p.mean(0) - y_ref)
            arr[f"e_{kind}_{c}"], arr[f"e_{kind}_{c}_perm"] = ys_p, p
    s["e_block_permutation"] = e

    # d) identity and diagonal weights
    case("d_identity", uniform(rng, B, K), np.eye(K))
    case("d_diagonal", uniform(rng, B, K), np.diag(uniform(rng, K)))
    return s, arr


if __name__ == "__main__":
    run("b1_linear", body, default_seed=11)
