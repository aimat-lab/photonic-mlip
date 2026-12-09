"""B5, first pass: latency per call and throughput on toolkit 2.4, including the device-memory API and the KAN layer.

Records wall time and process CPU time per call: CPU << wall means the host waits (sleep or device),
CPU ~ wall means host-side work or busy polling.
"""

import time

import numpy as np

from ..dtypes import bf, f32, f64
from ..runner import run


def timed(fn, *args, reps=5):
    wall, cpu = [], []
    for _ in range(reps):
        w0, c0 = time.perf_counter_ns(), time.process_time_ns()
        out = fn(*args)
        cpu.append((time.process_time_ns() - c0) / 1e6)
        wall.append((time.perf_counter_ns() - w0) / 1e6)
    stats = {"wall_ms": float(np.median(wall)), "wall_ms_min": float(np.min(wall)),
             "wall_ms_max": float(np.max(wall)), "cpu_ms": float(np.median(cpu))}
    return stats, out


def body(be, ref, rng, quick):
    U = lambda *shape: bf(rng.uniform(-1, 1, shape))
    s = {}
    timed(be.linear, U(1, 8), U(8, 8), reps=1)  # warm-up (cold start)

    sizes = (8, 64) if quick else (8, 64, 256, 1024, 2048)
    s["linear_b1_vs_n"] = {n: timed(be.linear, U(1, n), U(n, n))[0] for n in sizes}
    W = U(256, 256)
    batches = (1, 10) if quick else (1, 10, 100, 1000)
    s["linear_n256_vs_batch"] = {b: timed(be.linear, U(b, 256), W)[0] for b in batches}

    # Resident weights: upload once, then compute with features sent from the host.
    s["upload_n256"], Wh = timed(be.upload, W)
    s["linear_preloaded_weights_n256_vs_batch"] = {b: timed(be.linear, U(b, 256), Wh)[0] for b in batches}
    nb = (64, 64) if quick else (1024, 64)
    W2, x2 = U(nb[0], nb[0]), U(nb[1], nb[0])
    s[f"linear_n{nb[0]}_b{nb[1]}"] = timed(be.linear, x2, W2)[0]
    s[f"upload_n{nb[0]}"], W2h = timed(be.upload, W2)
    s[f"linear_preloaded_weights_n{nb[0]}_b{nb[1]}"] = timed(be.linear, x2, W2h)[0]
    s[f"numpy_fp32_n{nb[0]}_b{nb[1]}"] = timed(np.matmul, f32(x2), f32(W2).T, reps=20)[0]
    s["numpy_fp32_n256_b1"] = timed(np.matmul, f32(U(1, 256)), f32(W).T, reps=20)[0]

    lens = (16, 10_000) if quick else (16, 10_000, 1_000_000)
    s["mul_vs_len"] = {n: timed(be.mul, U(n), U(n))[0] for n in lens}
    s["tcos_vs_len"] = {n: timed(be.tcos, U(n), U(n))[0] for n in lens}

    if be.name == "qant":
        s.update(_device_memory_and_kan(be, U, quick))
    return s, {}


def _device_memory_and_kan(be, U, quick):
    g, nat = be.generic, be.native
    s = {}
    # Fully resident: features, weights and result in device memory; chain K calls without downloads.
    n, b, K = 256, 16, 10
    Wh = g.upload(U(n, n), g.DataRole.Weights, be.dev)
    try:
        s["upload_features_n256_b16"], fh = timed(g.upload, U(b, n), g.DataRole.Features, be.dev)
        s["linear_preloaded_all_n256_b16"], rh = timed(nat.linear_fprop_preloaded, fh, Wh)
        s["download_n256_b16"], _ = timed(g.download, rh)
        bufs = [fh, g.allocate(b, n, g.DataRole.Features, be.dev)]
        t0 = time.perf_counter_ns()
        for k in range(K):
            nat.linear_fprop_preloaded(bufs[k % 2], Wh, bufs[(k + 1) % 2])
        s["chain10_preloaded_ms_per_call"] = (time.perf_counter_ns() - t0) / 1e6 / K
    except Exception as e:  # record, don't abort the rest of the probe
        s["device_memory_error"] = repr(e)

    # KAN layer: y_j = sum_{i,l} tcos(ks_l x_i + phi_jil) ampls_jil. One device call or many?
    for nin, nout, L, b in ((4, 4, 2, 1), (16, 16, 4, 8)) if quick else ((4, 4, 2, 1), (16, 16, 4, 8), (64, 64, 4, 64)):
        x, phis, ampls = U(b, nin), bf(np.pi * U(nout, nin, L)), U(nout, nin, L)
        ks = bf(np.arange(1, L + 1))
        st, y = timed(be.ai.calc_kan_layer_fprop, x, phis, ampls, ks)
        y_ref = np.einsum("jil,bjil->bj", f64(ampls), np.cos(f64(x)[:, None, :, None] * f64(ks) + f64(phis)[None]))
        st["rms_err_rel_ref_std"] = float(np.sqrt(np.mean((f64(y) - y_ref) ** 2)) / np.std(y_ref))
        s[f"kan_in{nin}_out{nout}_L{L}_b{b}"] = st

    try:
        be.info.reset_perf_counter(be.dev)
        be.linear(U(64, 1024), U(1024, 1024))
        s["perf_counter_linear_n1024_b64"] = {k: str(v) for k, v in dict(be.info.get_perf_counter(be.dev)).items()}
    except Exception as e:
        s["perf_counter_error"] = repr(e)
    return s


if __name__ == "__main__":
    run("b5_latency", body, default_seed=5)
