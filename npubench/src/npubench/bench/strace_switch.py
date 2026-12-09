"""Time per call for different call patterns of the photonic processor, optionally under strace (strace_nps.sh),
2026-11-24 (rerun 2026-11-26 with driver 2.4.1 and 2026-12-08 with driver 2.4.3). Phases (MD-like sizes: 16 rows x 256, weights 256 x 256):
  lin_same   identical linear_fprop_preloaded_weights calls (the call of all our MD runs)
  lin_alt    the same, alternating between two resident weight matrices
  lin_gap    identical calls with a 20 ms busy wait (no sleep syscall) before each
  lin_sent   linear_fprop with the weights sent with the call
  chain      linear_fprop_preloaded on device buffers (features, weights and result resident)
  mul_same   mul_elementwise (16 elements)
  tcos_first first calc_scaled_periodic_nl_fprop of the process (calibration), then tcos_same
  alt_lin / alt_tcos   linear and tcos alternating
  lin_after  identical linear calls after the tcos phases
  alt2_lin / alt2_mul  linear and mul alternating
Each call is bracketed by markers on stderr ("### <phase> <i> start" / "### <phase> <i> end <wall ms> <cpu ms>"), so the
strace log can be split per call. Timings also go to <out>/strace_switch_<stamp>.json.
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from ..backends.qant import QantBackend
from ..dtypes import bf


def busy(ms):
    t1 = time.perf_counter_ns() + int(ms * 1e6)
    while time.perf_counter_ns() < t1:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(pathlib.Path.home() / "photonic_MLIP" / "results" / "m2"))
    ap.add_argument("--n", type=int, default=8, help="calls per phase")
    args = ap.parse_args()
    rng = np.random.default_rng(24)
    U = lambda *shape: bf(rng.uniform(-1, 1, shape))
    x, W1, W2, u = U(16, 256), U(256, 256), U(256, 256), U(16)
    rec = []

    def call(phase, i, fn, *a):
        sys.stderr.write(f"### {phase} {i} start\n")
        sys.stderr.flush()
        w0, c0 = time.perf_counter_ns(), time.process_time_ns()
        fn(*a)
        wall, cpu = (time.perf_counter_ns() - w0) / 1e6, (time.process_time_ns() - c0) / 1e6
        sys.stderr.write(f"### {phase} {i} end {wall:.3f} {cpu:.3f}\n")
        sys.stderr.flush()
        rec.append(dict(phase=phase, i=i, wall_ms=wall, cpu_ms=cpu))

    n = args.n
    with QantBackend(0) as be:
        g, nat = be.generic, be.native
        W1h, W2h = be.upload(W1), be.upload(W2)
        for i in range(3):
            call("warm", i, be.linear, x, W1h)
        for i in range(n):
            call("lin_same", i, be.linear, x, W1h)
        for i in range(n):
            call("lin_alt", i, be.linear, x, (W1h, W2h)[i % 2])
        for i in range(n):
            busy(20)
            call("lin_gap", i, be.linear, x, W1h)
        for i in range(n):
            call("lin_sent", i, be.linear, x, W1)
        fh = g.upload(x, g.DataRole.Features, be.dev)
        bufs = [fh, g.allocate(16, 256, g.DataRole.Features, be.dev)]
        for i in range(n):
            call("chain", i, nat.linear_fprop_preloaded, bufs[i % 2], W1h, bufs[(i + 1) % 2])
        for i in range(n):
            call("mul_same", i, be.mul, u, u)
        call("tcos_first", 0, be.tcos, u, u)
        for i in range(n):
            call("tcos_same", i, be.tcos, u, u)
        for i in range(n):
            call("alt_lin", i, be.linear, x, W1h)
            call("alt_tcos", i, be.tcos, u, u)
        for i in range(n):
            call("lin_after", i, be.linear, x, W1h)
        for i in range(n):
            call("alt2_lin", i, be.linear, x, W1h)
            call("alt2_mul", i, be.mul, u, u)
        versions = {}
        for k in ("get_version_info", "get_driver_info"):
            try:
                versions[k] = str(getattr(be.info, k)(be.dev))
            except Exception as e:  # record, don't fail the probe
                versions[k] = repr(e)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = pathlib.Path(args.out) / f"strace_switch_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(calls=rec, versions=versions, n=n), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
