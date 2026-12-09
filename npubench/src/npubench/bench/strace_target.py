"""Minimal NPU workload to run under strace: where do the ~13 ms per call go (sleeps, ioctls, polling)?

Prints a marker to stderr before each phase so the strace log can be split by phase.
"""

import sys
import time

import numpy as np

from ..backends.qant import QantBackend
from ..dtypes import bf

rng = np.random.default_rng(0)
x, W, u = bf(rng.uniform(-1, 1, (1, 64))), bf(rng.uniform(-1, 1, (64, 64))), bf(rng.uniform(-1, 1, 16))
with QantBackend(0) as be:
    for _ in range(3):
        be.linear(x, W)
    Wh = be.upload(W)
    phases = (("linear", be.linear, (x, W)), ("preloaded", be.linear, (x, Wh)), ("mul", be.mul, (u, u)),
              ("tcos", be.tcos, (u, u)))
    for phase, fn, args in phases:
        for i in range(5):
            sys.stderr.write(f"### {phase} {i}\n")
            sys.stderr.flush()
            t0 = time.perf_counter_ns()
            fn(*args)
            sys.stderr.write(f"### {phase} {i} done {(time.perf_counter_ns() - t0) / 1e6:.2f} ms\n")
            sys.stderr.flush()
