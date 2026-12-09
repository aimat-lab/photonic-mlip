"""Does holding the NPU slow down host computation? Times numpy cos/sin and an ASE neighbor list before init_npu,
while the NPU is held, and after release_npu; prints the CPU affinity and thread count at each point.
Usage: bash run_nps.sh 120 npu_hostcheck
"""

import os
import threading
import time

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

atoms = read("npu_inputs/hw21_T300_s12_every50.extxyz", 0)
z = np.random.default_rng(0).standard_normal((64, 1024))


def bench(tag):
    t = time.perf_counter()
    for _ in range(200):
        np.cos(z)
        np.sin(z)
    t1 = time.perf_counter()
    for _ in range(50):
        neighbor_list("ijS", atoms, 6.0)
    t2 = time.perf_counter()
    cpu = time.process_time()
    print(f"{tag:22s} cos+sin {1e3 * (t1 - t) / 200:.2f} ms  nlist {1e3 * (t2 - t1) / 50:.2f} ms  "
          f"affinity {len(os.sched_getaffinity(0))} cpus  threads {threading.active_count()} py / "
          f"{len(os.listdir('/proc/self/task'))} os  process cpu time {cpu:.1f} s", flush=True)


bench("before init")
from qant_native_computing_toolkit import generic  # noqa: E402

generic.init_npu(0)
bench("after init_npu")
time.sleep(2)
bench("held, after 2 s idle")
generic.release_npu(0)
bench("after release")
