"""Is short host compute slower right after the process slept (as it does in the NPU driver's 5 ms waits)? Times numpy
cos/sin and an ASE neighbor list back to back, and after a 20 ms sleep before each repetition; prints the governor.
No NPU involved. Usage: .venv/bin/python scripts/host_sleepcheck.py
"""

import pathlib
import time

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

atoms = read("npu_inputs/hw21_T300_s12_every50.extxyz", 0)
z = np.random.default_rng(0).standard_normal((64, 1024))
for p in ["/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"]:
    f = pathlib.Path(p)
    print(p.split("/")[-1], f.read_text().strip() if f.exists() else "n/a")
for sleep in [0.0, 0.02, 0.0, 0.02]:
    tc = tn = 0.0
    for _ in range(50):
        if sleep:
            time.sleep(sleep)
        t = time.perf_counter()
        np.cos(z)
        np.sin(z)
        t1 = time.perf_counter()
        neighbor_list("ijS", atoms, 6.0)
        t2 = time.perf_counter()
        tc += t1 - t
        tn += t2 - t1
    print(f"sleep {1e3 * sleep:4.0f} ms before each: cos+sin {1e3 * tc / 50:.2f} ms  nlist {1e3 * tn / 50:.2f} ms", flush=True)
