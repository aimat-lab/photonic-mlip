"""Can we remove the wake-up penalty (host compute after a short sleep runs ~7x slower on the NPS) without root?
Times numpy cos/sin + an ASE neighbor list after a 20 ms sleep, (a) plainly, (b) with the process pinned to one core
and a nice-19 busy-loop process pinned to the same core (keeps the core out of idle states; the woken process preempts
it), (c) with a busy-wait instead of the sleep (what a driver could do). No NPU involved.
Usage: .venv/bin/python scripts/host_wakecheck.py
"""

import os
import pathlib
import subprocess
import sys
import time

import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list

atoms = read("npu_inputs/hw21_T300_s12_every50.extxyz", 0)
z = np.random.default_rng(0).standard_normal((64, 1024))


def work():
    t = time.perf_counter()
    np.cos(z)
    np.sin(z)
    neighbor_list("ijS", atoms, 6.0)
    return time.perf_counter() - t


def run(tag, wait):
    tw = 0.0
    for _ in range(60):
        wait()
        tw += work()
    print(f"{tag:58s} {1e3 * tw / 60:6.2f} ms", flush=True)


def busy(dt):
    t = time.perf_counter()
    while time.perf_counter() - t < dt:
        pass


p = pathlib.Path("/dev/cpu_dma_latency")
print("/dev/cpu_dma_latency writable:", os.access(p, os.W_OK) if p.exists() else "missing")
states = sorted(pathlib.Path("/sys/devices/system/cpu/cpu2/cpuidle").glob("state*"))
print("idle states:", [(s.joinpath("name").read_text().strip(), s.joinpath("latency").read_text().strip()) for s in states])
run("no sleep (reference)", lambda: None)
run("after 20 ms sleep", lambda: time.sleep(0.02))
run("after 20 ms busy-wait", lambda: busy(0.02))
core = sorted(os.sched_getaffinity(0))[2]
os.sched_setaffinity(0, {core})
run(f"pinned to core {core}, after 20 ms sleep", lambda: time.sleep(0.02))
spin = subprocess.Popen(["taskset", "-c", str(core), "nice", "-n", "19", sys.executable, "-c", "while True: pass"])
time.sleep(0.5)
try:
    run(f"pinned, nice-19 spinner on the same core, after 20 ms sleep", lambda: time.sleep(0.02))
finally:
    spin.kill()
