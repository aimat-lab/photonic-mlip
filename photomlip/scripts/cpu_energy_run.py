"""CPU energy reference: n copies of the digital student's MD (scripts/npu_md.py --backend digital, one physical core
each, pinned) for a fixed wall time on an exclusive node; prints the total number of MD steps. --cpu-path: fast2 (C
kernels, default since 2026-11-04) or fast (the Numba path of the first measurement, 2026-11-01). Run it as its own srun step and read the node
energy of that step from Slurm (sacct ... ConsumedEnergy): energy per MD step = step energy / total steps.
Usage: srun --overlap ... python scripts/cpu_energy_run.py --model m.pt --start s.extxyz --minutes 4 --out runs/energy_cpu
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time


def physical_cores(allowed):
    """The first logical CPU of every physical core (package, core id) in `allowed`, sorted."""
    seen, out = set(), []
    for c in sorted(allowed):
        t = pathlib.Path(f"/sys/devices/system/cpu/cpu{c}/topology")
        try:
            key = (t.joinpath("physical_package_id").read_text().strip(), t.joinpath("core_id").read_text().strip())
        except OSError:
            key = ("?", str(c))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--minutes", type=float, default=4.0)
    ap.add_argument("--n", type=int, default=0, help="copies (default: one per physical core available)")
    ap.add_argument("--cpu-path", choices=["fast2", "fast"], default="fast2")
    ap.add_argument("--skin", type=float, default=0.4, help="Verlet skin (npu_md.py default 0.4 A)")
    ap.add_argument("--md-args", default="", help="extra npu_md.py arguments, e.g. '--T 600 --dt 1.0'")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cpus = physical_cores(os.sched_getaffinity(0))
    cpus = cpus[: args.n] if args.n else cpus
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    t0 = time.time()
    procs = [subprocess.Popen(["taskset", "-c", str(c), sys.executable, "scripts/npu_md.py", "--model", args.model,
                               "--start", args.start, "--backend", "digital", "--minutes", str(args.minutes),
                               "--seed", str(k), "--name", f"cpu_{k}", "--out", str(out), "--cpu-path", args.cpu_path,
                               "--skin", str(args.skin), *args.md_args.split()],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
             for k, c in enumerate(cpus)]
    for p in procs:
        p.wait()
    wall = time.time() - t0
    steps = sum(json.loads((out / f"cpu_{k}" / "summary.json").read_text())["steps"] for k in range(len(cpus)))
    res = dict(model=args.model, md_args=args.md_args, copies=len(cpus), cpu_path=args.cpu_path, skin=args.skin, wall_s=wall, total_steps=steps, steps_per_s_per_core=steps / wall / len(cpus),
               start=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)))
    (out / "energy_run.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
