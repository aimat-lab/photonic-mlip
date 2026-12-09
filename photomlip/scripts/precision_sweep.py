"""Precision-tolerance experiment: MD of a cos student (the cluster, or the argyrodite with --system argyrodite) with
controlled analog-like matmul errors
(photomlip.inject: white noise, a fixed weight error, b-bit fixed point, a common gain) at several levels, plus the error-free
digital student, each as several independent runs pinned to one core; then the static force error each level adds
(scripts/npu_static.py) and the MD statistics (scripts/precision_analysis.py, or precision_analysis_argy.py).
Usage: python scripts/precision_sweep.py --model npu_inputs/cluster_final.pt --start npu_inputs/s12.extxyz \
           --out runs/precision --ps 50 --seeds 4
"""

import argparse
import os
import pathlib
import subprocess
import sys
import time

LEVELS = dict(noise=[0.0025, 0.0035, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16],
              weights=[0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16],
              bits=[6, 7, 8, 9, 10, 12, 14],
              gain=[-0.004, -0.01, -0.02, -0.04])  # the NPU's: about -0.004 per product


def run_pool(jobs, cores, gpus=0):
    free, running = list(cores), []
    jobs = list(jobs)
    while jobs or running:
        while jobs and free:
            cmd, log = jobs.pop(0)
            c = free.pop(0)
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "NUMBA_NUM_THREADS": "1"}
            if gpus:  # the injected matmuls in torch on one of the GPUs (photomlip.inject)
                env.update(CUDA_VISIBLE_DEVICES=str(c % gpus), PHOTOMLIP_INJECT_DEVICE="cuda")
            running.append((subprocess.Popen(["taskset", "-c", str(c)] + cmd, env=env, stdout=open(log, "w"),
                                             stderr=subprocess.STDOUT), c))
        time.sleep(1)
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                free.append(item[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--static-frames", default=None, help="frames for the static error per level (default --start)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ps", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--digital-seeds", type=int, default=8)
    ap.add_argument("--teacher", nargs="*", default=None,
                    help="teacher runs (default: the cluster's 300 K runs; argyrodite: none)")
    ap.add_argument("--system", choices=["cluster", "argyrodite"], default="cluster")
    ap.add_argument("--modes", nargs="+", choices=list(LEVELS), default=list(LEVELS), help="error models swept")
    ap.add_argument("--T", type=float, default=None, help="K (default 300 for the cluster, 600 for the argyrodite)")
    ap.add_argument("--dt", type=float, default=None, help="fs (default 0.5 for the cluster, 1.0 for the argyrodite)")
    ap.add_argument("--stride", type=int, default=None, help="frames every n steps (default 20 / 50)")
    ap.add_argument("--cores", default=None, help="e.g. 0-75 (default: all of this process's)")
    ap.add_argument("--proj", choices=["host", "backend"], default="host",
                    help="projection P, P^T exact on the host or with the injected error on the backend (placement H)")
    ap.add_argument("--gpus", type=int, default=0,
                    help="run the injected matmuls on this many GPUs (jobs spread over them; default: numpy on the CPU)")
    args = ap.parse_args()

    argy = args.system == "argyrodite"
    T = args.T or (600.0 if argy else 300.0)
    dt = args.dt or (1.0 if argy else 0.5)
    stride = args.stride or (50 if argy else 20)
    teacher = args.teacher if args.teacher is not None else ([] if argy else
                                                             ["data/ref_cluster/hw21_T300_s1[012]_*.extxyz"])
    md_extra = ["--T", str(T), "--dt", str(dt), "--stride", str(stride)] + (["--charge", "0"] if argy else [])
    if args.cores:
        a, b = map(int, args.cores.split("-"))
        cores = list(range(a, b + 1))
    else:
        cores = sorted(os.sched_getaffinity(0))
    out = pathlib.Path(args.out)
    (out / "md").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    backends = ["digital"] + [f"inject:{m}:{v}" for m, vs in LEVELS.items() if m in args.modes for v in vs]
    steps = int(args.ps * 1000 / dt)
    py = [sys.executable]
    jobs = []
    for be in backends:
        for s in range(args.digital_seeds if be == "digital" else args.seeds):
            name = f"{be.replace(':', '_')}_s{s}"
            if (out / "md" / name / "summary.json").exists():
                continue
            jobs.append((py + ["scripts/npu_md.py", "--model", args.model, "--start", args.start, "--backend", be,
                               "--steps", str(steps), "--minutes", "1e6", "--seed", str(1000 + s), "--name", name,
                               "--out", str(out / "md"), "--proj", args.proj, *md_extra], out / "logs" / f"{name}.log"))
    for be in backends[1:]:
        if not list((out / "static").glob(f"e2_static_{be.replace(':', '_')}_*")):
            jobs.append((py + ["scripts/npu_static.py", "--model", args.model, "--frames",
                               args.static_frames or args.start, "--backend", be, "--paths", "A", "--repeats", "2",
                               "--threads", "1", "--out", str(out / "static"), "--proj", args.proj],
                         out / "logs" / f"static_{be.replace(':', '_')}.log"))
    print(f"{len(jobs)} jobs on {len(cores)} cores", flush=True)
    run_pool(jobs, cores, args.gpus)
    analysis = "scripts/precision_analysis_argy.py" if argy else "scripts/precision_analysis.py"
    subprocess.run(py + [analysis, *map(str, sorted((out / "md").iterdir())), "--teacher", *teacher, "--json",
                         str(out / "analysis.json")])
    for f in sorted((out / "logs").glob("static_*.log")):
        line = [ln for ln in f.read_text().splitlines() if ln.startswith("path A:")]
        print(f.stem[7:], line[0][:120] if line else "n/a")


if __name__ == "__main__":
    main()
