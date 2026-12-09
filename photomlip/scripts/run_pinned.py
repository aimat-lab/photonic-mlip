"""Run the commands of a file (one per line) on a set of CPUs, each pinned to --threads CPUs, at most as many at once
as fit; each command's output goes to its own log. Meant as the payload of an srun step inside an existing allocation.
Usage: python scripts/run_pinned.py jobs.txt --cpus 0-71 --threads 4 --logs logs/argy
"""

import argparse
import os
import pathlib
import subprocess
import time


def parse(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--cpus", required=True, help="e.g. 0-71 or 72-75,148-151")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--logs", required=True)
    args = ap.parse_args()
    cmds = [ln.strip() for ln in pathlib.Path(args.jobs).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    logs = pathlib.Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    free, running = parse(args.cpus), []
    queue = list(enumerate(cmds))
    while queue or running:
        while queue and len(free) >= args.threads:
            k, cmd = queue.pop(0)
            mine, free = free[:args.threads], free[args.threads:]
            env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
            p = subprocess.Popen(f"taskset -c {','.join(map(str, mine))} {cmd}", shell=True, env=env,
                                 stdout=open(logs / f"job{k:03d}.log", "w"), stderr=subprocess.STDOUT)
            running.append((p, mine, k))
            print(time.strftime("%T"), "started", k, cmd, flush=True)
        time.sleep(5)
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                free += item[1]
                print(time.strftime("%T"), "finished", item[2], "code", item[0].returncode, flush=True)


if __name__ == "__main__":
    main()
