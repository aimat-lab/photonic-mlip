"""Energy per MD step of the student on a GPU: the step loop of scripts/step_breakdown.py (torch path) runs for
--seconds per setting (1 trajectory, and R trajectories batched) while nvidia-smi samples the board power every
100 ms; idle power before. Writes a JSON. Usage: python scripts/energy_gpu.py --model m.pt --frames f.extxyz --json out
"""

import argparse
import importlib.util
import json
import pathlib
import subprocess
import time
from collections import defaultdict

import numpy as np
import torch
from ase.io import read

from photomlip.models import Potential

spec = importlib.util.spec_from_file_location("sb", pathlib.Path(__file__).with_name("step_breakdown.py"))
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--replicas", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    model = Potential.load(args.model)[0].eval().to(dev)
    atoms = read(args.frames, 0)
    log = pathlib.Path(args.json).with_suffix(".power.csv")
    smi = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,power.draw,utilization.gpu",
                            "--format=csv,noheader,nounits", "-lms", "100"], stdout=open(log, "w"))
    windows = {}
    time.sleep(1.0)
    t = time.time()
    time.sleep(10.0)
    windows["idle"] = (t, time.time(), 0)
    for R in args.replicas:
        frames = [atoms] * R
        for _ in range(5):
            sb.step(model, frames, dev, defaultdict(float), torch.cuda.synchronize)
        t, n = time.time(), 0
        while time.time() - t < args.seconds:
            sb.step(model, frames, dev, defaultdict(float), torch.cuda.synchronize)
            n += 1
        windows[f"R{R}"] = (t, time.time(), n * R)
    time.sleep(1.0)
    smi.terminate()
    rows = []
    for ln in log.read_text().splitlines():
        ts, p, u = [x.strip() for x in ln.split(",")]
        rows.append((time.mktime(time.strptime(ts.split(".")[0], "%Y/%m/%d %H:%M:%S")) + float("0." + ts.split(".")[1]),
                     float(p), float(u)))
    rows = np.array(rows)
    res = {}
    for k, (a, b, n) in windows.items():
        m = (rows[:, 0] >= a + 1) & (rows[:, 0] <= b - 0.5)
        P = float(rows[m, 1].mean())
        res[k] = dict(power_W=P, util=float(rows[m, 2].mean()), seconds=b - a, traj_steps=n,
                      ms_per_traj_step=1e3 * (b - a) / n if n else None, J_per_traj_step=P * (b - a) / n if n else None)
        print(k, json.dumps(res[k]), flush=True)
    pathlib.Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
