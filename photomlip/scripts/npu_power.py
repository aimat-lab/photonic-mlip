"""Does the NPU card's power depend on the load? Reads the card's sensors (12 V current and voltage, temperatures)
every 0.5 s while holding the NPU idle, under continuous linear_fprop load, and idle again.
Writes <out>/npu_power_<timestamp>.json. Usage: bash run_nps.sh 300 npu_power --out ~/photonic_MLIP/results/mlip
"""

import argparse
import json
import pathlib
import time

import numpy as np

from photomlip.engine import get_backend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idle", type=float, default=40.0, help="s before and after the load")
    ap.add_argument("--load", type=float, default=80.0, help="s of continuous matmuls")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    with get_backend("qant") as be:
        w = be.upload(rng.standard_normal((1024, 1024)) / 32)
        x = rng.standard_normal((64, 1024))
        t0 = time.time()

        def sample(phase):
            s = be.sensors()
            s.update(phase=phase, t=time.time() - t0)
            rows.append(s)

        for phase, dur in (("idle", args.idle), ("load", args.load), ("idle_after", args.idle)):
            t_end, t_next, calls = time.time() + dur, time.time(), 0
            while time.time() < t_end:
                if phase == "load":
                    be.linear(x, w)
                    calls += 1
                if time.time() >= t_next:
                    sample(phase)
                    t_next += 0.5
                if phase != "load":
                    time.sleep(0.05)
            print(f"{phase}: {calls} calls", flush=True)
    out = pathlib.Path(args.out).expanduser() / f"npu_power_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(rows, indent=1))
    for phase in ("idle", "load", "idle_after"):
        r = [x for x in rows if x["phase"] == phase]
        I = np.array([x["current_12v"] for x in r])
        V = np.array([x["voltage_12v"] for x in r])
        print(f"{phase:10s} n {len(r):3d}  12 V current {I.mean():.4f} A (min {I.min():.4f}, max {I.max():.4f}, "
              f"distinct values {len(np.unique(I))})  power {np.mean(I * V):.2f} W  "
              f"temp_pd1 {np.mean([x['temp_pd1'] for x in r]):.1f} C")
    print("wrote", out)


if __name__ == "__main__":
    main()
