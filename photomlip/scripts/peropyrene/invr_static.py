"""Static error of 1/r students on a compute backend (photomlip.invr.InvREngine): energies and forces of the test
blocks (train_invr's split) with injected matmul errors (photomlip.inject) or the NPU, against the exact student and
the teacher. With --repeats R > 1 every backend runs R times on the same frames: the mean over repeats minus the exact
result is the systematic part of the added error, the spread between repeats its noise (as scripts/npu_static.py).
--export-frames writes the test frames to an npz, which --frames reads instead of --data (the NPS has no trajectories).
--proj fwd: P on the backend, P^T on the host. --avg: averaging specs of photomlip.invr.InvREngine (e.g. Pt:perm:4,
"none" for none), each run for every --proj. --configs replaces both: InvREngine settings per run, e.g.
"backend" "backend;pt_near=2.6;p_near=2.6;rot=P;avg=Pt:perm:4" "fwd" "host".
Usage: python scripts/peropyrene/invr_static.py runs/invr3_cos_ep400/model.pt [...] \
           --backends inject:noise:0.01 inject:bits:9 --proj backend
       python scripts/peropyrene/invr_static.py model.pt --frames perop_test.npz --backends qant --repeats 3"""
import argparse
import gc
import json
import time

import numpy as np

from photomlip.engine import get_backend
from photomlip.invr import InvREngine, InvRPotential

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="*")
ap.add_argument("--data", nargs="+", default=["runs/perop_dist_T500/*.extxyz", "runs/perop_dist_T600/*.extxyz"])
ap.add_argument("--frames", help="npz with pos, E, F (from --export-frames) instead of --data")
ap.add_argument("--export-frames", help="write the test frames to this npz and stop")
ap.add_argument("--backends", nargs="+", default=["inject:noise:0.0025", "inject:noise:0.005", "inject:noise:0.01",
                                                  "inject:noise:0.02", "inject:weights:0.01", "inject:weights:0.02",
                                                  "inject:bits:8", "inject:bits:9", "inject:bits:10",
                                                  "inject:bits:12"])
ap.add_argument("--proj", nargs="+", choices=["host", "backend", "fwd"], default=["backend"])
ap.add_argument("--avg", nargs="+", default=["none"], help="InvREngine avg specs, e.g. none Pt:perm:4 Pt:repeat:4")
ap.add_argument("--configs", nargs="+", help="proj[;key=value...] with keys avg, rot, pt_near, p_near")
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--lin-gain", help="correct the backend's common linear gain: a value or 'auto' (photomlip.engine)")
ap.add_argument("--max-rows", type=int, default=4096)
ap.add_argument("--n", type=int, default=1000, help="test frames used")
ap.add_argument("--json")
args = ap.parse_args()
if args.frames:
    z = np.load(args.frames)
    pos, E, F = z["pos"][:args.n], z["E"][:args.n], z["F"][:args.n]
else:
    from photomlip.train_invr import block_split, load_frames

    pos, E, F, src, numbers = load_frames(args.data)
    te = block_split(src, 40, (0.1, 0.1), 0)["test"][:args.n]
    pos, E, F = pos[te], E[te], F[te]
    if args.export_frames:
        np.savez_compressed(args.export_frames, pos=pos, E=E, F=F, numbers=np.array(numbers))
        print(f"wrote {len(pos)} test frames to {args.export_frames}")
        raise SystemExit
rms = lambda a: 1000 * float(np.sqrt(np.mean(a**2)))
configs = args.configs or [p + ("" if a == "none" else f";avg={a}") for p in args.proj for a in args.avg]
out = {}
for path in args.models:
    m = InvRPotential.load(path)[0]
    E0, F0 = InvREngine(m, get_backend("inject:noise:0"), proj="host").batch(pos)
    row = dict(digital_vs_teacher=dict(E=rms(E0 - E), F=rms(F0 - F)))
    print(f"{path}: digital vs teacher E {row['digital_vs_teacher']['E']:.1f} meV F "
          f"{row['digital_vs_teacher']['F']:.1f} meV/A ({len(pos)} frames)", flush=True)
    for be_name in args.backends:
        # one NPU session per backend: device handles must be freed (del + gc) before the session is released, or
        # their destructors later free memory of the next session (toolkit error -12, invalid memory handle)
        with get_backend(be_name) as be:
            for cfg in configs:
                proj, *kv = cfg.split(";")
                kw = dict(x.split("=", 1) for x in kv)
                avg = kw.get("avg")
                off = {"host": {"P", "Pt"}, "fwd": {"Pt"}, "backend": set()}[proj]  # products not on the backend
                if avg and {sp.split(":")[0] for sp in avg.split(",")} & off:
                    continue
                eng = InvREngine(m, be, max_rows=args.max_rows, proj=proj, lin_gain=args.lin_gain, **kw)
                Es, Fs, walls = [], [], []
                for r in range(args.repeats):
                    t0 = time.time()
                    e, f = eng.batch(pos)
                    walls.append(time.time() - t0)
                    Es.append(e)
                    Fs.append(f)
                gain, calls = (eng.lin_gain, eng.lin_gain_measured), eng.timing["calls"] / args.repeats
                del eng
                gc.collect()
                Es, Fs = np.array(Es), np.array(Fs)
                res = dict(E=rms(Es - E0), F=rms(Fs - F0), vs_teacher_F=rms(Fs.mean(0) - F), wall_s=walls,
                           lin_gain=gain[0], lin_gain_measured=gain[1], calls=calls)
                if args.repeats > 1:
                    noise2 = float(np.mean(Fs.var(0, ddof=1)))
                    res.update(noise_F=1000 * np.sqrt(noise2),
                               systematic_F=1000 * float(np.sqrt(max(0.0, np.mean((Fs.mean(0) - F0) ** 2)
                                                                     - noise2 / args.repeats))),
                               noise_E=1000 * float(np.sqrt(np.mean(Es.var(0, ddof=1)))))
                row[f"{be_name}/{cfg}"] = res
                extra = (f" (systematic {res['systematic_F']:.1f}, noise {res['noise_F']:.1f})"
                         if args.repeats > 1 else "")
                print(f"  {be_name:20s} {cfg:44s} added F {res['F']:.1f} meV/A{extra}, "
                      f"E {res['E']:.1f} meV | "
                      f"vs teacher F {res['vs_teacher_F']:.1f} | {np.mean(walls):.1f} s per pass", flush=True)
    out[path] = row
if args.json:
    json.dump(dict(args=vars(args), results=out), open(args.json, "w"), indent=1)
