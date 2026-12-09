"""Shared command line and bookkeeping for the bench scripts.

Each bench defines `body(be, ref, rng, quick) -> (summary: dict, arrays: dict)` and calls `run(name, body)`.
A run writes results/<name>_<backend>_<timestamp>/{meta.json, summary.json, data.npz}.
"""

import argparse
import json
import pathlib
import time

import numpy as np

from .backends import get_backend
from .backends.reference import ReferenceBackend
from .meta import collect


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def save_json(path, obj):
    pathlib.Path(path).write_text(json.dumps(to_jsonable(obj), indent=1))


def run(name, body, default_seed):
    ap = argparse.ArgumentParser(description=name)
    ap.add_argument("--backend", default="qant", choices=["qant", "emulator", "bf16", "reference"])
    ap.add_argument("--out", default="results", help="results root directory")
    ap.add_argument("--seed", type=int, default=default_seed)
    ap.add_argument("--quick", action="store_true", help="small sizes, for testing the code path")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    run_dir = pathlib.Path(args.out) / f"{name}_{args.backend}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    with get_backend(args.backend, args.device) as be:
        meta = collect(be, args.seed)
        meta["quick"] = args.quick
        save_json(run_dir / "meta.json", meta)
        try:
            summary, arrays = body(be, ReferenceBackend(), rng, args.quick)
        finally:
            meta["sensors_after"] = be.sensors()
            meta["time_end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            save_json(run_dir / "meta.json", meta)
    np.savez_compressed(run_dir / "data.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
    save_json(run_dir / "summary.json", summary)
    print(json.dumps(to_jsonable(summary), indent=1))
    print("wrote", run_dir)
