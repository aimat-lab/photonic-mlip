"""E2, static error budget: energies and forces of a cosine student on held-out teacher frames, computed on a backend
(the NPU, or a CPU stand-in: reference, bf16, emulator) and compared with the digital student and the teacher.
Path A puts the two matmuls per element on the backend, path B the cosines too, path B<M> (e.g. B5) the cosines from
M phase-shifted tcos copies that cancel the tcos harmonics (photomlip.engine). Each path runs
--repeats times on the same frames: the mean over repeats minus the digital result is the systematic part of the
hardware error, the spread between repeats its noise.
Writes <out>/e2_static_<backend>_<timestamp>/{meta.json, summary.json, data.npz}. Raw hardware data are not published.
Usage: python scripts/npu_static.py --model npu_inputs/cluster.pt --frames 'npu_inputs/s12.extxyz@::10' \
           --backend emulator --paths A B --repeats 3 --out results/e2
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # small matrices: threads only cost
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import torch

from photomlip.data import KEY_E, KEY_F, expand, load
from photomlip.engine import Engine, get_backend
from photomlip.models import Potential


def digital(model, frames, batch):
    from photomlip.data import collate, prepare

    E, F = [], []
    for s in range(0, len(frames), batch):
        items = [prepare(a, model.elements, model.descriptor.r_cut) for a in frames[s:s + batch]]
        b = collate(items)
        e, f = model(b)
        E.append(e.detach().double().numpy() + model.e_ref_total(b).numpy())
        F.append(f.detach().double().numpy().reshape(len(items), -1, 3))
    return np.concatenate(E), np.concatenate(F)


def errors(E, F, E0, F0, n_atoms, F_rms):
    """RMSE of energy per atom (meV/atom; also with the mean offset removed) and force components (meV/A, and % of
    the teacher's rms force)."""
    dE = (E - E0) / n_atoms
    dF = np.sqrt(np.mean((F - F0) ** 2))
    return dict(E=1e3 * float(np.sqrt(np.mean(dE**2))), E_centred=1e3 * float(np.std(dE)), E_offset=1e3 * float(dE.mean()),
                F=1e3 * float(dF), F_rel=float(dF / F_rms))


def _num(v):
    return float("nan") if v is None else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--backend", default="qant", help="qant, emulator, bf16, reference or inject:<mode>:<level>")
    ap.add_argument("--paths", nargs="+", default=["A", "B"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, default=20, help="frames per engine call")
    ap.add_argument("--max-rows", type=int, default=1024, help="rows per NPU call")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--proj", choices=["host", "backend"], default="host",
                    help="projection P, P^T on the host (exact) or on the backend (placement H, photomlip.engine)")
    ap.add_argument("--lin-gain", help="correct the backend's common linear gain: a value or 'auto' (photomlip.engine)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model = Potential.load(args.model)[0].eval()
    frames = load(expand(args.frames))
    n_atoms = len(frames[0])
    E_t = np.array([a.info[KEY_E] for a in frames])
    F_t = np.array([a.arrays[KEY_F] for a in frames])
    F_rms = float(np.sqrt(np.mean(F_t**2)))
    E_d, F_d = digital(model, frames, args.batch)

    tag = args.backend.replace(':', '_') + ("_projbe" if args.proj == "backend" else "")
    out = pathlib.Path(args.out).expanduser() / f"e2_static_{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(model=args.model, model_md5=hashlib.md5(pathlib.Path(args.model).read_bytes()).hexdigest(),
                   hparams=model.hparams, proj=args.proj, frames=args.frames, n_frames=len(frames), n_atoms=n_atoms,
                   teacher_F_rms_meV=1e3 * F_rms, digital_vs_teacher=errors(E_d, F_d, E_t, F_t, n_atoms, F_rms))
    arrays = dict(E_teacher=E_t, F_teacher=F_t, E_digital=E_d, F_digital=F_d)
    with get_backend(args.backend) as be:
        if args.backend.startswith("inject:"):
            meta = dict(backend=args.backend)
        else:
            from npubench.meta import collect

            meta = collect(be, seed=0)
        for path in args.paths:
            eng = Engine(model, be, path, max_rows=args.max_rows, proj=args.proj, lin_gain=args.lin_gain)
            Es, Fs, walls = [], [], []
            for r in range(args.repeats):
                t = time.perf_counter()
                E, F = [], []
                for s in range(0, len(frames), args.batch):
                    e, f = eng.batch(frames[s:s + args.batch])
                    E.append(e)
                    F += f
                Es.append(np.concatenate(E))
                Fs.append(np.array(F))
                walls.append(time.perf_counter() - t)
                print(f"path {path} repeat {r}: {walls[-1]:.1f} s, F vs digital "
                      f"{1e3 * np.sqrt(np.mean((Fs[-1] - F_d) ** 2)):.1f} meV/A", flush=True)
            Es, Fs = np.array(Es), np.array(Fs)
            arrays[f"E_{path}"], arrays[f"F_{path}"] = Es, Fs
            summary[path] = dict(
                vs_digital=errors(Es, Fs, E_d, F_d, n_atoms, F_rms),
                systematic=errors(Es.mean(0), Fs.mean(0), E_d, F_d, n_atoms, F_rms),
                noise_F=1e3 * float(np.sqrt(np.mean(Fs.var(0, ddof=1)))) if args.repeats > 1 else None,
                # the mean over R repeats still holds noise^2 / R: subtracted here
                systematic_F_corrected=1e3 * float(np.sqrt(max(0.0, np.mean((Fs.mean(0) - F_d) ** 2)
                                                             - np.mean(Fs.var(0, ddof=1)) / args.repeats)))
                if args.repeats > 1 else None,
                noise_E=1e3 * float(np.sqrt(np.mean(Es.var(0, ddof=1)))) / n_atoms if args.repeats > 1 else None,
                vs_teacher=errors(Es, Fs, E_t[None], F_t[None], n_atoms, F_rms),
                wall_s=walls, timing=eng.timing, tcos_log=getattr(eng, "tcos_log", None),
                lin_gain=eng.lin_gain, lin_gain_measured=eng.lin_gain_measured,
                s_per_frame=float(np.mean(walls)) / len(frames))
        meta["sensors_after"] = be.sensors()
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "data.npz", **arrays)
    d = summary["digital_vs_teacher"]
    print(f"digital vs teacher: F {d['F']:.1f} meV/A ({100 * d['F_rel']:.1f} %), E {d['E_centred']:.2f} meV/atom")
    for path in args.paths:
        s = summary[path]
        print(f"path {path}: vs digital F {s['vs_digital']['F']:.1f} meV/A ({100 * s['vs_digital']['F_rel']:.1f} %; "
              f"systematic {_num(s['systematic_F_corrected']):.1f}, noise {_num(s['noise_F']):.1f}), E offset "
              f"{s['vs_digital']['E_offset']:.2f} meV/atom | vs teacher F {s['vs_teacher']['F']:.1f} meV/A "
              f"({100 * s['vs_teacher']['F_rel']:.1f} %), E centred {s['vs_teacher']['E_centred']:.2f} meV/atom | "
              f"{1e3 * s['s_per_frame']:.0f} ms/frame, {s['timing']['calls']} calls")
    print("wrote", out)


if __name__ == "__main__":
    main()
