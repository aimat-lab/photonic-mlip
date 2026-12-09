"""E4, MD on the NPU: Langevin MD of a cosine student whose energies and forces come from photomlip.engine on a backend
(the NPU, an emulator, or "digital" for the plain torch student as the reference), for at most --minutes of wall time.
Frames every --stride steps with the kinetic temperature and the energy; per-step wall times (NPU calls vs host; a
step that includes a tcos/linear calibration takes ~2 s) go to steps.npz. A diverging run stops as in student_md.py.
Writes <out>/e4_md_<backend>_<path>_<timestamp>/{meta.json, traj.extxyz, steps.npz, summary.json, state.extxyz}.
--continue <run dir> extends a run (positions and velocities from its state.extxyz, frames appended, per-step data and
summary accumulated, a new random stream per segment), so a long trajectory can be run as segments that each hold
the NPU for at most --minutes (see npu_chain.sh). On the NPU a segment also ends, with status "yielded", as soon as
another user is on the NPS (photomlip.npu_yield, flag raised by npu_guard.sh).
--integrator: ASE's LangevinBAOAB (default since 2026-11-12; Leimkuhler-Matthews, gamma = --friction, no
centre-of-mass constraint, as in the 1/r umbrella runs) or ASE's Langevin (Vanden-Eijnden-Ciccotti with the deprecated
fixcm=True, which biases T by +1.5-4 % and heats light atoms; only to reproduce runs before 2026-11-12).
--friction 0 runs NVE (velocity Verlet).
Usage: python scripts/npu_md.py --model npu_inputs/cluster.pt --start npu_inputs/s12.extxyz --backend qant --path A \
           --T 300 --minutes 25 --out ~/photonic_MLIP/results/mlip
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # small matrices: threads only cost
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import json
import pathlib
import time

import numpy as np
import torch
from ase import units
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.langevinbaoab import LangevinBAOAB
from ase.md.verlet import VelocityVerlet
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

from photomlip.calculator import StudentCalculator
from photomlip.engine import Engine, EngineCalculator, KeepCoresWarm, get_backend
from photomlip.fast import FastCalculator
from photomlip.fast2 import Fast2Calculator
from photomlip import npu_yield
from photomlip.models import Potential


class Digital:
    name = "digital"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def sensors(self):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True, help="extxyz; a random frame (by --seed) is the starting structure")
    ap.add_argument("--backend", default="qant",
                    help="qant, emulator, bf16, reference, inject:<mode>:<level> (photomlip.inject), digital (the "
                         "student on the host CPU, photomlip.fast) or digital-torch (the torch path)")
    ap.add_argument("--path", default="A", help="A, B or B<M> (photomlip.engine)")
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--dt", type=float, default=0.5, help="fs")
    ap.add_argument("--friction", type=float, default=0.01, help="1/fs")
    ap.add_argument("--integrator", choices=["baoab", "langevin"], default="baoab",
                    help="ASE LangevinBAOAB (default) or the old ASE Langevin with fixcm (only to reproduce old runs)")
    ap.add_argument("--steps", type=int, default=10**9)
    ap.add_argument("--minutes", type=float, default=25.0, help="wall-time limit")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--charge", type=int, default=1)
    ap.add_argument("--spin", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--skin", type=float, default=0.4, help="Verlet skin of the host neighbor list (A)")
    ap.add_argument("--cpu-path", choices=["fast2", "fast"], default="fast2",
                    help="host code: fast2 (C kernels, default) or fast (the Numba path used before 2026-11-04)")
    ap.add_argument("--proj", choices=["host", "backend"], default="host",
                    help="projection P, P^T on the host (exact) or on the backend (placement H, photomlip.engine)")
    ap.add_argument("--lin-gain", help="correct the backend's common linear gain: a value or 'auto' (photomlip.engine)")
    ap.add_argument("--warm", type=int, default=None,
                    help="cores kept awake beside the run (engine.KeepCoresWarm); default 1 on the NPU, else 0")
    ap.add_argument("--name", help="run directory name (default: e4_md_<backend>_<path>_<timestamp>)")
    ap.add_argument("--continue", dest="cont", help="run directory to extend (see above)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model = Potential.load(args.model)[0].eval()
    digital = args.backend.startswith("digital")
    prev = None
    if args.cont:
        out = pathlib.Path(args.cont).expanduser()
        tag = out.name
        prev = json.loads((out / "summary.json").read_text())
        segment = len(prev.get("segments", [prev]))
        rng = np.random.default_rng([args.seed, segment])
        atoms = read(out / "state.extxyz")
        step0 = int(atoms.info["step"])
        k0 = None
    else:
        segment, step0 = 0, 0
        rng = np.random.default_rng(args.seed)
        frames = read(args.start, ":")
        k0 = int(rng.integers(len(frames)))
        atoms = frames[k0].copy()
        tag = args.name or f"e4_md_{args.backend.replace(':', '_')}_{args.path if not digital else 'host'}_" \
                           f"{time.strftime('%Y%m%d_%H%M%S')}"
        out = pathlib.Path(args.out).expanduser() / tag
    atoms.info, atoms.calc = {}, None
    out.mkdir(parents=True, exist_ok=True)
    traj = out / "traj.extxyz"

    warm = args.warm if args.warm is not None else int(args.backend == "qant")
    be_ctx = Digital() if digital else get_backend(args.backend, seed=args.seed)
    with be_ctx as be, (KeepCoresWarm(warm) if warm else contextlib.nullcontext()):
        if digital:
            eng, host = None, args.cpu_path if args.backend == "digital" else "torch"
            if args.backend == "digital" and model.hparams["kind"] == "cos":
                atoms.calc = (Fast2Calculator(model, skin=args.skin) if args.cpu_path == "fast2"
                              else FastCalculator(model, skin=args.skin))
            elif args.backend == "digital":  # no fast host student for other kinds: the engine with exact matmuls
                eng = Engine(model, get_backend("inject:noise:0"), "A", skin=args.skin, host=args.cpu_path)
                atoms.calc, host = EngineCalculator(eng), f"engine-exact ({eng.host})"
            else:
                atoms.calc = StudentCalculator(model)
            meta = dict(backend=args.backend, host=host)
        else:
            if args.backend.startswith("inject:"):
                meta = dict(backend=args.backend)
            else:
                from npubench.meta import collect

                meta = collect(be, seed=args.seed)
            eng = Engine(model, be, args.path, skin=args.skin, host=args.cpu_path, proj=args.proj,
                         lin_gain=args.lin_gain)
            atoms.calc = EngineCalculator(eng)
            meta.update(host=eng.host, lin_gain=eng.lin_gain, lin_gain_measured=eng.lin_gain_measured)
        meta.update(args=vars(args), start_frame=k0, segment=segment, step0=step0)
        if not args.cont:
            MaxwellBoltzmannDistribution(atoms, temperature_K=args.T, rng=rng)
            Stationary(atoms)
            ZeroRotation(atoms)
        if args.friction == 0:
            md = VelocityVerlet(atoms, args.dt * units.fs)
        elif args.integrator == "baoab":
            md = LangevinBAOAB(atoms, args.dt * units.fs, temperature_K=args.T, T_tau=units.fs / args.friction, rng=rng)
        else:
            md = Langevin(atoms, args.dt * units.fs, temperature_K=args.T, friction=args.friction / units.fs, rng=rng)
        wall, npu, Epot, Tk = [], [], [], []
        t_end = time.time() + 60 * args.minutes
        status = "time limit"
        step = step0
        yield_check = args.backend == "qant"  # another user on the NPS: end the segment (photomlip.npu_yield)
        while step < args.steps and time.time() < t_end:
            if yield_check and npu_yield.requested():
                status = f"yielded ({npu_yield.reason()})"
                break
            t = time.perf_counter()
            npu0 = eng.timing["npu"] if eng else 0.0
            md.run(1)
            step += 1
            wall.append(time.perf_counter() - t)
            npu.append((eng.timing["npu"] - npu0) if eng else 0.0)
            Epot.append(atoms.get_potential_energy())
            Tk.append(atoms.get_temperature())
            if not np.isfinite(atoms.positions).all() or not Tk[-1] < max(3 * args.T, 5000):
                status = f"blow-up at step {step}"
                break
            if step % args.stride == 0:
                a = atoms.copy()
                a.calc = None
                a.info.update(step=step, t_fs=step * args.dt, T_kin=Tk[-1], E_pot=Epot[-1], charge=args.charge,
                              spin=args.spin, source=tag)
                write(traj, a, format="extxyz", append=True)
        if step >= args.steps:
            status = "done"
        meta["sensors_after"] = be.sensors()
        meta["device_faults"] = dict(getattr(be, "faults", {}))  # repeated NPU calls (npubench qant backend)
        if getattr(eng, "tcos_log", None) is not None:  # path B<M>: tcos gain and shape at every calibration
            meta["tcos_log"] = eng.tcos_log
        state = atoms.copy()  # positions and momenta for --continue
        state.calc = None
        state.info = dict(step=step, t_fs=step * args.dt)
        write(out / "state.extxyz", state, format="extxyz")
    wall, npu = np.array(wall), np.array(npu)
    seg = dict(status=status, steps=step - step0, wall_s=float(wall.sum()),
               ms_per_step_median=1e3 * float(np.median(wall)) if len(wall) else None,
               ms_npu_per_step_median=1e3 * float(np.median(npu)) if len(npu) else None,
               n_slow_steps=int((wall > 1.0).sum()), slow_steps_s=float(wall[wall > 1.0].sum()),
               calls_per_step=(eng.timing["calls"] / max(step - step0, 1)) if eng else 0,
               device_faults=meta.get("device_faults"))
    arrays = dict(wall=wall, npu=npu, E_pot=np.array(Epot), T_kin=np.array(Tk))
    if prev is not None:  # accumulate over segments
        old = np.load(out / "steps.npz")
        arrays = {k: np.concatenate([old[k], v]) for k, v in arrays.items()}
    np.savez_compressed(out / "steps.npz", **arrays)
    segments = (prev.get("segments", [prev]) if prev else []) + [seg]
    T = arrays["T_kin"]
    summary = dict(status=status, steps=step, ps=step * args.dt / 1000, wall_s=float(arrays["wall"].sum()),
                   ms_per_step_median=seg["ms_per_step_median"], ms_npu_per_step_median=seg["ms_npu_per_step_median"],
                   n_slow_steps=int((arrays["wall"] > 1.0).sum()), slow_steps_s=float(arrays["wall"][arrays["wall"] > 1.0].sum()),
                   T_mean=float(np.mean(T[len(T) // 5:])) if len(T) else None,
                   calls_per_step=seg["calls_per_step"], segments=segments)
    if prev is None:
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    else:
        (out / f"meta_seg{segment}.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    print("wrote", out)


if __name__ == "__main__":
    main()
