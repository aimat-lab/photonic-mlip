"""Do long-stride MD and analog matrix products stack? FlashMD (Bigi et al., NeurIPS 2025; pip flashmd) replaces many
short MD steps by one network evaluation per stride of 16-64 fs; a photonic processor would make each evaluation
cheaper. The gains multiply only if the long-stride predictor tolerates the processor's error. This runs FlashMD
(pet-omatpes-v2, trained on MATPES-r2SCAN, the level of the argyrodite teacher) with Langevin thermostatting at --T for
the argyrodite cell, exactly or with error models of photomlip.inject on every dense product (every 2-D weight matrix
except embeddings) of the FlashMD network. The pretrained network is TorchScript inside the metatomic wrapper, so its
layers cannot be replaced or hooked; the errors go into the weights instead, same scale as photomlip.inject
(per weight row |w_j| / sqrt(K)):
- weights: fixed dW_jk = level |w_j| / sqrt(K) xi_jk, drawn once (exactly photomlip.inject's fixed weight error);
- noise:   a fresh dW of the same form before every stride (one network call per stride). Per output this gives the same
           error variance as photomlip.inject's noise, (level |x_b| |w_j|)^2 / K, but correlated across the rows (atoms)
           of one call;
- gain:    common factor 1 + level on every weight matrix.
Modes combine, e.g. --inject weights:0.008,noise:0.004 (the fitted hardware mix, npubench emulator_params_v0) applies
the gain, then the fixed error, then the fresh noise; a single mode gives the same weights as before.
(Fixed point would need the activations and is not available here.) Biases stay exact. FlashMD's Langevin wraps every stride in two exact Ornstein-Uhlenbeck half steps (OBABO-like);
fixcm off, as in the BAOAB references. Output as scripts/npu_md.py (meta.json, traj.extxyz with momenta, steps.npz,
summary.json), so scripts/precision_analysis_argy.py, species_T.py and argy_npu_windows.py read it.
Run with the FlashMD venv (~/photonic_MLIP/flashmd/.venv, its bin on PATH for the model download).
Usage: python scripts/flashmd/flashmd_stack.py --start 'data/ref_argy/argy_n52_T600_strain+0.000_swap0_s7_matpes-r2scan-0.extxyz' \
           --stride 16 --T 600 --ps 100 --seed 0 --inject noise:0.01 --out runs/flashmd_stack
"""

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from ase import units
from ase.io import read, write
from ase.md.velocitydistribution import thermalize_momenta


class WeightErrors:
    """Error models on the dense weight matrices of a (possibly TorchScript) model, in place. spec: {mode: level} with
    modes weights, noise, gain. resample() draws the noise model's fresh perturbation; call it before every network
    evaluation."""

    def __init__(self, model, spec, seed):
        if not spec or set(spec) - {"weights", "noise", "gain"}:
            raise ValueError(f"{spec}: only weights, noise and gain work on a TorchScript network")
        self.spec = {k: float(v) for k, v in spec.items()}
        self.params = [(n, p) for n, p in model.named_parameters() if p.dim() == 2 and "embed" not in n.lower()]
        self.w0 = [p.detach().clone() for _, p in self.params]
        self.scale = [w.norm(dim=1, keepdim=True) / math.sqrt(w.shape[1]) for w in self.w0]
        self.gen = torch.Generator(device=self.w0[0].device).manual_seed(seed)
        g, fixed = self.spec.get("gain", 0.0), self.spec.get("weights", 0.0)
        self.base = []  # gain and fixed error applied; the noise model adds to this
        with torch.no_grad():
            for (_, p), w, sc in zip(self.params, self.w0, self.scale):
                b = w * (1 + g) if g else w.clone()
                if fixed:
                    b = b + fixed * sc * self._randn(w)
                p.copy_(b)
                self.base.append(b)
        self.resample()

    def _randn(self, w):
        return torch.randn(w.shape, generator=self.gen, device=w.device, dtype=w.dtype)

    def resample(self):
        lv = self.spec.get("noise")
        if not lv:
            return
        with torch.no_grad():
            for (_, p), b, sc in zip(self.params, self.base, self.scale):
                p.copy_(b + lv * sc * self._randn(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--model", default="pet-omatpes-v2")
    ap.add_argument("--stride", type=int, default=16, help="fs (1, 2, 4, ..., 128)")
    ap.add_argument("--T", type=float, default=600.0)
    ap.add_argument("--ps", type=float, default=100.0)
    ap.add_argument("--time-constant", type=float, default=100.0, help="fs (friction 0.01/fs as in the references)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inject", default="none", help="mode:level[,mode:level] (noise, weights, gain) or none")
    ap.add_argument("--every", type=int, default=1, help="a frame every n strides")
    ap.add_argument("--name")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from flashmd import get_pretrained
    from flashmd.ase.langevin import Langevin

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    _, model = get_pretrained(args.model, args.stride)
    model = model.to(device)
    label = "flashmd" if args.inject == "none" else f"flashmd+{args.inject}"
    name = args.name or f"{label.replace(':', '_').replace('+', '_').replace(',', '_')}_dt{args.stride}_s{args.seed}"
    out = pathlib.Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)

    a0 = read(args.start, 0)
    atoms = a0.copy()
    atoms.calc = None
    atoms.info = dict(charge=0, spin=1)
    for k in [k for k in atoms.arrays if k not in ("numbers", "positions")]:
        atoms.arrays.pop(k)
    rng = np.random.default_rng(args.seed)
    thermalize_momenta(atoms, temperature_K=args.T, rng=rng)
    atoms.set_velocities(atoms.get_velocities() - atoms.get_momenta().sum(0) / atoms.get_masses().sum())
    dyn = Langevin(atoms=atoms, timestep=args.stride * units.fs, temperature_K=args.T, model=model,
                   time_constant=args.time_constant * units.fs, fixcm=False, device=device, rng=rng)
    err = None
    if args.inject != "none":
        err = WeightErrors(model, dict(m.split(":") for m in args.inject.split(",")), 1000 + args.seed)
    meta = dict(backend=label, model=args.model, n_matrices_injected=0 if err is None else len(err.params),
                n_weights_injected=0 if err is None else int(sum(p.numel() for _, p in err.params)),
                device=device, args=dict(vars(args), dt=float(args.stride), stride=args.every))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    n_steps = int(round(args.ps * 1000 / args.stride))
    T, wall, status = [], [], "done"
    traj = out / "traj.extxyz"
    traj.unlink(missing_ok=True)
    for step in range(1, n_steps + 1):
        t0 = time.perf_counter()
        if err is not None:
            err.resample()
        dyn.run(1)
        wall.append(time.perf_counter() - t0)
        T.append(atoms.get_temperature())
        if not np.isfinite(T[-1]) or T[-1] > 10 * args.T:
            status = "blow-up"
            break
        if step % args.every == 0:
            fr = atoms.copy()
            fr.calc = None
            fr.info = dict(step=step, t_fs=step * args.stride, T_kin=T[-1], E_pot=0.0, charge=0, spin=1, source=name)
            write(traj, fr, append=True, format="extxyz")
    np.savez(out / "steps.npz", T_kin=np.array(T), wall=np.array(wall))
    summary = dict(status=status, steps=len(T), ps=len(T) * args.stride / 1000, T_mean=float(np.mean(T[len(T) // 10:])),
                   ms_per_step_median=1000 * float(np.median(wall)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
