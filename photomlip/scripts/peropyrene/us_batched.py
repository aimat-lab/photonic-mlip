"""Batched umbrella sampling of the reaction with a 1/r student on a compute backend (the NPU run of the 1/r case).

All windows of the two free-energy profiles advance together: the 13 torsion windows, the 4 chain windows pulled up
from cis (1.60-2.10 A) and the 7 cis-like gap windows (1.95-2.55 A), 24 molecules. Each step is one call of
photomlip.invr.InvREngine.batch with one row per molecule in every matrix product, so on the NPU a step costs one call
per product for all windows. Dynamics: Langevin (BAOAB; friction 0.01/fs, 0.5 fs, 500 K) with the windows' harmonic
biases as in sample_windows.py (torsion 3 eV/rad^2, chain 10 eV/A^2, gap 60 eV/A^2). Every window starts from the
first frame of the same window in a reference run (the teacher's, runs/perop_dist_T500) with fresh Maxwell-Boltzmann
velocities, equilibrates for --eq-ps, then stores a frame every --every-fs with the unbiased student energy and forces,
in the format of sample_windows.py (wham.py and pmf_compare.sh read it).

Two modes:
- --prepare: write the start structures with their window data and the atom roles (needs scripts/peropyrene/
  mace_paths.py and networkx; run where the reference run is) to --starts.
- run (default): only numpy, ASE and photomlip, so it runs on the NPS. --minutes limits the wall time of one segment;
  the run resumes from <out>/state.npz (positions, velocities, forces, step, rng state), so long runs go in segments of
  at most 30 min on the NPU. <out>/DONE marks the end. Per segment: steps_<k>.npz (wall and NPU time per step, mean
  temperature) and meta_<k>.json (versions, sensors).
Usage: python scripts/peropyrene/us_batched.py --prepare --ref runs/perop_dist_T500 --starts npu_inputs/perop_us_starts.extxyz
       python scripts/peropyrene/us_batched.py --student model.pt --starts npu_inputs/perop_us_starts.extxyz \
           --backend qant --proj backend --ps 15 --minutes 25 --out runs/perop_us_npu_1L
"""

import argparse
import json
import pathlib
import time

import numpy as np
from ase import units
from ase.io import read, write

TORSIONS = list(range(180, -1, -15))
UP = (1.6, 1.75, 1.9, 2.1)
GAP_CIS = tuple(round(1.95 + 0.1 * i, 2) for i in range(7))  # 1.95 ... 2.55; 2.65 and 2.75 are trans-like
ROLE_KEYS = ("a", "c1", "c2", "b", "f1", "f2", "hf1", "hf2")


def windows():
    """(file stem, name, kind, target, k) of the 24 windows of the two profiles (names as in sample_windows.py)."""
    w = [(f"tors_{t:03d}", f"tors{t:03d}", "tors", float(t), 3.0) for t in TORSIONS]
    w += [(f"dform_{d:.2f}", f"dform{d:.2f}", "dist", d, 10.0) for d in UP]
    w += [(f"gap_{d:.2f}", f"gap{d:.2f}", "dist", d, 60.0) for d in GAP_CIS]
    return w


def prepare(args):
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from mace_paths import START, roles

    r = roles(read(START / "reactant_E.xyz"), read(START / "product_trans.xyz"))
    out = []
    for stem, name, kind, target, k in windows():
        a = read(pathlib.Path(args.ref) / f"{stem}.extxyz", index=0)
        b = a.copy()
        b.calc = None
        b.info = dict(window=stem, wname=name, kind=kind, target=target, k_bias=k, ref=args.ref,
                      roles=json.dumps({key: int(r[key]) for key in ROLE_KEYS}))
        for key in list(b.arrays):
            if key not in ("numbers", "positions"):
                del b.arrays[key]
        out.append(b)
    write(args.starts, out, format="extxyz")
    print(f"wrote {len(out)} start structures to {args.starts}")


def dihedral(p, i, j, k, l):
    """Dihedral i-j-k-l in rad (ASE's sign convention) and its gradient, for a batch p (B, n, 3)."""
    F, G, H = p[:, i] - p[:, j], p[:, j] - p[:, k], p[:, l] - p[:, k]
    A, B = np.cross(F, G), np.cross(H, G)
    gn = np.linalg.norm(G, axis=1)
    a2, b2 = (A * A).sum(1), (B * B).sum(1)
    phi = np.arctan2((np.cross(B, A) * G).sum(1) / gn, (A * B).sum(1))
    g = np.zeros_like(p)
    fg, hg = (F * G).sum(1) / (a2 * gn), (H * G).sum(1) / (b2 * gn)
    g[:, i] = -(gn / a2)[:, None] * A
    g[:, l] = (gn / b2)[:, None] * B
    g[:, j] = (gn / a2)[:, None] * A + fg[:, None] * A - hg[:, None] * B
    g[:, k] = -(gn / b2)[:, None] * B - fg[:, None] * A + hg[:, None] * B
    return phi, g


def distance(p, i, j):
    d = p[:, i] - p[:, j]
    r = np.linalg.norm(d, axis=1)
    g = np.zeros_like(p)
    g[:, i], g[:, j] = d / r[:, None], -d / r[:, None]
    return r, g


class Bias:
    """Harmonic biases of all windows: torsion windows in rad (periodic), distance windows in A."""

    def __init__(self, starts, r):
        self.r = r
        self.tors = np.array([a.info["kind"] == "tors" for a in starts])
        self.s0 = np.array([np.radians(a.info["target"]) if a.info["kind"] == "tors" else a.info["target"]
                            for a in starts])
        self.k = np.array([a.info["k_bias"] for a in starts])

    def __call__(self, pos):
        r = self.r
        phi, gphi = dihedral(pos, r["a"], r["c1"], r["c2"], r["b"])
        d, gd = distance(pos, r["f1"], r["f2"])
        s = np.where(self.tors, phi, d)
        g = np.where(self.tors[:, None, None], gphi, gd)
        ds = s - self.s0
        ds = np.where(self.tors, (ds + np.pi) % (2 * np.pi) - np.pi, ds)
        return s, 0.5 * self.k * ds * ds, -(self.k * ds)[:, None, None] * g


def describe(a, r):
    C = a.positions[a.numbers == 6]
    sv = np.linalg.svd(C - C.mean(0), compute_uv=False)
    return dict(torsion=float(a.get_dihedral(r["a"], r["c1"], r["c2"], r["b"])),
                d_form=float(a.get_distance(r["f1"], r["f2"])),
                hcch=float(a.get_dihedral(r["hf1"], r["f1"], r["f2"], r["hf2"])),
                d_central=float(a.get_distance(r["c1"], r["c2"])), planarity=float(sv[2]))


def run(args):
    from photomlip.engine import get_backend
    from photomlip import npu_yield
    from photomlip.invr import InvREngine, InvRPotential

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("already done")
        return
    starts = read(args.starts, ":")
    r = json.loads(starts[0].info["roles"])
    bias = Bias(starts, r)
    model = InvRPotential.load(args.student)[0]
    m = starts[0].get_masses()[None, :, None]
    kT = units.kB * args.T
    dt, gamma = args.dt * units.fs, args.friction / units.fs
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt((1 - c1 * c1) * kT / m)
    n_eq = int(round(args.eq_ps * 1000 / args.dt))
    every = int(round(args.every_fs / args.dt))
    n_tot = n_eq + every * int(round(args.ps * 1000 / args.every_fs))
    state = out / "state.npz"
    if state.exists():
        z = np.load(state, allow_pickle=True)
        x, v, F, step, seg = z["x"], z["v"], z["F"], int(z["step"]), int(z["segment"]) + 1
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(str(z["rng"]))
        n_fr = max(0, (step - n_eq) // every)
        for a in starts:  # drop frames written after the last saved state
            f = out / f"{a.info['window']}.extxyz"
            if f.exists():
                fr = read(f, ":")
                if len(fr) > n_fr:
                    write(f, fr[:n_fr], format="extxyz")
    else:
        rng = np.random.default_rng(args.seed)
        x = np.array([a.positions for a in starts], dtype=np.float64)
        v = rng.standard_normal(x.shape) * np.sqrt(kT / m)
        v -= (m * v).sum(1, keepdims=True) / m.sum(1, keepdims=True)
        F, step, seg = None, 0, 0
        for a in starts:
            (out / f"{a.info['window']}.extxyz").unlink(missing_ok=True)
    desc = f"{args.student} on {args.backend} (proj {args.proj}), batched"
    t_end = time.time() + 60 * args.minutes
    wall, npu, Tk = [], [], []
    with get_backend(args.backend, seed=args.seed) as be:
        if args.backend.startswith("inject:"):
            meta = dict(backend=args.backend)
        else:
            from npubench.meta import collect

            meta = collect(be, seed=args.seed)
        eng = InvREngine(model, be, max_rows=args.max_rows, proj=args.proj, lin_gain=args.lin_gain, avg=args.avg,
                         rot=args.rot, pt_near=args.pt_near, p_near=args.p_near)
        print(f"linear gain correction: {eng.lin_gain:+.5f} (measured per matrix: {eng.lin_gain_measured})", flush=True)
        meta.update(lin_gain=eng.lin_gain, lin_gain_measured=eng.lin_gain_measured)

        def force(pos):
            E, Fm = eng.batch(pos)
            s, Eb, Fb = bias(pos)
            return E, Fm, s, Fm + Fb

        if F is None:
            E, Fm, s, F = force(x)
        status = "time limit"
        yield_check = args.backend == "qant"  # another user on the NPS: end the segment (photomlip.npu_yield)
        while step < n_tot and time.time() < t_end:
            if yield_check and npu_yield.requested():
                status = f"yielded ({npu_yield.reason()})"
                break
            t, npu0 = time.perf_counter(), eng.timing["npu"]
            v += 0.5 * dt * F / m
            x += 0.5 * dt * v
            v = c1 * v + c2 * rng.standard_normal(x.shape)
            x += 0.5 * dt * v
            E, Fm, s, F = force(x)
            v += 0.5 * dt * F / m
            step += 1
            wall.append(time.perf_counter() - t)
            npu.append(eng.timing["npu"] - npu0)
            T_mol = (m * v * v).sum((1, 2)) / (3 * x.shape[1] * units.kB)
            Tk.append(T_mol)
            if not (np.isfinite(x).all() and T_mol.max() < 5 * args.T):
                status = f"blow-up at step {step}"
                break
            if step > n_eq and (step - n_eq) % every == 0:
                i = (step - n_eq) // every - 1
                for b_, a in enumerate(starts):
                    tors = a.info["kind"] == "tors"
                    fr = a.copy()
                    fr.positions = x[b_]
                    fr.info = {"E_student": float(E[b_]), "student": desc, "name": f"{a.info['wname']}_{i:03d}",
                               "charge": 0, "spin": 1,
                               "cv": float(np.degrees(s[b_]) % 360 if tors else s[b_]),
                               "cv_target": float(a.info["target"]), "k_bias": float(a.info["k_bias"]),
                               "T": args.T, "T_kin": float(T_mol[b_]), "step": step, **describe(fr, r)}
                    fr.arrays["F_student"] = Fm[b_]
                    write(out / f"{a.info['window']}.extxyz", fr, format="extxyz", append=True)
                np.savez(state, x=x, v=v, F=F, step=step, segment=seg, rng=json.dumps(rng.bit_generator.state))
        if step >= n_tot:
            status = "done"
        try:
            meta["sensors_after"] = be.sensors()
        except AttributeError:
            pass
        meta["device_faults"] = dict(getattr(be, "faults", {}))  # repeated NPU calls (npubench qant backend)
    np.savez(state, x=x, v=v, F=F, step=step, segment=seg, rng=json.dumps(rng.bit_generator.state))
    wall, npu, Tk = np.array(wall), np.array(npu), np.array(Tk)
    np.savez(out / f"steps_{seg:02d}.npz", wall=wall, npu=npu, T_kin=Tk)
    meta.update(args=vars(args), segment=seg, status=status, steps=int(len(wall)), step_end=step, n_total=n_tot,
                n_molecules=len(starts), ms_per_step_median=1e3 * float(np.median(wall)) if len(wall) else None,
                ms_npu_per_step_median=1e3 * float(np.median(npu)) if len(npu) else None,
                n_slow_steps=int((wall > 1.0).sum()), calls_per_step=eng.timing["calls"] / max(len(wall), 1),
                T_mean=float(Tk.mean()) if len(Tk) else None)
    (out / f"meta_{seg:02d}.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"segment {seg}: {status}, step {step}/{n_tot}, {len(wall)} steps, "
          f"{meta['ms_per_step_median']} ms/step (NPU {meta['ms_npu_per_step_median']}), T {meta['T_mean']}", flush=True)
    if status == "done":
        (out / "DONE").touch()
    elif status.startswith("blow-up"):
        (out / "FAILED").write_text(status)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--ref", default="runs/perop_dist_T500", help="--prepare: reference run with the windows")
    ap.add_argument("--starts", required=True)
    ap.add_argument("--student")
    ap.add_argument("--backend", default="inject:noise:0")
    ap.add_argument("--proj", choices=["host", "backend", "fwd"], default="backend",
                    help="P, P^T on the host, both on the backend (placement H), or P on the backend and P^T on the host")
    ap.add_argument("--avg", help="averaging of backend products, photomlip.invr.InvREngine (e.g. Pt:perm:4)")
    ap.add_argument("--rot", help="products with Hadamard-rotated inputs, photomlip.invr.InvREngine (e.g. P)")
    ap.add_argument("--pt-near", type=float, help="A: P^T rows of shorter pairs on the host (InvREngine pt_near)")
    ap.add_argument("--p-near", type=float, help="A: P columns of shorter pairs on the host (InvREngine p_near)")
    ap.add_argument("--T", type=float, default=500.0)
    ap.add_argument("--dt", type=float, default=0.5, help="fs")
    ap.add_argument("--friction", type=float, default=0.01, help="1/fs")
    ap.add_argument("--eq-ps", type=float, default=0.3)
    ap.add_argument("--ps", type=float, default=15.0, help="production per window")
    ap.add_argument("--every-fs", type=float, default=25.0)
    ap.add_argument("--max-rows", type=int, default=4096)
    ap.add_argument("--lin-gain", help="correct the backend's common linear gain: a value or 'auto' (photomlip.engine)")
    ap.add_argument("--minutes", type=float, default=25.0, help="wall-time limit of this segment")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.prepare:
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
