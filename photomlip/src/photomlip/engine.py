"""Inference of a cosine student on a compute backend: the photonic NPU or a CPU stand-in (npubench backends:
reference = exact fp64 on bf16 inputs, bf16, emulator = statistical model of the NPU, qant = the NPU).
Host side: photomlip.fast2 (C kernels, the optimized CPU path; since 2026-11-04) or, without a C compiler or with
host="fast", photomlip.fast (Numba). Both give the same descriptors and forces to float32 rounding.

Per element k the student is E_i = a_k . cos(W_k x~_i + b_k) + e0_k with the preconditioned descriptor
x~_i = (x_i - mean_k) P_k. Forces need dE/dx~_i = -W_k^T (a_k * sin(W_k x~_i + b_k)), which the descriptor Jacobian
(on the host, photomlip.fast: Numba kernels, no torch) turns into forces. On the backend, per element and step:
  path A: z = linear(x~, W)            (NPU)   cos z, sin z on the host
          dE/dx~ = linear(g, W^T)      (NPU)   g = -a * sin z
  path B: as A, but cos z and sin z = cos(z - pi/2) from the NPU's tcos (phases wrapped to [-pi, pi] on the host)
  path B<M> (M >= 2, e.g. "B5"): cos z and sin z from one tcos call on M phase-shifted copies f(z - s_k), s_k = pi k/M:
          cos z = (2/M) sum_k cos(s_k) f(z - s_k) / g,  sin z = (2/M) sum_k sin(s_k) f(z - s_k) / g.
          The NPU's tcos is f(u) = sum over odd n of a_n cos(n u), with harmonics that jump at every calibration
          (the benchmark notes); the sums cancel every odd harmonic below 2M - 1 whatever its value
          and average the noise down by sqrt(M / 2). Only the gain g (the remaining a_1, ~1 % jumps) is measured: one
          phase sweep at the start and after every calibration (a call slower than 1 s), and a batch hit by a
          calibration is recomputed. On a fused linear -> tcos -> linear device this needs per-copy phase offsets
          and an elementwise weighted sum, M h operations per atom against the 2 K h MACs of the two matmuls
          (~2 % for K 256, M 5); folding the weights into the next matrix instead would make it M times larger.
The bias b is added on the host: folding it into the matmul would put up to 2 pi into every weight row, and the
NPU's error scales with the row norm. Descriptors, the preconditioner, the short-range core and the readout a . c
stay on the host, as does everything between the calls (today's API returns every result to the host).
W and W^T are uploaded once (device memory). Rows are sent in chunks of at most `max_rows` per call. Several
configurations (e.g. independent trajectories) can share each call: Engine.batch stacks their rows per element.
Two-layer students (kind "cos2L", E_i = a . cos(W2 c1 + b2) [+ a1 . c1] + e0 with c1 = cos(W1 x~ + b1)) run with all
four matmuls on the backend:
  z1 = linear(x~, W1), z2 = linear(c1, W2)                     forward
  dE/dc1 = linear(-a * sin z2, W2^T) [+ a1], dE/dx~ = linear(-dE/dc1 * sin z1, W1^T)   backward
On path A the cosines and sines stay on the host; on path B / B<M> both layers' cosines and sines come from the tcos
as above (since 2026-11-13). The elementwise products stay on the host.
proj="backend" puts the projection on the backend too, x~ = linear(x - mean, P^T) and dE/dx = linear(dE/dx~, P), so
every dense product of placement H (breakeven.py: P, W, [W2, W2^T,] W^T, P^T) carries the backend's error; the
centring x - mean stays on the host (the NPU's error scales with the input norm). Default "host": P exact on the host.
lin_gain: the NPU's linear products carry a common gain, y = (1 + g) x W^T with g = -0.38 to -0.41 %, stable across
calibrations (the benchmark notes). It is small in the static force error but smooth in the configuration, so it
biases mean forces and free energies (1/r ring closure, 2026-11-08). lin_gain=g divides every backend product by
1 + g on the host; "auto" measures g at the start (measure_gain); None (default): no correction.
"""

import math
import re
import time

import numpy as np

from .fast import FastDescriptor
from .fast2 import Fast2Descriptor


def measure_gain(backend, mats, n=64, seed=12345):
    """Common gain g of the backend's linear products, y = (1 + g) x w^T + error: least-squares slope of the measured
    against the exact outputs, minus 1, for n random N(0, 1) input rows through each (host matrix, uploaded matrix)
    pair. Returns the mean over the matrices and the per-matrix values."""
    rng = np.random.default_rng(seed)
    per = []
    for w, h in mats:
        x = rng.standard_normal((n, w.shape[1])).astype(np.float32)
        y0 = x.astype(np.float64) @ np.asarray(w, dtype=np.float64).T
        y = np.asarray(backend.linear(x, h), dtype=np.float64)
        per.append(float((y * y0).sum() / (y0 * y0).sum() - 1))
    return float(np.mean(per)), per


def resolve_gain(lin_gain, backend, mats):
    """lin_gain None / float / "auto" -> (g, per-matrix measurements or None)."""
    if lin_gain is None:
        return 0.0, None
    if str(lin_gain) == "auto":
        return measure_gain(backend, mats)
    return float(lin_gain), None


class KeepCoresWarm:
    """Pin this process to `n` cores and run a nice-19 busy loop on each of them while inside the context.
    The NPU driver sleeps ~10 ms per call; the idle core then drops into C6, and the host work after each call runs
    ~7x slower (measured on the NPS: 21 vs 3 ms). The busy loops keep the cores awake and yield at once when this
    process wakes up. Costs n cores of power, needs no root."""

    def __init__(self, n=1):
        self.n = n

    def __enter__(self):
        import os
        import subprocess
        import sys

        self.old = os.sched_getaffinity(0)
        cores = sorted(self.old)[-self.n:]
        os.sched_setaffinity(0, set(cores))
        self.spinners = [subprocess.Popen(["taskset", "-c", str(c), "nice", "-n", "19", sys.executable, "-c",
                                           "while True: pass"]) for c in cores]
        return self

    def __exit__(self, *exc):
        import os

        for p in self.spinners:
            p.kill()
        os.sched_setaffinity(0, self.old)
        return False


def get_backend(name, device_id=0, seed=0):
    """npubench backends by name (reference, bf16, emulator, qant), or "inject:<mode>:<level>" (photomlip.inject)."""
    if name.startswith("inject:"):
        from .inject import InjectedBackend

        _, mode, level = name.split(":")
        return InjectedBackend(mode, float(level), seed)
    from npubench.backends import get_backend as gb

    return gb(name, device_id)


class Engine:
    """Energies and forces of a cos student (models.Potential, kind "cos") with the matmuls (and, on path B, the
    cosines) on `backend`. Use inside the backend's context (`with get_backend("qant") as be: Engine(m, be)`).
    skin: Verlet skin of the host neighbor list (A), for MD. host: "fast2" (default; falls back to "fast" without a C
    compiler) or "fast"; the one used is in self.host."""

    def __init__(self, model, backend, path="A", max_rows=4096, skin=0.0, host="fast2", proj="host", lin_gain=None):
        if model.hparams["kind"] not in ("cos", "cos2L"):
            raise ValueError(f"only cosine students run on the NPU, not {model.hparams['kind']!r}")
        if not re.fullmatch(r"A|B|B([2-9]|1[0-6])", path):
            raise ValueError(path)
        if (model.hparams.get("net_kw") or {}).get("lin"):
            raise ValueError("the linear readout (net_kw lin) is not implemented on the engine")
        if proj not in ("host", "backend"):
            raise ValueError(proj)
        self.proj = proj
        self.two = model.hparams["kind"] == "cos2L"
        self.model, self.be, self.path, self.max_rows = model.eval(), backend, path, max_rows
        self.shifts = int(path[1:]) if len(path) > 1 else 0
        if self.shifts:
            s = math.pi * np.arange(self.shifts) / self.shifts
            self.s, self.cC, self.cS = s, 2 * np.cos(s) / self.shifts, 2 * np.sin(s) / self.shifts
            self.gain, self.tcos_log, self._recal, self._slow = 1.0, [], True, False
        self.desc, self.host = None, "fast"
        if host == "fast2":
            try:
                self.desc, self.host = Fast2Descriptor(model, skin), "fast2"
            except RuntimeError:
                pass
        if self.desc is None:
            self.desc = FastDescriptor(model, skin)
        self.e_ref = model.e_ref.detach().double().numpy()
        self.W, self.Wt, self.b, self.a, self.e0, self.mean, self.P = [], [], [], [], [], [], []
        self.W2, self.W2t, self.b2, self.a1 = [], [], [], []
        self.Pf, self.Pb = [], []  # P^T and P on the backend (proj "backend")
        mats = []  # (host matrix, uploaded matrix), for lin_gain "auto"
        for pre, net in zip(model.precond, model.nets):
            W = net.W.detach().double().numpy()
            self.W.append(backend.upload(W))
            mats.append((W, self.W[-1]))
            self.Wt.append(backend.upload(np.ascontiguousarray(W.T)))
            self.b.append(net.b.detach().double().numpy())
            self.a.append(net.a.detach().double().numpy())
            self.e0.append(float(net.e0.detach()))
            self.mean.append(pre.mean.detach().numpy().astype(np.float32))
            self.P.append(np.ascontiguousarray(pre.P.detach().numpy().astype(np.float32)))
            if proj == "backend":
                P = pre.P.detach().double().numpy()
                self.Pf.append(backend.upload(np.ascontiguousarray(P.T)))
                self.Pb.append(backend.upload(np.ascontiguousarray(P)))
            if self.two:
                W2 = net.W2.detach().double().numpy()
                self.W2.append(backend.upload(W2))
                self.W2t.append(backend.upload(np.ascontiguousarray(W2.T)))
                self.b2.append(net.b2.detach().double().numpy())
                self.a1.append(None if net.a1 is None else net.a1.detach().double().numpy())
                mats.append((W2, self.W2[-1]))
        self.lin_gain, self.lin_gain_measured = resolve_gain(lin_gain, backend, mats)
        self.timing = dict(npu=0.0, host=0.0, calls=0)

    def _linear(self, x, w):
        out = []
        for s in range(0, len(x), self.max_rows):
            t = time.perf_counter()
            out.append(self.be.linear(x[s:s + self.max_rows], w))
            self._timed(t)
        y = np.concatenate(out)
        return y / (1 + self.lin_gain) if self.lin_gain else y

    def _project(self, xc, k):
        """x~ = (x - mean) P, on the host or the backend."""
        if self.proj == "host":
            return xc @ self.P[k]
        return self._linear(xc, self.Pf[k]).astype(np.float32)

    def _project_t(self, g, k):
        """dE/dx = dE/dx~ P^T, on the host or the backend."""
        g = g.astype(np.float32)
        if self.proj == "host":
            return g @ self.P[k].T
        return self._linear(g, self.Pb[k]).astype(np.float32)

    def _timed(self, t):
        dt = time.perf_counter() - t
        self.timing["npu"] += dt
        self.timing["calls"] += 1
        if self.shifts and dt > 1.0:  # a calibration ran in this call: the tcos gain may have jumped
            self._slow = True

    def _tcos_shifted(self, z, rows=768):
        """f(z - s_k) for all shifts, (M, *z.shape), in tcos calls of at most `rows` rows."""
        u = np.remainder(z[None] - self.s[:, None, None] + math.pi, 2 * math.pi) - math.pi
        u = u.reshape(-1, z.shape[-1])
        out = []
        for s in range(0, len(u), rows):
            t = time.perf_counter()
            out.append(self.be.tcos(u[s:s + rows], np.ones_like(u[s:s + rows])))
            self._timed(t)
        return np.concatenate(out).reshape(self.shifts, *z.shape)

    def calibrate_tcos(self, n_phase=1024, n_rep=8):
        """Gain g of the combined cosine from one sweep over [-pi, pi) (n_rep rows), and the raw shape's odd harmonics
        a_1..a_9 and even a_2, a_4 (from the unshifted copy) for the log."""
        phi = np.tile(np.linspace(-math.pi, math.pi, n_phase, endpoint=False), (n_rep, 1))
        t = time.time()
        f = self._tcos_shifted(phi).mean(1)  # (M, n_phase)
        C = np.tensordot(self.cC, f, 1)
        self.gain = float(C @ np.cos(phi[0]) / (np.cos(phi[0]) @ np.cos(phi[0])))
        harm = {f"a{n}": float(2 * f[0] @ np.cos(n * phi[0]) / n_phase) for n in (1, 2, 3, 4, 5, 7, 9)}
        resid = C / self.gain - np.cos(phi[0])
        self.tcos_log.append(dict(t=t, gain=self.gain, comb_resid_rms=float(np.sqrt(np.mean(resid**2))), **harm))
        self._recal = self._slow = False

    def _cos(self, z):
        if self.path == "A":
            return np.cos(z)
        t = time.perf_counter()
        u = np.remainder(z + math.pi, 2 * math.pi) - math.pi
        c = self.be.tcos(u, np.ones_like(u))
        self.timing["npu"] += time.perf_counter() - t
        self.timing["calls"] += 1
        return c

    def _sin(self, z):
        return np.sin(z) if self.path == "A" else self._cos(z - math.pi / 2)

    def _cos_sin(self, z):
        """cos z and sin z: on the host (A), from two tcos calls (B) or from the M shifted tcos copies (B<M>)."""
        if self.shifts:
            f = self._tcos_shifted(z)
            return np.tensordot(self.cC, f, 1) / self.gain, np.tensordot(self.cS, f, 1) / self.gain
        return self._cos(z), self._sin(z)

    def batch(self, frames, nlists=None):
        """Energies (eV) and forces (eV/A) of a list of ASE Atoms, all rows of one element in the same NPU calls.
        nlists: one neighbor list per frame from self.desc.new_list() (independent trajectories); default: one shared
        list.
        Path B<M>: re-measures the tcos gain when due, and recomputes a batch during which a calibration ran."""
        if not self.shifts:
            return self._batch(frames, nlists)
        for _ in range(3):
            if self._recal:
                self.calibrate_tcos()
            out = self._batch(frames, nlists)
            if not self._slow:
                break
            self._recal = True
        return out

    def _batch(self, frames, nlists):
        t0, npu0 = time.perf_counter(), self.timing["npu"]
        xs, states = zip(*[self.desc.forward(a, nlists[f] if nlists else None) for f, a in enumerate(frames)])
        E = np.array([float(self.e_ref[st[1]].sum()) for st in states])
        gxs = [np.zeros_like(x) for x in xs]
        for k in range(len(self.W)):
            sels = [np.flatnonzero(st[1] == k) for st in states]
            n = [len(sel) for sel in sels]
            if not sum(n):
                continue
            xt = self._project(np.concatenate([x[sel] for x, sel in zip(xs, sels)]) - self.mean[k], k)
            z = (self._linear(xt, self.W[k]) + self.b[k]).astype(np.float32)
            if self.two:
                c1, s1 = self._cos_sin(z)
                c1 = c1.astype(np.float32)
                z2 = (self._linear(c1, self.W2[k]) + self.b2[k]).astype(np.float32)
                c2, s2 = self._cos_sin(z2)
                e = c2.astype(np.float64) @ self.a[k] + self.e0[k]
                g1 = self._linear(-self.a[k] * s2, self.W2t[k])
                if self.a1[k] is not None:
                    e += c1.astype(np.float64) @ self.a1[k]
                    g1 += self.a1[k]
                gx = self._project_t(self._linear(-g1 * s1, self.Wt[k]), k)
            elif self.shifts:
                f = self._tcos_shifted(z)
                c, s = np.tensordot(self.cC, f, 1) / self.gain, np.tensordot(self.cS, f, 1) / self.gain
                e = c @ self.a[k] + self.e0[k]
                gx = self._project_t(self._linear(-self.a[k] * s, self.Wt[k]), k)
            else:
                e = self._cos(z).astype(np.float64) @ self.a[k] + self.e0[k]
                gx = self._project_t(self._linear(-self.a[k] * self._sin(z), self.Wt[k]), k)
            off = np.cumsum([0] + n)
            for f, sel in enumerate(sels):
                E[f] += e[off[f]:off[f + 1]].sum()
                gxs[f][sel] = gx[off[f]:off[f + 1]]
        F = []
        for f, st in enumerate(states):
            Ec, Fc = self.desc.core(st)
            E[f] += Ec
            F.append(self.desc.forces(st, gxs[f]) + Fc)
        self.timing["host"] += time.perf_counter() - t0 - (self.timing["npu"] - npu0)
        return E, F


try:
    from ase.calculators.calculator import Calculator, all_changes

    class EngineCalculator(Calculator):
        """ASE calculator on an Engine (one configuration per call)."""

        implemented_properties = ["energy", "forces"]

        def __init__(self, engine, **kwargs):
            super().__init__(**kwargs)
            self.engine = engine

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            E, F = self.engine.batch([self.atoms])
            self.results = {"energy": float(E[0]), "forces": F[0]}
except ImportError:  # pragma: no cover
    pass
