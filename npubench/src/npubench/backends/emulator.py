"""Statistical emulator of the NPU, fitted to the hardware benchmarks.

Linear (B1/B2): y = (1 + gain) * x @ w.T + S * (sys * xi(x_b, w_j) + noise * eta), with the output scale
S_bj = |x_b| |w_j| / sqrt(K). This scale is per input vector and per weight row, so the model is scale-invariant
like the hardware. xi is a frozen pseudo-random N(0, 1) value that is a deterministic function of the input vector
and the weight row, so repeated identical calls reproduce it as on the hardware; eta is fresh noise per call.
tcos (B3): fitted Fourier series times v, plus noise with variance v^2 (s0^2 + s_phase^2 sin^2 u + s_amp^2 cos^2 u).
mul: bf16 product plus noise proportional to the per-call maxima (M1 value, not yet re-measured on 2.4.0).
Known gaps: sparse inputs are about 1.5x worse on the hardware than modelled; the tcos amplitude (+-2 %) and 3rd
harmonic (2-6 %) jump at every calibration (~3 min) on the hardware but are fixed here; no calibration latency.
"""

import hashlib
import json
import pathlib

import numpy as np

from ..dtypes import bf, f32, f64
from .reference import ReferenceBackend

PARAMS_V0 = pathlib.Path(__file__).with_name("emulator_params_v0.json")
CODE_DIM = 256


class EmulatorBackend(ReferenceBackend):
    name = "emulator"

    def __init__(self, params=PARAMS_V0, seed=0):
        self.p = json.loads(pathlib.Path(params).read_text())
        self.rng = np.random.default_rng(seed)
        self.a = np.array(self.p["tcos"]["fourier_a"])
        self.b = np.array(self.p["tcos"]["fourier_b"])

    def linear(self, x, w):
        x, w = bf(x), bf(w)
        xs = x.reshape(-1, x.shape[-1])
        xf, wf = f64(xs), f64(w)
        p = self.p["linear"]
        y = f64(bf(f32(xs) @ f32(w).T)) * (1 + p["gain"])
        S = np.outer(np.linalg.norm(xf, axis=1), np.linalg.norm(wf, axis=1)) / np.sqrt(xs.shape[1])
        xi = _row_codes(xs, b"x") @ _row_codes(w, b"w").T / np.sqrt(CODE_DIM)
        y += S * (p["sys_rel"] * xi + p["noise_rel"] * self.rng.standard_normal(y.shape))
        return y.reshape(*x.shape[:-1], w.shape[0])

    def tcos(self, u, v):
        u, v = f64(bf(u)), f64(bf(v))
        n = np.arange(len(self.a))
        shape = (np.cos(u[..., None] * n) @ self.a) + (np.sin(u[..., None] * n) @ self.b)
        s0, sp, sa = self.p["tcos"]["noise_s0_sphase_samp"]
        sigma = np.abs(v) * np.sqrt(s0**2 + (sp * np.sin(u)) ** 2 + (sa * np.cos(u)) ** 2)
        return shape * v + sigma * self.rng.standard_normal(u.shape)

    def mul(self, u, v):
        u, v = f64(bf(u)), f64(bf(v))
        scale = np.abs(u).max() * np.abs(v).max()
        return u * v + self.p["mul"]["noise_rel_max"] * scale * self.rng.standard_normal(u.shape)


def _row_codes(a, salt):
    """Deterministic N(0, 1) code vector per row, seeded by a hash of the row's bytes."""
    out = np.empty((a.shape[0], CODE_DIM))
    for i, row in enumerate(a):
        h = hashlib.blake2b(np.ascontiguousarray(row).tobytes() + salt, digest_size=8).digest()
        out[i] = np.random.default_rng(int.from_bytes(h, "little")).standard_normal(CODE_DIM)
    return out
