"""Controlled analog-like errors in the matmuls of a cosine student, for the precision-tolerance experiment: how much
error can MD with the student absorb before its statistics change? Same interface as the npubench backends
(upload, linear, context manager), so photomlip.engine.Engine runs on it unchanged.

Error models, each with one level parameter, all relative to the scale the NPU's own error follows (per input vector
and per weight row, B1/B2): S_bj = |x_b| |w_j| / sqrt(K).
- noise:   y = x W^T + level * S * eta, eta ~ N(0, 1) fresh in every call (white, unbiased; heats a thermostat).
- weights: y = x (W + dW)^T with a fixed dW_jk = level * |w_j| / sqrt(K) * xi_jk, xi ~ N(0, 1) drawn once per upload: a
           smooth, systematic error. The engines upload W and W^T (and P and P^T) separately, so a matrix and its
           transpose get independent dW, as on the NPU: forward and backward products are then not exactly consistent,
           and the forces are not the gradient of one perturbed energy (slightly non-conservative).
- bits:    b-bit symmetric fixed point (scale = max |.| per row) for the input vectors, the weight rows and the output
           vectors (an ideal DAC / ADC of b bits); deterministic, input-dependent, not smooth.
- gain:    y = (1 + level) x W^T, a common gain of every product (the NPU's: about -0.4 %); level may be negative.
For comparison: the NPU's linear error is ~1 % of the output spread (~6.7 effective bits), mostly systematic.
Usage: get_backend("inject:noise:0.01"), "inject:weights:0.02", "inject:bits:6", "inject:gain:-0.004".
With PHOTOMLIP_INJECT_DEVICE set (e.g. "cuda"), the same error models run in torch float32 on that device (TF32 off):
for two-layer students, whose 1024 x 1024 matrices make the float64 CPU matmuls of many parallel trajectories memory
bound. Float32 rounding (1e-7) is far below the smallest injected level (0.25 %). Default: numpy float64 on the CPU.
"""

import os

import numpy as np


def quantize(a, bits):
    """Symmetric b-bit fixed point per row (last axis), scale = max |a| of the row."""
    a = np.asarray(a, dtype=np.float64)
    q = 2 ** (bits - 1) - 1
    s = np.max(np.abs(a), axis=-1, keepdims=True)
    s = np.where(s > 0, s, 1.0)
    return np.round(a / s * q) * s / q


def quantize_t(a, bits):
    """quantize() in torch."""
    import torch

    q = 2 ** (bits - 1) - 1
    s = a.abs().amax(dim=-1, keepdim=True)
    s = torch.where(s > 0, s, torch.ones_like(s))
    return torch.round(a / s * q) * s / q


class InjectedBackend:
    def __init__(self, mode, level, seed=0, device=None):
        if mode not in ("noise", "weights", "bits", "gain"):
            raise ValueError(mode)
        self.mode, self.level = mode, float(level)
        self.name = f"inject_{mode}_{level}"
        self.rng = np.random.default_rng(seed)
        self.device = device or os.environ.get("PHOTOMLIP_INJECT_DEVICE") or None
        if self.device:
            import torch

            torch.backends.cuda.matmul.allow_tf32 = False
            self.torch, self.gen = torch, torch.Generator(device=self.device).manual_seed(seed)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def sensors(self):
        return None

    def upload(self, w):
        w = np.asarray(w, dtype=np.float64)
        if self.mode == "weights":
            scale = np.linalg.norm(w, axis=1, keepdims=True) / np.sqrt(w.shape[1])
            w = w + self.level * scale * self.rng.standard_normal(w.shape)
        elif self.mode == "bits":
            w = quantize(w, int(self.level))
        return self.torch.tensor(w, dtype=self.torch.float32, device=self.device) if self.device else w

    def linear(self, x, w):
        if self.device:
            return self._linear_t(x, w)
        x = np.asarray(x, dtype=np.float64)
        if self.mode == "bits":
            return quantize(quantize(x, int(self.level)) @ w.T, int(self.level))
        y = x @ w.T
        if self.mode == "noise" and self.level > 0:
            S = np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(w, axis=1)) / np.sqrt(x.shape[1])
            y += self.level * S * self.rng.standard_normal(y.shape)
        elif self.mode == "gain":
            y *= 1 + self.level
        return y

    def _linear_t(self, x, w):
        t = self.torch
        x = t.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        if self.mode == "bits":
            y = quantize_t(quantize_t(x, int(self.level)) @ w.T, int(self.level))
        else:
            y = x @ w.T
            if self.mode == "noise" and self.level > 0:
                S = t.outer(x.norm(dim=1), w.norm(dim=1)) / np.sqrt(x.shape[1])
                y = y + self.level * S * t.randn(y.shape, generator=self.gen, device=self.device)
            elif self.mode == "gain":
                y = y * (1 + self.level)
        return y.double().cpu().numpy()
