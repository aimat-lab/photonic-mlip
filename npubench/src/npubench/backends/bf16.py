import numpy as np

from ..dtypes import bf, f32, f64
from .reference import ReferenceBackend


class Bf16Backend(ReferenceBackend):
    """Digital bf16 floor: bf16 inputs, fp32 arithmetic, output rounded to bf16."""

    name = "bf16"

    def linear(self, x, w):
        return f64(bf(f32(bf(x)) @ f32(bf(w)).T))

    def tcos(self, u, v):
        return f64(bf(np.cos(f32(bf(u))) * f32(bf(v))))

    def mul(self, u, v):
        return f64(bf(f32(bf(u)) * f32(bf(v))))
