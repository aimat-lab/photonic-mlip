import numpy as np

from ..dtypes import bf, f64


class ReferenceBackend:
    """Exact fp64 math on bf16-rounded inputs: the ideal result for the inputs the NPU actually receives."""

    name = "reference"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def upload(self, w):
        return bf(w)

    def linear(self, x, w):
        return f64(bf(x)) @ f64(bf(w)).T

    def tcos(self, u, v):
        return np.cos(f64(bf(u))) * f64(bf(v))

    def mul(self, u, v):
        return f64(bf(u)) * f64(bf(v))

    def sensors(self):
        return None
