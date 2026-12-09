import time

import numpy as np

from ..dtypes import bf, f64


class QantBackend:
    """The real NPU through the Q.ANT toolkit >= 2.4 (modules generic/native/ai/info).

    Use as a context manager: the NPU is released on exit, also after errors.
    """

    name = "qant"
    retries = 3  # transient device faults (2026-11-13): a call that fails or returns non-finite values is repeated

    def __init__(self, device_id=0):
        from qant_native_computing_toolkit import ai, generic, info, native

        self.ai, self.generic, self.info, self.native = ai, generic, info, native
        self.dev = device_id
        self.faults = {"nonfinite": 0, "error": 0}  # repeated calls, by cause

    def _call(self, fn, *args):
        """fn(*args) as float64, repeated up to `retries` times after a toolkit error ("Error in matrix vector mul
        execution. Failed with errno -12") or a non-finite result (NaN outputs). Both are rare (each seen once or twice
        in several 10^6 calls by 2026-11-13). Counted in self.faults; raises if the fault persists."""
        for attempt in range(self.retries + 1):
            try:
                with np.errstate(invalid="ignore"):
                    y = f64(fn(*args))
            except RuntimeError as e:
                if "Toolkit Error" not in str(e) or attempt == self.retries:
                    raise
                self.faults["error"] += 1
                time.sleep(0.1)
                continue
            if np.isfinite(y).all():
                return y
            self.faults["nonfinite"] += 1
        raise RuntimeError(f"NPU result still non-finite after {self.retries} repetitions")

    def __enter__(self):
        self.generic.init_npu(self.dev)
        return self

    def __exit__(self, *exc):
        self.generic.release_npu(self.dev)
        return False

    def upload(self, w):
        return self.generic.upload(bf(w), self.generic.DataRole.Weights, self.dev)

    def linear(self, x, w):
        if isinstance(w, np.ndarray):
            return self._call(self.native.linear_fprop, bf(x), bf(w), self.dev)
        return self._call(self.native.linear_fprop_preloaded_weights, bf(x), w)

    def tcos(self, u, v):
        u, v = bf(u), bf(v)
        return self._call(self.native.calc_scaled_periodic_nl_fprop, u.ravel(), v.ravel(), self.dev).reshape(u.shape)

    def mul(self, u, v):
        u, v = bf(u), bf(v)
        return self._call(self.native.mul_elementwise, u.ravel(), v.ravel(), self.dev).reshape(u.shape)

    def sensors(self):
        s = {k: float(v) for k, v in dict(self.info.get_sensor_info(self.dev)).items()}
        s["unix_time"] = time.time()
        return s
