"""Interchangeable compute backends with one interface.

Every backend is a context manager and provides
    upload(w)          -> handle usable as `w` in linear (on the CPU backends just the bf16-rounded array)
    linear(x, w)       -> x @ w.T, x of shape (..., K), w of shape (N, K)
    tcos(u, v)         -> tcos(u) * v, elementwise
    mul(u, v)          -> u * v, elementwise
    sensors()          -> dict of sensor readings, or None
All inputs are rounded to bfloat16 first; all outputs are float64.
"""


def get_backend(name, device_id=0):
    if name == "reference":
        from .reference import ReferenceBackend

        return ReferenceBackend()
    if name == "bf16":
        from .bf16 import Bf16Backend

        return Bf16Backend()
    if name == "emulator":
        from .emulator import EmulatorBackend

        return EmulatorBackend()
    if name == "qant":
        from .qant import QantBackend

        return QantBackend(device_id)
    raise ValueError(f"unknown backend {name!r}")
