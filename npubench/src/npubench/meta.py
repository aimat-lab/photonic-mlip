"""Metadata attached to every measurement: versions, device config, sensors, code hash."""

import glob
import hashlib
import importlib.metadata
import pathlib
import platform
import socket
import sys
import time

import numpy as np


def source_hash():
    """sha256 over the npubench sources, so every result can be traced to the code that produced it."""
    h = hashlib.sha256()
    root = pathlib.Path(__file__).parent
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect(backend, seed):
    meta = {
        "time_start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "argv": sys.argv,
        "backend": backend.name,
        "seed": seed,
        "npubench_src_sha256": source_hash(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ml_dtypes": _version("ml_dtypes"),
        "toolkit": _version("qant-native-computing-toolkit"),
        "device_configs_sha256": {
            p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:16]
            for p in sorted(glob.glob("/etc/qant-native-computing-driver/*.toml"))
        },
    }
    if backend.name == "qant":
        meta["device_id"] = backend.dev
        meta["available_npus"] = {str(k): str(v) for k, v in backend.generic.get_available_npus().items()}
        meta["version_info"] = {k: str(v) for k, v in dict(backend.info.get_version_info(backend.dev)).items()}
        meta["driver_info"] = str(backend.info.get_driver_info(backend.dev))
    meta["sensors_before"] = backend.sensors()
    return meta
