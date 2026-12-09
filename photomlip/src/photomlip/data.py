"""Datasets of teacher-labelled configurations (extxyz) and batching for the student potentials.

Labels live in atoms.info["E_teacher"] (eV, total) and atoms.arrays["F_teacher"] (eV/A). Further info keys
(e.g. "source", "T", "density", "charge", "spin") describe how a configuration was sampled.
"""

import glob

import numpy as np
import torch
from ase.io import read, write

from .descriptors import neighbors

KEY_E, KEY_F = "E_teacher", "F_teacher"


def expand(patterns):
    """(file, index) pairs for globs; a pattern may end in an ASE slice, e.g. 'data/ref/*.extxyz@::5' (every 5th
    frame: consecutive MD frames are strongly correlated)."""
    out = []
    for pat in [patterns] if isinstance(patterns, str) else patterns:
        path, _, index = pat.partition("@")
        out += [(f, index or ":") for f in sorted(glob.glob(path))]
    return out


def load(paths):
    """Frames of files given as paths or (path, index) pairs."""
    out = []
    for p in [paths] if isinstance(paths, str) else paths:
        p, index = p if isinstance(p, tuple) else (p, ":")
        out += read(p, index=index)
    return out


def save(path, frames, append=True):
    write(path, frames, format="extxyz", append=append)


def label(atoms, energy, forces, **info):
    """A copy of atoms without calculator, carrying teacher labels and sampling metadata."""
    a = atoms.copy()
    a.calc = None
    a.info.update(info)
    a.info[KEY_E] = float(energy)
    a.arrays[KEY_F] = np.asarray(forces, dtype=np.float64)
    for k in ("momenta", "masses"):  # keep files small; MD state is not needed for training
        a.arrays.pop(k, None)
    return a


def prepare(atoms, elements, r_cut):
    i, j, shift = neighbors(atoms, r_cut)
    return dict(
        pos=np.asarray(atoms.positions, dtype=np.float64),
        s_idx=np.array([elements.index(z) for z in atoms.numbers]),
        i=i, j=j, shift=shift,
        E=float(atoms.info[KEY_E]) if KEY_E in atoms.info else np.nan,
        F=np.asarray(atoms.arrays[KEY_F]) if KEY_F in atoms.arrays else None,
        n=len(atoms),
    )


def collate(items, dtype=torch.float32, device=None):
    """Concatenate prepared configurations into one batch (one graph with offset indices), on `device`."""
    off = np.cumsum([0] + [it["n"] for it in items[:-1]])
    b = dict(
        pos=torch.tensor(np.concatenate([it["pos"] for it in items]), dtype=dtype),
        s_idx=torch.tensor(np.concatenate([it["s_idx"] for it in items])),
        i=torch.tensor(np.concatenate([it["i"] + o for it, o in zip(items, off)])),
        j=torch.tensor(np.concatenate([it["j"] + o for it, o in zip(items, off)])),
        shift=torch.tensor(np.concatenate([it["shift"] for it in items]), dtype=dtype),
        cfg=torch.tensor(np.concatenate([np.full(it["n"], k) for k, it in enumerate(items)])),
        n_cfg=len(items),
        n_atoms=torch.tensor([it["n"] for it in items], dtype=dtype),
        E=torch.tensor([it["E"] for it in items], dtype=torch.float64),
    )
    if all(it["F"] is not None for it in items):
        b["F"] = torch.tensor(np.concatenate([it["F"] for it in items]), dtype=dtype)
    if device is not None:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
    return b
