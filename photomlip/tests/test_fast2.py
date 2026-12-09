"""The optimized CPU path (fast2.Fast2Student) gives the energies and forces of fast.FastStudent: open cluster and
periodic cells, with and without the Verlet skin, after moving the atoms (list reuse) and with a pair inside the
core's floor."""

import pathlib

import numpy as np
import pytest
from ase.io import read

from photomlip.fast import FastStudent
from photomlip.fast2 import Fast2Student
from photomlip.models import Potential

ROOT = pathlib.Path(__file__).parent.parent / "npu_inputs"
CASES = [("cluster_r04_m3.pt", "hw21_T300_s12_every50.extxyz", 1), ("argy_final_1L.pt", "argy_start_T600.extxyz", 1),
         ("argy_final_1L.pt", "argy_start_T600.extxyz", 2)]


def _check(ref, new, a):
    E0, F0 = ref(a)
    E1, F1 = new(a)
    assert abs(E1 - E0) / len(a) < 2e-5, (E0, E1)
    assert np.sqrt(np.mean((F1 - F0) ** 2)) < 2e-4 * max(1.0, np.sqrt(np.mean(F0 ** 2)))


@pytest.mark.parametrize("model_file,frames_file,rep", CASES)
@pytest.mark.parametrize("skin", [0.0, 1.0])
@pytest.mark.parametrize("backend", ["c", "numba"])
def test_matches_fast(model_file, frames_file, rep, skin, backend):
    if not (ROOT / model_file).exists():
        pytest.skip("model not present")
    m = Potential.load(ROOT / model_file)[0].eval()
    ref, new = FastStudent(m), Fast2Student(m, skin=skin, backend=backend)
    assert new.backend == backend
    rng = np.random.default_rng(0)
    for a in read(ROOT / frames_file, ":2"):
        a = a.repeat((rep, 1, 1)) if rep > 1 else a
        _check(ref, new, a)
        for _ in range(3):  # small moves: the Verlet list is reused, pairs cross r_cut
            a.positions += rng.normal(0, 0.05, a.positions.shape)
            _check(ref, new, a)


@pytest.mark.parametrize("backend", ["c", "numba"])
def test_floor_and_core(backend):
    if not (ROOT / CASES[0][0]).exists():
        pytest.skip("model not present")
    m = Potential.load(ROOT / CASES[0][0])[0].eval()
    a = read(ROOT / CASES[0][1], 0)
    p = a.positions.copy()
    H = np.flatnonzero(a.numbers == 1)
    d = p[H[1]] - p[H[0]]
    p[H[1]] = p[H[0]] + 0.8 * d / np.linalg.norm(d)
    a.positions = p
    _check(FastStudent(m), Fast2Student(m, backend=backend), a)


@pytest.mark.parametrize("model_file,frames_file,rep", CASES[:2])
def test_engine_host_paths_agree(model_file, frames_file, rep):
    """The NPU engine on a CPU stand-in backend gives the same energies and forces with the fast2 host side as with
    the fast one, for a single frame and for batched trajectories with their own neighbor lists."""
    if not (ROOT / model_file).exists():
        pytest.skip("model not present")
    from photomlip.engine import Engine, get_backend

    m = Potential.load(ROOT / model_file)[0].eval()
    frames = read(ROOT / frames_file, ":3")
    be = get_backend("inject:noise:0")  # exact matmuls (the npubench "reference" rounds its inputs to bf16, which
    # turns float32-level host differences into ~0.2 % force differences)
    e1, e2 = Engine(m, be, "A", host="fast", skin=0.4), Engine(m, be, "A", host="fast2", skin=0.4)
    assert e2.host == "fast2"
    E1, F1 = e1.batch(frames, [e1.desc.new_list() for _ in frames])
    E2, F2 = e2.batch(frames, [e2.desc.new_list() for _ in frames])
    for a, b, Fa, Fb in zip(E1, E2, F1, F2):
        assert abs(a - b) / len(Fa) < 2e-5
        assert np.sqrt(np.mean((Fa - Fb) ** 2)) < 2e-4 * max(1.0, np.sqrt(np.mean(Fa ** 2)))
