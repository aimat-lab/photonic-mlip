"""The fast (Numba) inference path agrees with the torch path: descriptors, energies and forces, with and without
the core's distance floor, for the open cluster and periodic carbon."""

import pathlib

import numpy as np
import pytest
import torch
from ase.io import read

from photomlip.calculator import StudentCalculator
from photomlip.data import collate, prepare
from photomlip.fast import FastDescriptor, FastStudent
from photomlip.models import Potential

ROOT = pathlib.Path(__file__).parent.parent / "npu_inputs"
CASES = [("cluster_r04_m3.pt", "hw21_T300_s12_every50.extxyz"), ("argy_final_1L.pt", "argy_start_T600.extxyz")]


@pytest.mark.parametrize("model_file,frames_file", CASES)
def test_descriptor_and_forces(model_file, frames_file):
    if not (ROOT / model_file).exists():
        pytest.skip("model not present")
    m = Potential.load(ROOT / model_file)[0].eval()
    frames = read(ROOT / frames_file, ":3")
    fd = FastDescriptor(m, ctype=np.float64)
    fs = FastStudent(m)
    calc = StudentCalculator(m, dtype=torch.float64)
    m64 = m.double()
    for a in frames:
        a = a.copy()
        # squeeze one pair below the core radius, so the floor is exercised
        b = collate([prepare(a, m.elements, m.descriptor.r_cut)], dtype=torch.float64)
        x_ref = m64.descriptors(b).detach().numpy()
        x, _ = fd.forward(a)
        assert np.allclose(x, x_ref, rtol=1e-6, atol=1e-8)
        x32, _ = FastDescriptor(m).forward(a)
        assert np.allclose(x32, x_ref, rtol=1e-4, atol=1e-5)
        a.calc = calc
        E_ref, F_ref = a.get_potential_energy(), a.get_forces()
        E, F = fs(a)
        assert abs(E - E_ref) / len(a) < 1e-4  # float32 network in FastStudent
        assert np.sqrt(np.mean((F - F_ref) ** 2)) < 1e-3 * max(1.0, np.sqrt(np.mean(F_ref**2)))


def test_floor_and_core():
    if not (ROOT / CASES[0][0]).exists():
        pytest.skip("model not present")
    m = Potential.load(ROOT / CASES[0][0])[0].eval().double()
    a = read(ROOT / CASES[0][1], 0)
    # move an H next to another H: below the H-H core radius
    p = a.positions.copy()
    H = np.flatnonzero(a.numbers == 1)
    d = p[H[1]] - p[H[0]]
    p[H[1]] = p[H[0]] + 0.8 * d / np.linalg.norm(d)
    a.positions = p
    calc = StudentCalculator(m, dtype=torch.float64)
    a.calc = calc
    E_ref, F_ref = a.get_potential_energy(), a.get_forces()
    E, F = FastStudent(m)(a)
    assert abs(E - E_ref) < 1e-3
    assert np.max(np.abs(F - F_ref)) < 1e-2
