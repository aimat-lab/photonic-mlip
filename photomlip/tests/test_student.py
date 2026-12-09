import numpy as np
import torch
from ase import Atoms
from ase.build import bulk

from photomlip.data import KEY_E, KEY_F, collate, prepare
from photomlip.descriptors import PowerSpectrum
from photomlip.models import Potential

torch.set_default_dtype(torch.float64)


def cluster(seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-3, 3, (12, 3))
    a = Atoms("O4H8", positions=pos)
    a.info[KEY_E] = 0.0
    a.arrays[KEY_F] = np.zeros((12, 3))
    return a


def carbon():
    a = bulk("C", "diamond", a=3.567, cubic=True)
    a.rattle(0.1, seed=2)
    a.info[KEY_E] = 0.0
    a.arrays[KEY_F] = np.zeros((8, 3))
    return a


def model(elements, kind="cos"):
    d = PowerSpectrum(elements, r_cut=4.0, n_max=4, l_max=3)
    m = Potential(d, elements, K=16, kind=kind, h=32)
    for p in m.nets.parameters():
        torch.nn.init.normal_(p, std=0.3)
    for pre in m.precond:
        pre.P.copy_(torch.randn_like(pre.P) * 0.1)
    return m


def batch(atoms, elements):
    return collate([prepare(atoms, elements, 4.0)], dtype=torch.float64)


def test_rotation_invariance_and_forces():
    for atoms, el in ((cluster(), [8, 1]), (carbon(), [6])):
        m = model(el)
        b = batch(atoms, el)
        E, F = m(b)
        R = torch.tensor(np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0])
        a2 = atoms.copy()
        a2.positions = atoms.positions @ R.numpy().T
        a2.cell = np.asarray(atoms.cell) @ R.numpy().T
        E2, F2 = m(batch(a2, el))
        assert torch.allclose(E, E2, atol=1e-9)
        assert torch.allclose(F @ R.T, F2, atol=1e-8)
        k, h = 3, 1e-5
        for sgn, store in ((1, []), (-1, [])):
            pass
        ap, am = atoms.copy(), atoms.copy()
        ap.positions[k, 0] += h
        am.positions[k, 0] -= h
        fd = -(m(batch(ap, el), forces=False)[0] - m(batch(am, el), forces=False)[0]) / (2 * h)
        assert torch.allclose(fd, F[k, 0], atol=1e-6), (fd, F[k, 0])


def test_batching_matches_single():
    el = [8, 1]
    m = model(el, "mlp")
    a1, a2 = cluster(0), cluster(3)
    b = collate([prepare(a1, el, 4.0), prepare(a2, el, 4.0)], dtype=torch.float64)
    E, F = m(b)
    E1, F1 = m(batch(a1, el))
    E2, F2 = m(batch(a2, el))
    assert torch.allclose(E, torch.cat([E1, E2]))
    assert torch.allclose(F, torch.cat([F1, F2]))


def test_sph_harm_orthonormal():
    from photomlip.descriptors import real_sph_harm
    u = torch.randn(400000, 3)
    u = u / u.norm(dim=1, keepdim=True)
    Y = real_sph_harm(4, u)
    G = Y.T @ Y / len(u)  # component normalization: <Y_lm Y_l'm'> over the sphere = delta
    assert torch.allclose(G, torch.eye(G.shape[0]), atol=0.02)
