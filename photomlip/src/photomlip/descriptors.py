"""Smooth invariant atomic descriptors: a species-resolved, SOAP-like power spectrum in torch.

For atom i with neighbours j within r_cut, the neighbour density is expanded in channels c = (neighbour species s,
radial index n) and real spherical harmonics Y_lm:

    c_i[c, lm] = sum_j [s_j = s] g_n(r_ij) Y_lm(r_ij / |r_ij|),      g_n(r) = sin(n pi r / r_cut) / r * f_cut(r)

The descriptor is [c_i[c, 00] (two-body terms), p_i[c, c', l] for c <= c'] with p_i[c, c', l] = sum_m c_i[c, lm]
c_i[c', lm] / (2l + 1), which is rotation invariant (the SOAP power spectrum). Everything is differentiable with
respect to the positions, so forces follow from autograd through the descriptor (host side on the NPU).
"""

import math

import numpy as np
import torch
from ase.neighborlist import neighbor_list


class PowerSpectrum(torch.nn.Module):
    def __init__(self, species, r_cut, n_max=8, l_max=6):
        super().__init__()
        self.species = list(species)  # atomic numbers of the neighbour species channels
        self.r_cut, self.n_max, self.l_max = float(r_cut), int(n_max), int(l_max)
        self.n_species = len(self.species)
        self.n_chan = self.n_species * self.n_max
        iu = torch.triu_indices(self.n_chan, self.n_chan)
        self.register_buffer("iu0", iu[0], persistent=False)
        self.register_buffer("iu1", iu[1], persistent=False)
        self.register_buffer("n", torch.arange(1, self.n_max + 1, dtype=torch.get_default_dtype()), persistent=False)

    @property
    def dim(self):
        return self.n_chan + (self.l_max + 1) * self.n_chan * (self.n_chan + 1) // 2

    def config(self):
        return dict(species=self.species, r_cut=self.r_cut, n_max=self.n_max, l_max=self.l_max)

    def forward(self, pos, s_idx, i, j, shift, r_floor=None):
        """pos (N, 3); s_idx (N,) species index of each atom in self.species; edges i -> j with Cartesian shift
        vectors (E, 3) for periodic images. Returns (N, dim).
        r_floor (E,), optional: the radial functions see a smooth max(r, r_floor) (width 0.05 A; 0 = no floor), so a
        pair closer than its floor looks as if it were at the floor. Without it, the 1/r radial basis puts such pairs
        far outside the thermal descriptor distribution (whitened norms up to ~170 vs < 50), where a cosine network
        oscillates; the wall below the floor is then left to models.PairCore."""
        r_vec = pos[j] - pos[i] + shift
        r = torch.linalg.norm(r_vec, dim=1)
        u = r_vec / r[:, None]
        if r_floor is not None:
            r = torch.where(r_floor > 0, r_floor + 0.05 * torch.nn.functional.softplus((r - r_floor) / 0.05), r)
        fc = 0.5 * (torch.cos(math.pi * r / self.r_cut) + 1.0)
        g = torch.sin(self.n[None, :] * (math.pi / self.r_cut) * r[:, None]) / r[:, None] * fc[:, None]  # (E, n)
        Y = real_sph_harm(self.l_max, u)
        edge = g[:, :, None] * Y[:, None, :]  # (E, n, L)
        N, L = pos.shape[0], Y.shape[1]
        c = torch.zeros(N * self.n_species, self.n_max, L, dtype=pos.dtype, device=pos.device)
        c = c.index_add(0, i * self.n_species + s_idx[j], edge).reshape(N, self.n_chan, L)
        out = [c[:, :, 0]]
        for l in range(self.l_max + 1):
            cl = c[:, :, l * l:(l + 1) * (l + 1)]
            p = torch.einsum("acm,adm->acd", cl, cl) / (2 * l + 1)
            out.append(p[:, self.iu0, self.iu1])
        return torch.cat(out, dim=1)


def real_sph_harm(l_max, u):
    """Real spherical harmonics of unit vectors u (E, 3) for l = 0..l_max, ordered by l and then m = -l..l, with
    sum_m Y_lm^2 = 2l + 1. Uses Y_lm ~ Q_l^|m|(z) * Re/Im((x + iy)^|m|), with Q_l^m = P_l^m / sin^m(theta)
    a polynomial in z, so there is no division by sin(theta)."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    # A_m = Re (x+iy)^m, B_m = Im (x+iy)^m
    A, B = [torch.ones_like(x)], [torch.zeros_like(x)]
    for m in range(1, l_max + 1):
        A.append(A[-1] * x - B[-1] * y)
        B.append(A[-2] * y + B[-1] * x)
    Q = {}
    for m in range(l_max + 1):
        Q[(m, m)] = torch.full_like(z, float(math.prod(range(1, 2 * m, 2))))  # (2m-1)!!
        if m + 1 <= l_max:
            Q[(m + 1, m)] = (2 * m + 1) * z * Q[(m, m)]
        for l in range(m + 2, l_max + 1):
            Q[(l, m)] = ((2 * l - 1) * z * Q[(l - 1, m)] - (l + m - 1) * Q[(l - 2, m)]) / (l - m)
    out = []
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            N = math.sqrt((2 * l + 1) * math.factorial(l - am) / math.factorial(l + am)) * (math.sqrt(2) if m else 1.0)
            out.append(N * Q[(l, am)] * (A[am] if m >= 0 else B[am]))
    return torch.stack(out, dim=1)


def neighbors(atoms, r_cut):
    """Edges i -> j within r_cut and their Cartesian shift vectors (numpy), for periodic or open systems."""
    i, j, S = neighbor_list("ijS", atoms, r_cut)
    shift = S @ np.asarray(atoms.cell) if atoms.pbc.any() else np.zeros((len(i), 3))
    return i, j, shift
