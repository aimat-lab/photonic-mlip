"""Student potentials: E = sum_i [e_ref(Z_i) + net_Z(P_Z(x_i))] with a power-spectrum descriptor x_i, a fixed linear
preconditioner P_Z per element, and a per-element network net_Z.

Networks (all map the preconditioned descriptor to an atomic energy):
- cos:   a . cos(W x + b) + e0. The photonic-native model: one matmul, the cosine, one readout.
- cosR:  the same with W and b frozen at their random initialization (random Fourier features, trained readout).
- cos2L: a . cos(W2 cos(W1 x + b1) + b2) + e0. Options (net_kw): h2, the second width; sigma_w2, the scale of W2
         (small: layer 2 starts nearly linear in the first cosines, i.e. close to a one-layer net); skip, an
         extra readout of the first cosines, a1 . cos(W1 x + b1), so that with a1 = a = 0 at the start the
         two-layer net contains the one-layer one.
- mlp:   a SiLU MLP baseline on the same descriptor.
cos and cos2L take lin (net_kw): an extra linear readout c . x of the preconditioned descriptor (K MACs on the host).

The preconditioner standardizes the descriptor, projects it on its K leading principal components, rescales them to
(nearly) unit variance and applies a fixed random rotation. That makes the inputs dense and Gaussian-like, which is
what the analog matmul handles best (outliers and sparse inputs raise its error). It is a fixed affine map, so on the
NPU it folds into the first weight matrix.

Optional short-range core (PairCore): a learned repulsive pair term that acts only below a per-pair radius r_c, set
to the shortest distance in the thermal training data, so it is exactly zero on thermal configurations. It carries
the steep repulsive wall (fitted to teacher-labelled short-range frames), which a smooth descriptor + cosine network
fits poorly and at the cost of thermal accuracy. With the core, the descriptor sees every pair at no less than r_c
(PowerSpectrum r_floor), so the network stays within its thermal input range and the wall is the core's alone. It
runs on the host from the descriptor's neighbor list.
"""

import math

import numpy as np
import torch
from torch import nn

from .descriptors import PowerSpectrum


class Preconditioner(nn.Module):
    def __init__(self, d_in, K):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("P", torch.zeros(d_in, K))

    @torch.no_grad()
    def fit(self, X, eps=0.01, seed=0, power=1.0, standardize=True):
        """X (n, d_in) descriptors of one element. eps regularizes the whitening: components with variance below
        eps * mean variance are scaled up less, so near-degenerate directions are not blown up to unit variance.
        power < 1: partial whitening, component variances ~ lam^(1 - power) (0: plain PCA), rescaled to a mean of 1,
        so the leading directions stay stronger than the weak, noise-like ones. standardize=False: PCA of the centred
        raw descriptor (per-feature standardization blows nearly constant features up to unit variance). A number q
        for standardize divides each feature by std^q (partial standardization; True = 1, False = 0)."""
        X = X.double()
        mean, std = X.mean(0), X.std(0).clamp_min(1e-8)
        std = std ** float(standardize)
        Z = (X - mean) / std
        lam, V = torch.linalg.eigh(Z.T @ Z / len(Z))
        lam, V = lam.flip(0)[: self.P.shape[1]], V.flip(1)[:, : self.P.shape[1]]
        scale = (lam.clamp_min(0) + eps * lam.mean()) ** (-power / 2)
        if power != 1.0:
            scale = scale / (lam.clamp_min(0) * scale**2).mean().sqrt()
        g = torch.Generator().manual_seed(seed)
        Q, _ = torch.linalg.qr(torch.randn(len(lam), len(lam), generator=g, dtype=torch.float64))
        self.mean.copy_(mean)
        self.P.copy_((V * scale[None, :] / std[:, None]) @ Q)
        return float(lam.sum() / torch.trace(Z.T @ Z / len(Z)))  # fraction of the (standardized) variance kept

    def forward(self, x):
        return (x - self.mean) @ self.P


class CosNet(nn.Module):
    def __init__(self, K, h, sigma_w=1.0, layers=1, h2=None, train_hidden=True, sigma_w2=None, skip=False, lin=False):
        super().__init__()
        self.c = nn.Parameter(torch.zeros(K)) if lin else None
        self.W = nn.Parameter(torch.randn(h, K) * sigma_w / math.sqrt(K), requires_grad=train_hidden)
        self.b = nn.Parameter(torch.rand(h) * 2 * math.pi, requires_grad=train_hidden)
        self.W2 = self.b2 = self.a1 = None
        if layers == 2:
            h2 = h2 or h
            s2 = sigma_w if sigma_w2 is None else sigma_w2  # cos(W x + b) has variance 1/2, so W2's phases have std s2
            self.W2 = nn.Parameter(torch.randn(h2, h) * s2 / math.sqrt(h / 2))
            self.b2 = nn.Parameter(torch.rand(h2) * 2 * math.pi)
            if skip:
                self.a1 = nn.Parameter(torch.zeros(h))
        self.a = nn.Parameter(torch.zeros(h2 if layers == 2 else h))
        self.e0 = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        y = torch.cos(x @ self.W.T + self.b)
        if self.W2 is None:
            out = y @ self.a + self.e0
        else:
            out = torch.cos(y @ self.W2.T + self.b2) @ self.a + self.e0
            out = out if self.a1 is None else out + y @ self.a1
        return out if self.c is None else out + x @ self.c


class MLP(nn.Module):
    def __init__(self, K, h, depth=2):
        super().__init__()
        dims = [K] + [h] * depth
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_net(kind, K, h, sigma_w=1.0, net_kw=None):
    if kind == "cos":
        return CosNet(K, h, sigma_w, **(net_kw or {}))
    if kind == "cosR":
        return CosNet(K, h, sigma_w, train_hidden=False)
    if kind == "cos2L":
        return CosNet(K, h, sigma_w, layers=2, **(net_kw or {}))
    if kind == "mlp":
        return MLP(K, h)
    raise ValueError(kind)


class PairCore(nn.Module):
    """V_AB(r) = sum_k c_k exp(alpha_k u) u^3 with u = 1 - r / r_c(A, B), for r < r_c. All c_k >= 0, so V is positive
    and decreasing (purely repulsive) and vanishes at r_c with two continuous derivatives. r_c = 0 means no core.
    The largest alpha bounds how steeply V can grow below the fitted range: alpha 16 at r_c ~ 1 A is e-fold per 0.06 A,
    far steeper than a real wall (MATPES C-C: ~e-fold per 0.2 A), and in carbon melt MD such a wall gave forces large
    enough to blow up the 1 fs integration."""

    def __init__(self, n_el, alphas=(2.0, 4.0, 8.0, 16.0)):
        super().__init__()
        self.register_buffer("r_c", torch.zeros(n_el, n_el))
        self.register_buffer("alpha", torch.tensor(alphas))
        self.raw = nn.Parameter(torch.full((n_el, n_el, len(alphas)), -6.0))  # c = softplus(raw) ~ 2.5 meV at start

    def forward(self, pos, s_idx, i, j, shift):
        """Pair energy per atom (half of each pair to each partner; the edge list holds both directions)."""
        si, sj = s_idx[i], s_idx[j]
        rc = self.r_c[si, sj]
        with torch.no_grad():
            m = (rc > 0) & ((pos[j] - pos[i] + shift).norm(dim=1) < rc)
        e = torch.zeros(len(pos), dtype=pos.dtype, device=pos.device)
        if not m.any():
            return e
        i, si, sj, rc = i[m], si[m], sj[m], rc[m]
        r = (pos[j[m]] - pos[i] + shift[m]).norm(dim=1)
        u = 1 - r / rc
        c = nn.functional.softplus(self.raw[torch.minimum(si, sj), torch.maximum(si, sj)])
        V = (c * torch.exp(self.alpha * u[:, None])).sum(1) * u**3
        return e.index_add(0, i, 0.5 * V)


class Potential(nn.Module):
    def __init__(self, descriptor: PowerSpectrum, elements, K, kind, h, sigma_w=1.0, core=False,
                 core_alphas=(2.0, 4.0, 8.0, 16.0), net_kw=None):
        super().__init__()
        self.descriptor = descriptor
        self.elements = list(elements)  # atomic numbers, same order as the descriptor species
        self.hparams = dict(descriptor=descriptor.config(), elements=self.elements, K=K, kind=kind, h=h, sigma_w=sigma_w,
                            core=core, core_alphas=list(map(float, core_alphas)))
        if net_kw:
            self.hparams["net_kw"] = dict(net_kw)
        self.precond = nn.ModuleList(Preconditioner(descriptor.dim, K) for _ in self.elements)
        self.nets = nn.ModuleList(make_net(kind, K, h, sigma_w, net_kw) for _ in self.elements)
        self.core = PairCore(len(self.elements), tuple(core_alphas)) if core else None
        self.register_buffer("e_ref", torch.zeros(len(self.elements), dtype=torch.float64))

    def descriptors(self, b):
        floor = None if self.core is None else self.core.r_c[b["s_idx"][b["i"]], b["s_idx"][b["j"]]]
        return self.descriptor(b["pos"], b["s_idx"], b["i"], b["j"], b["shift"], floor)

    def atomic_energies(self, b, x=None):
        """Residual atomic energies (without e_ref), float32."""
        x = self.descriptors(b) if x is None else x
        e = torch.zeros(len(x), dtype=x.dtype, device=x.device)
        for k, (pre, net) in enumerate(zip(self.precond, self.nets)):
            m = b["s_idx"] == k
            if m.any():
                e = e.index_put((m.nonzero().squeeze(1),), net(pre(x[m])))
        if self.core is not None:
            e = e + self.core(b["pos"], b["s_idx"], b["i"], b["j"], b["shift"])
        return e

    def forward(self, b, forces=True, create_graph=False):
        """Returns residual energies per configuration (E - sum e_ref) and forces."""
        pos = b["pos"]
        if forces and not pos.requires_grad:
            pos.requires_grad_(True)
        e = self.atomic_energies(b)
        E = torch.zeros(b["n_cfg"], dtype=e.dtype, device=e.device).index_add(0, b["cfg"], e)
        if not forces:
            return E, None
        (g,) = torch.autograd.grad(E.sum(), pos, create_graph=create_graph)
        return E, -g

    def e_ref_total(self, b):
        """sum of e_ref per configuration, float64."""
        return torch.zeros(b["n_cfg"], dtype=torch.float64, device=self.e_ref.device).index_add(
            0, b["cfg"], self.e_ref[b["s_idx"]])

    def save(self, path, extra=None):
        sd = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save({"hparams": self.hparams, "state_dict": sd, "extra": extra or {}}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        hp = ck["hparams"]
        m = cls(PowerSpectrum(**hp["descriptor"]), hp["elements"], hp["K"], hp["kind"], hp["h"], hp["sigma_w"],
                hp.get("core", False), hp.get("core_alphas", (2.0, 4.0, 8.0, 16.0)), hp.get("net_kw"))
        m.load_state_dict(ck["state_dict"])
        return m, ck["extra"]


def fit_e_ref(n_per_element, energies):
    """Per-element reference energies by least squares of total energies on composition (min-norm if the
    composition never varies)."""
    A = np.asarray(n_per_element, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(A, np.asarray(energies, dtype=np.float64), rcond=None)
    return coef
