"""Students on a global inverse-distance descriptor: one molecule with a fixed atom order, x = (1/r_ij) over all pairs
i < j (C26H16: 42 atoms, 861 pairs). The molecule's energy is one network output, E = net((x - mean) P) + e_shift,
with the preconditioner P and the networks of photomlip.models (cos, cos2L, mlp); forces F = -dE/dr through the
1/r Jacobian. On the NPU (placement H) one molecule is one row of every dense product, so independent trajectories
(e.g. umbrella windows) share each call; the host keeps the 1/r descriptor, its chain rule and the integrator.
No permutation symmetry: the atom order of the training frames is part of the model (`numbers` is checked).
feat_scale s: the per-feature scale folded into P (train_invr --pc-standardize q: s = std^q, else 1). The engine applies
it on the host, x_s = (x - mean) / s, and puts M = diag(s) P on the backend, so the NPU sees a balanced input vector.
"""

import time

import numpy as np
import torch
from torch import nn

from .models import Preconditioner, make_net


class InvRPotential(nn.Module):
    def __init__(self, numbers, K, kind, h, sigma_w=1.0, net_kw=None):
        super().__init__()
        numbers = [int(z) for z in numbers]
        n = len(numbers)
        I, J = np.triu_indices(n, 1)
        self.hparams = dict(numbers=numbers, K=K, kind=kind, h=h, sigma_w=sigma_w)
        if net_kw:
            self.hparams["net_kw"] = dict(net_kw)
        self.register_buffer("numbers", torch.tensor(numbers))
        self.register_buffer("I", torch.tensor(I))
        self.register_buffer("J", torch.tensor(J))
        self.register_buffer("e_shift", torch.zeros((), dtype=torch.float64))
        self.register_buffer("feat_scale", torch.ones(len(I)))
        self.precond = Preconditioner(len(I), K)
        self.net = make_net(kind, K, h, sigma_w, net_kw)

    @property
    def dim(self):
        return len(self.I)

    def descriptors(self, pos):
        """pos (B, n, 3) -> 1/r_ij (B, n_pairs)."""
        return (pos[:, self.I] - pos[:, self.J]).norm(dim=-1).reciprocal()

    def forward(self, pos, create_graph=False):
        """Energies without e_shift (B,) and forces (B, n, 3) of positions (B, n, 3), in the parameters' dtype."""
        pos = pos.detach().to(self.e_shift.device, torch.get_default_dtype()).requires_grad_(True)
        E = self.net(self.precond(self.descriptors(pos)))
        (g,) = torch.autograd.grad(E.sum(), pos, create_graph=create_graph)
        return E, -g

    def check(self, numbers):
        if list(map(int, numbers)) != self.hparams["numbers"]:
            raise ValueError("atom order differs from the model's")

    def save(self, path, extra=None):
        sd = {k: v.cpu() for k, v in self.state_dict().items()}
        torch.save({"hparams": self.hparams, "state_dict": sd, "extra": extra or {}}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        hp = ck["hparams"]
        m = cls(hp["numbers"], hp["K"], hp["kind"], hp["h"], hp["sigma_w"], hp.get("net_kw"))
        ck["state_dict"].setdefault("feat_scale", torch.ones(m.dim))  # models from before 2026-11-08 evening
        m.load_state_dict(ck["state_dict"])
        return m, ck["extra"]


def n_mac(model):
    """Dense multiply-accumulates per molecule and force evaluation (forward and backward products)."""
    hp, D = model.hparams, model.dim
    K, h = hp["K"], hp["h"]
    mac = 2 * (D * K + K * h)
    if hp["kind"] == "cos2L":
        mac += 2 * h * ((hp.get("net_kw") or {}).get("h2") or h)
    return mac


try:
    import numba

    @numba.njit(fastmath=True, cache=True)
    def _invr(pos, I, J, out):
        for b in range(pos.shape[0]):
            for p in range(I.size):
                dx = pos[b, I[p], 0] - pos[b, J[p], 0]
                dy = pos[b, I[p], 1] - pos[b, J[p], 1]
                dz = pos[b, I[p], 2] - pos[b, J[p], 2]
                out[b, p] = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)

    @numba.njit(fastmath=True, cache=True)
    def _chain(pos, d, g, I, J, F):
        """F_i = -dE/dr_i from g = dE/d(1/r): d(1/r_ij)/dr_i = -(r_i - r_j) / r_ij^3."""
        F[:] = 0.0
        for b in range(pos.shape[0]):
            for p in range(I.size):
                c = g[b, p] * d[b, p] ** 3
                for x in range(3):
                    t = c * (pos[b, I[p], x] - pos[b, J[p], x])
                    F[b, I[p], x] += t
                    F[b, J[p], x] -= t
except ImportError:  # numpy fallback
    def _invr(pos, I, J, out):
        out[:] = 1.0 / np.linalg.norm(pos[:, I] - pos[:, J], axis=-1)

    def _chain(pos, d, g, I, J, F):
        t = (g * d**3)[..., None] * (pos[:, I] - pos[:, J])
        F[:] = 0.0
        for b in range(len(pos)):
            np.add.at(F[b], I, t[b])
            np.subtract.at(F[b], J, t[b])


def _fwht(a):
    """Unnormalized fast Walsh-Hadamard transform along the last axis (length a power of 2), Sylvester order."""
    a = np.array(a, dtype=np.float64)
    B, n = a.shape
    h = 1
    while h < n:
        a = a.reshape(B, n // (2 * h), 2, h)
        a = np.stack([a[:, :, 0] + a[:, :, 1], a[:, :, 0] - a[:, :, 1]], axis=2).reshape(B, n)
        h *= 2
    return a


def _rotate(x, n, sign):
    """x (rows, d) -> x R with R = diag(sign) H / sqrt(n), x zero-padded to n columns."""
    xp = np.zeros((len(x), n))
    xp[:, :x.shape[1]] = x
    return _fwht(xp * sign) / np.sqrt(n)


class InvREngine:
    """Energies and forces of a cosine 1/r student with every dense product on `backend` (photomlip.engine backends:
    the NPU, its CPU stand-ins, or inject:<mode>:<level>), placement H as in breakeven.py: x~ = linear(x_s, M^T) with
    x_s = (x - mean) / s on the host and M = diag(s) P,
    z = linear(x~, W) [, z2 = linear(cos z, W2)], and back: [linear(., W2^T),] linear(., W^T), linear(., P). The cosines,
    sines and elementwise products stay on the host (path A), as do the 1/r descriptor and its chain rule (numba).
    lin_gain: correction of the backend's common linear gain (None, a value, or "auto"; see photomlip.engine).
    proj="host": P and P^T exact on the host instead; "fwd": P on the backend, P^T exact on the host (the backward
    projection dominates the NPU's force error: its 861 outputs dE/d(1/r) get errors of uniform size, which the chain
    rule weights by 1/r^2). One molecule is one row: batch() takes many configurations (e.g. umbrella windows) per call.
    avg: average products over M backend calls, "name:mode:M[,name:mode:M]" with name in P, W, W2, W2t, Wt, Pt and mode
    "repeat" (the same call M times: averages the noise) or "perm" (M calls with the summation order and the output
    order randomly permuted, undone on the host: the NPU's systematic error depends on the input order, so this also
    averages the systematic part as far as it decorrelates). Costs M times the calls and MACs of that product.
    rot: products (comma list of the names above) whose inputs are rotated by a random-sign Hadamard transform, x R with
    R = D H / sqrt(n) (zero-padded to a power of 2), and their weights by the same R (uploaded once), so x R (w R)^T is
    the same product. The NPU's error grows with outliers in the input vector (one large element raises it ~9x,
    the benchmark notes); the rotation spreads them. Host cost n log2 n additions per row.
    pt_near: with proj "backend", the rows of P^T for short pairs (training-mean distance 1 / mean(1/r) < pt_near, in A)
    are computed exactly on the host and only the others on the backend. The chain rule weights an error in dE/d(1/r)
    by 1/r^2, so the short pairs carry most of the backward projection's force error (r < 2.6 A: 140 of 861 pairs,
    92 % of the weight) at a fraction of its MACs. p_near: the same split for the forward projection (the short pairs'
    columns of x_s M on the host): their 1/r features fluctuate most, so they set the input norm the NPU's error scales
    with."""

    def __init__(self, model, backend, max_rows=4096, proj="backend", lin_gain=None, avg=None, rot=None, pt_near=None,
                 p_near=None):
        kind = model.hparams["kind"]
        if kind not in ("cos", "cos2L"):
            raise ValueError(f"only cosine students run on the NPU, not {kind!r}")
        if proj not in ("host", "backend", "fwd"):
            raise ValueError(proj)
        self.model, self.be, self.max_rows, self.proj = model.eval(), backend, max_rows, proj
        self.two = kind == "cos2L"
        self.I, self.J = model.I.numpy().astype(np.int64), model.J.numpy().astype(np.int64)
        self.e_shift = float(model.e_shift)
        net, pre = model.net, model.precond
        d = lambda t: t.detach().double().numpy()
        W, P = d(net.W), d(pre.P)
        self.mean, self.P, self.s = d(pre.mean), P, d(model.feat_scale)
        self.W, self.Wt = backend.upload(W), backend.upload(np.ascontiguousarray(W.T))
        host = dict(W=W, Wt=W.T)  # host copies of the backend matrices (out, in), for avg "perm"
        mats = [(W, self.W)]  # (host matrix, uploaded matrix), for lin_gain "auto"
        self.p_near = None
        if proj in ("backend", "fwd"):
            M = self.s[:, None] * P
            Mf = M
            if p_near:
                near = 1.0 / np.maximum(self.mean, 1e-12) < float(p_near)
                self.p_near, self.p_far = np.flatnonzero(near), np.flatnonzero(~near)
                self.Mf_near = np.ascontiguousarray(M[self.p_near])
                Mf = M[self.p_far]
            self.Pf = backend.upload(np.ascontiguousarray(Mf.T))
            host["P"] = Mf.T
            mats.append((Mf.T, self.Pf))
        self.near = None
        if proj == "backend":
            if pt_near:
                near = 1.0 / np.maximum(self.mean, 1e-12) < float(pt_near)
                self.near, self.far = np.flatnonzero(near), np.flatnonzero(~near)
                self.M_near = np.ascontiguousarray(M[self.near])
                M = M[self.far]
            self.Pb = backend.upload(np.ascontiguousarray(M))
            host["Pt"] = M
        self.b, self.a, self.e0 = d(net.b), d(net.a), float(net.e0.detach())
        if self.two:
            W2 = d(net.W2)
            self.W2, self.W2t = backend.upload(W2), backend.upload(np.ascontiguousarray(W2.T))
            host.update(W2=W2, W2t=W2.T)
            self.b2 = d(net.b2)
            self.a1 = None if net.a1 is None else d(net.a1)
            mats.append((W2, self.W2))
        from .engine import resolve_gain

        self.lin_gain, self.lin_gain_measured = resolve_gain(lin_gain, backend, mats)
        self.timing = dict(npu=0.0, host=0.0, calls=0)
        self.avg, self.perms, self.rot = {}, {}, {}
        rng = np.random.default_rng(20261113)
        handles = dict(W="W", Wt="Wt", W2="W2", W2t="W2t", P="Pf", Pt="Pb")
        for name in (rot or "").split(","):
            if not name:
                continue
            if name not in host:
                raise ValueError(f"rot {name!r}: no such backend product")
            n_in = host[name].shape[1]
            n = 1 << (n_in - 1).bit_length()
            sign = rng.choice([-1.0, 1.0], n)
            self.rot[name] = (n, sign)
            host[name] = _rotate(np.asarray(host[name], dtype=np.float64), n, sign)
            setattr(self, handles[name], backend.upload(np.ascontiguousarray(host[name])))
        for spec in (avg or "").split(","):
            if not spec:
                continue
            name, mode, m = spec.split(":")
            if name not in host or mode not in ("repeat", "perm") or int(m) < 1:
                raise ValueError(f"avg {spec!r}: no such backend product or mode")
            self.avg[name] = (mode, int(m))
            if mode == "perm":  # copy 0 in the original order, the others permuted in inputs and outputs
                w = np.asarray(host[name], dtype=np.float64)
                self.perms[name] = []
                for k in range(int(m)):
                    pi = np.arange(w.shape[1]) if k == 0 else rng.permutation(w.shape[1])
                    sg = np.arange(w.shape[0]) if k == 0 else rng.permutation(w.shape[0])
                    self.perms[name].append((pi, sg, backend.upload(np.ascontiguousarray(w[sg][:, pi]))))

    def _lin(self, name, x, w):
        """One backend product (name as in avg), rotated and averaged as requested."""
        if name in self.rot:
            x = _rotate(x, *self.rot[name]).astype(np.float32)
        mode, m = self.avg.get(name, (None, 1))
        if m == 1:
            return self._linear(x, w)
        if mode == "repeat":
            return sum(self._linear(x, w) for _ in range(m)) / m
        y = 0.0
        for pi, sg, h in self.perms[name]:
            yp = self._linear(np.ascontiguousarray(x[:, pi]), h)
            yk = np.empty_like(yp)
            yk[:, sg] = yp
            y = y + yk
        return y / m

    def _linear(self, x, w):
        out = []
        for s in range(0, len(x), self.max_rows):
            t = time.perf_counter()
            out.append(self.be.linear(x[s:s + self.max_rows], w))
            self.timing["npu"] += time.perf_counter() - t
            self.timing["calls"] += 1
        y = np.concatenate(out)
        return y / (1 + self.lin_gain) if self.lin_gain else y

    def batch(self, pos):
        """pos (B, n, 3) in A -> energies (B,) in eV, forces (B, n, 3) in eV/A."""
        t0, npu0 = time.perf_counter(), self.timing["npu"]
        pos = np.ascontiguousarray(pos, dtype=np.float64)
        x = np.empty((len(pos), len(self.I)))
        _invr(pos, self.I, self.J, x)
        xc = x - self.mean
        if self.proj in ("backend", "fwd") and self.p_near is not None:
            xs = xc / self.s
            xt = (self._lin("P", np.ascontiguousarray(xs[:, self.p_far], dtype=np.float32), self.Pf)
                  + xs[:, self.p_near] @ self.Mf_near).astype(np.float32)
        elif self.proj in ("backend", "fwd"):
            xt = self._lin("P", (xc / self.s).astype(np.float32), self.Pf).astype(np.float32)
        else:
            xt = (xc.astype(np.float32) @ self.P).astype(np.float32)
        z = self._lin("W", xt, self.W) + self.b
        c1, s1 = np.cos(z), np.sin(z)
        if self.two:
            z2 = self._lin("W2", c1.astype(np.float32), self.W2) + self.b2
            e = np.cos(z2) @ self.a + self.e0
            g1 = self._lin("W2t", (-self.a * np.sin(z2)).astype(np.float32), self.W2t)
            if self.a1 is not None:
                e += c1 @ self.a1
                g1 += self.a1
        else:
            e = c1 @ self.a + self.e0
            g1 = self.a
        gt = self._lin("Wt", (-g1 * s1).astype(np.float32), self.Wt)
        if self.proj != "backend":
            gx = gt @ self.P.T
        elif self.near is None:
            gx = self._lin("Pt", gt.astype(np.float32), self.Pb) / self.s
        else:
            gx = np.empty((len(gt), len(self.I)))
            gx[:, self.far] = self._lin("Pt", gt.astype(np.float32), self.Pb)
            gx[:, self.near] = gt @ self.M_near.T
            gx /= self.s
        F = np.empty_like(pos)
        _chain(pos, x, np.ascontiguousarray(gx, dtype=np.float64), self.I, self.J, F)
        self.timing["host"] += time.perf_counter() - t0 - (self.timing["npu"] - npu0)
        return e + self.e_shift, F


try:
    from ase.calculators.calculator import Calculator, all_changes

    class InvRCalculator(Calculator):
        """ASE calculator on an InvREngine (one configuration per call)."""

        implemented_properties = ["energy", "forces"]

        def __init__(self, engine, **kwargs):
            super().__init__(**kwargs)
            self.engine = engine

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            E, F = self.engine.batch(self.atoms.positions[None])
            self.results = {"energy": float(E[0]), "forces": F[0]}
except ImportError:
    pass
