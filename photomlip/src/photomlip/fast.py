"""Fast inference for cosine students without torch: the host side of an MD step ("the rest") as compiled kernels.

The torch path (descriptors.PowerSpectrum + autograd) is general and needed for training, but at inference it spends
most of its time in per-operation overhead and in an (edges x n_max x L) intermediate. Here, with the same math:
- neighbor list: vesin (C++), optionally with a Verlet skin (rebuilt only when an atom moved more than skin / 2);
- descriptor: one pass over the edges accumulating c[i, s, n, lm] (Numba), then the power spectrum per atom;
- descriptor Jacobian: given dE/dx, dE/dc per atom, then one pass over the edges with analytic derivatives of the
  radial functions and of the real spherical harmonics, giving forces directly (no autograd);
- short-range core and the network (cos kind) in Numba / float32 BLAS.
`FastStudent` is the all-digital reference (energies and forces of a models.Potential); `FastDescriptor` is what the
NPU engine uses on the host. Agreement with the torch path is checked in tests/test_fast.py.
"""

import math

import numpy as np
from numba import njit

# ---------------------------------------------------------------------------------------------------- neighbor list


class NeighborCache:
    """Half neighbor list (each pair once, r_vec = pos[j] - pos[i] + shift) within r_cut, from vesin. With skin > 0
    the list is built for r_cut + skin and reused until some atom moved more than skin / 2 (MD positions unwrapped)."""

    def __init__(self, r_cut, skin=0.0):
        from vesin import NeighborList

        self.r_cut, self.skin = float(r_cut), float(skin)
        self.nl = NeighborList(cutoff=self.r_cut + self.skin, full_list=False)
        self.ref = None
        self.builds = 0

    def __call__(self, pos, cell, pbc):
        pos = np.ascontiguousarray(pos, dtype=np.float64)
        cell = np.asarray(cell, dtype=np.float64)
        periodic = bool(np.any(pbc))
        if (self.ref is None or self.skin == 0.0 or self.ref[0].shape != pos.shape
                or not np.array_equal(self.ref[1], cell)
                or np.max(np.sum((pos - self.ref[0]) ** 2, axis=1)) > (0.5 * self.skin) ** 2):
            i, j, S = self.nl.compute(points=pos, box=cell if periodic else np.zeros((3, 3)), periodic=periodic,
                                      quantities="ijS")
            shift = (S @ cell) if periodic else np.zeros((len(i), 3))
            self.ref = (pos.copy(), cell.copy(), i.astype(np.int64), j.astype(np.int64), shift)
            self.builds += 1
        _, _, i, j, shift = self.ref
        if self.skin == 0.0:
            return i, j, shift
        d = pos[j] - pos[i] + shift
        keep = np.einsum("ij,ij->i", d, d) < self.r_cut**2
        return i[keep], j[keep], shift[keep]


# ------------------------------------------------------------------------------------------ radial and angular basis


@njit(cache=True, fastmath=True)
def _radial(re, rc, n_max, g, dg):
    """g_n(r) = sin(n pi r / rc) / r * fc(r), fc = (cos(pi r / rc) + 1) / 2, and dg_n / dr; sin(n t) and cos(n t)
    by the angle-addition recurrence from one sin and one cos."""
    w = math.pi / rc
    s1 = math.sin(w * re)
    c1 = math.cos(w * re)
    fc = 0.5 * (c1 + 1.0)
    dfc = -0.5 * w * s1
    inv = 1.0 / re
    s, c = s1, c1
    for n in range(n_max):
        k = (n + 1) * w
        g[n] = s * inv * fc
        dg[n] = (k * c * inv - s * inv * inv) * fc + s * inv * dfc
        s, c = s * c1 + c * s1, c * c1 - s * s1


@njit(cache=True, fastmath=True)
def _sph(x, y, z, l_max, norm, rec, A, B, Q, dQ, Y, dY, grad):  # dY: (3, L)
    """Real spherical harmonics as in descriptors.real_sph_harm (order l, m = -l..l), and if grad their partial
    derivatives with respect to x, y, z taken as independent variables (projected onto the sphere by the caller)."""
    A[0] = 1.0
    B[0] = 0.0
    for m in range(1, l_max + 1):
        A[m] = A[m - 1] * x - B[m - 1] * y
        B[m] = A[m - 1] * y + B[m - 1] * x
    for m in range(l_max + 1):
        Q[m, m] = rec[m, m, 0]  # (2m - 1)!!
        dQ[m, m] = 0.0
        if m + 1 <= l_max:
            Q[m + 1, m] = (2 * m + 1) * z * Q[m, m]
            dQ[m + 1, m] = (2 * m + 1) * Q[m, m]
        for l in range(m + 2, l_max + 1):
            ca, cb = rec[l, m, 0], rec[l, m, 1]  # (2l - 1) / (l - m), (l + m - 1) / (l - m)
            Q[l, m] = ca * z * Q[l - 1, m] - cb * Q[l - 2, m]
            dQ[l, m] = ca * (Q[l - 1, m] + z * dQ[l - 1, m]) - cb * dQ[l - 2, m]
    k = 0
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            q = norm[k] * Q[l, am]
            if m >= 0:
                Y[k] = q * A[am]
                if grad:
                    if am > 0:
                        dY[0, k] = q * am * A[am - 1]
                        dY[1, k] = -q * am * B[am - 1]
                    else:
                        dY[0, k] = 0.0
                        dY[1, k] = 0.0
                    dY[2, k] = norm[k] * dQ[l, am] * A[am]
            else:
                Y[k] = q * B[am]
                if grad:
                    dY[0, k] = q * am * B[am - 1]
                    dY[1, k] = q * am * A[am - 1]
                    dY[2, k] = norm[k] * dQ[l, am] * B[am]
            k += 1


def _sph_norm(l_max):
    out = []
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            out.append(math.sqrt((2 * l + 1) * math.factorial(l - am) / math.factorial(l + am)) * (math.sqrt(2) if m else 1.0))
    return np.array(out)


def _sph_rec(l_max):
    """[l, m, 0] = (2l - 1) / (l - m) and [l, m, 1] = (l + m - 1) / (l - m) for l >= m + 2; [m, m, 0] = (2m - 1)!!."""
    rec = np.zeros((l_max + 1, l_max + 1, 2))
    for m in range(l_max + 1):
        rec[m, m, 0] = float(math.prod(range(1, 2 * m, 2)))
        for l in range(m + 2, l_max + 1):
            rec[l, m] = (2 * l - 1) / (l - m), (l + m - 1) / (l - m)
    return rec


@njit(cache=True, fastmath=True)
def _floor(r, f):
    """Smooth max(r, f) of descriptors.PowerSpectrum (width 0.05 A) and its derivative; f <= 0: no floor."""
    if f <= 0.0:
        return r, 1.0
    t = (r - f) / 0.05
    if t > 30.0:
        return f + 0.05 * t, 1.0
    e = math.exp(t)
    return f + 0.05 * math.log1p(e), e / (1.0 + e)


# ------------------------------------------------------------------------------------------------ power spectrum


@njit(cache=True, fastmath=True)
def _density(pos, s_idx, ei, ej, shift, floor, n_max, l_max, rc, norm, rec, c):
    """c[i, s_j n, lm] += g_n(r) Y_lm(u) and c[j, s_i n, lm] += g_n(r) (-1)^l Y_lm(u) for each pair (i, j) once."""
    L = (l_max + 1) ** 2
    g = np.empty(n_max)
    dg = np.empty(n_max)
    Y = np.empty(L)
    Ym = np.empty(L)
    dY = np.empty((3, L))
    A = np.empty(l_max + 1)
    B = np.empty(l_max + 1)
    Q = np.zeros((l_max + 1, l_max + 1))
    dQ = np.zeros((l_max + 1, l_max + 1))
    par = _parity(l_max)
    for e in range(ei.shape[0]):
        i, j = ei[e], ej[e]
        rx = pos[j, 0] - pos[i, 0] + shift[e, 0]
        ry = pos[j, 1] - pos[i, 1] + shift[e, 1]
        rz = pos[j, 2] - pos[i, 2] + shift[e, 2]
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        re, _ = _floor(r, floor[e])
        _radial(re, rc, n_max, g, dg)
        _sph(rx / r, ry / r, rz / r, l_max, norm, rec, A, B, Q, dQ, Y, dY, False)
        for k in range(L):
            Ym[k] = par[k] * Y[k]
        chj = s_idx[j] * n_max
        chi = s_idx[i] * n_max
        for n in range(n_max):
            gn = g[n]
            for k in range(L):
                c[i, chj + n, k] += gn * Y[k]
            for k in range(L):
                c[j, chi + n, k] += gn * Ym[k]


@njit(cache=True)
def _parity(l_max):
    out = np.empty((l_max + 1) ** 2)
    for l in range(l_max + 1):
        for k in range(l * l, (l + 1) * (l + 1)):
            out[k] = -1.0 if l % 2 else 1.0
    return out


@njit(cache=True, fastmath=True)
def _power(c, l_max, x):
    N, n_chan = c.shape[0], c.shape[1]
    for a in range(N):
        col = 0
        for ch in range(n_chan):
            x[a, col] = c[a, ch, 0]
            col += 1
        for l in range(l_max + 1):
            inv = 1.0 / (2 * l + 1)
            for ch in range(n_chan):
                for d in range(ch, n_chan):
                    s = 0.0
                    for k in range(l * l, (l + 1) * (l + 1)):
                        s += c[a, ch, k] * c[a, d, k]
                    x[a, col] = s * inv
                    col += 1


@njit(cache=True, fastmath=True)
def _power_back(c, gx, l_max, G):
    N, n_chan = c.shape[0], c.shape[1]
    for a in range(N):
        col = 0
        for ch in range(n_chan):
            G[a, ch, 0] += gx[a, col]
            col += 1
        for l in range(l_max + 1):
            inv = 1.0 / (2 * l + 1)
            for ch in range(n_chan):
                for d in range(ch, n_chan):
                    w = gx[a, col] * inv
                    col += 1
                    for k in range(l * l, (l + 1) * (l + 1)):
                        G[a, ch, k] += w * c[a, d, k]
                        G[a, d, k] += w * c[a, ch, k]


@njit(cache=True, fastmath=True)
def _density_back(pos, s_idx, ei, ej, shift, floor, n_max, l_max, rc, norm, rec, G, F):
    """F += -dE/dpos given G = dE/dc, one evaluation per pair: the pair enters c[i] with Y(u) and c[j] with
    (-1)^l Y(u), so its weights are W[n, lm] = G[i, s_j n, lm] + (-1)^l G[j, s_i n, lm]."""
    L = (l_max + 1) ** 2
    g = np.empty(n_max)
    dg = np.empty(n_max)
    Y = np.empty(L)
    dY = np.empty((3, L))
    h = np.empty(L)
    hp = np.empty(L)
    A = np.empty(l_max + 1)
    B = np.empty(l_max + 1)
    Q = np.zeros((l_max + 1, l_max + 1))
    dQ = np.zeros((l_max + 1, l_max + 1))
    par = _parity(l_max)
    for e in range(ei.shape[0]):
        i, j = ei[e], ej[e]
        rx = pos[j, 0] - pos[i, 0] + shift[e, 0]
        ry = pos[j, 1] - pos[i, 1] + shift[e, 1]
        rz = pos[j, 2] - pos[i, 2] + shift[e, 2]
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        ux, uy, uz = rx / r, ry / r, rz / r
        re, dre = _floor(r, floor[e])
        _radial(re, rc, n_max, g, dg)
        _sph(ux, uy, uz, l_max, norm, rec, A, B, Q, dQ, Y, dY, True)
        chj = s_idx[j] * n_max
        chi = s_idx[i] * n_max
        for k in range(L):
            h[k] = 0.0
            hp[k] = 0.0
        for n in range(n_max):
            gn, dgn = g[n], dg[n]
            for k in range(L):
                w = G[i, chj + n, k] + par[k] * G[j, chi + n, k]
                h[k] += w * gn
                hp[k] += w * dgn
        rad = 0.0
        gx_ = 0.0
        gy_ = 0.0
        gz_ = 0.0
        for k in range(L):
            rad += hp[k] * Y[k]
            gx_ += h[k] * dY[0, k]
            gy_ += h[k] * dY[1, k]
            gz_ += h[k] * dY[2, k]
        rad *= dre
        ug = ux * gx_ + uy * gy_ + uz * gz_
        dx = rad * ux + (gx_ - ux * ug) / r
        dy = rad * uy + (gy_ - uy * ug) / r
        dz = rad * uz + (gz_ - uz * ug) / r
        # E depends on r_vec = pos_j - pos_i: -dE/dpos_i = +dE/dr_vec, -dE/dpos_j = -dE/dr_vec
        F[i, 0] += dx
        F[i, 1] += dy
        F[i, 2] += dz
        F[j, 0] -= dx
        F[j, 1] -= dy
        F[j, 2] -= dz


@njit(cache=True, fastmath=True)
def _core(pos, s_idx, ei, ej, shift, rc_mat, alpha, coef, F):
    """models.PairCore on the half list: V(r) per pair; returns the energy and adds -dE/dpos to F."""
    E = 0.0
    for e in range(ei.shape[0]):
        i, j = ei[e], ej[e]
        si, sj = s_idx[i], s_idx[j]
        rc = rc_mat[si, sj]
        if rc <= 0.0:
            continue
        rx = pos[j, 0] - pos[i, 0] + shift[e, 0]
        ry = pos[j, 1] - pos[i, 1] + shift[e, 1]
        rz = pos[j, 2] - pos[i, 2] + shift[e, 2]
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        if r >= rc:
            continue
        u = 1.0 - r / rc
        a, b = min(si, sj), max(si, sj)
        V = 0.0
        dVdu = 0.0
        for k in range(alpha.shape[0]):
            t = coef[a, b, k] * math.exp(alpha[k] * u)
            V += t * u**3
            dVdu += t * (alpha[k] * u**3 + 3.0 * u**2)
        E += V
        d = dVdu * (-1.0 / rc) / r  # dE/dr / r, times the vector components below
        F[i, 0] += d * rx
        F[i, 1] += d * ry
        F[i, 2] += d * rz
        F[j, 0] -= d * rx
        F[j, 1] -= d * ry
        F[j, 2] -= d * rz
    return E


# ---------------------------------------------------------------------------------------------- user-facing classes


class FastDescriptor:
    """The descriptor of a models.Potential (with its core's distance floor), its Jacobian and the core, without torch.
    forward() returns the descriptors and a state; forces() and core() take that state, so several configurations can
    be in flight at once (batched NPU calls). Density coefficients in float32 (as the torch students) by default."""

    def __init__(self, model, skin=0.0, ctype=np.float32):
        d = model.descriptor
        self.elements = list(model.elements)
        self.n_species, self.n_max, self.l_max, self.r_cut = d.n_species, d.n_max, d.l_max, d.r_cut
        self.dim = d.dim
        self.norm = _sph_norm(self.l_max)
        self.rec = _sph_rec(self.l_max)
        self.r_floor = model.core.r_c.detach().double().numpy() if model.core is not None else None
        self.nlist = NeighborCache(self.r_cut, skin)
        self.ctype = ctype
        self.core_params = None
        if model.core is not None:
            self.core_params = (model.core.r_c.detach().double().numpy(), model.core.alpha.detach().double().numpy(),
                                np.log1p(np.exp(model.core.raw.detach().double().numpy())))  # c = softplus(raw)

    def new_list(self):
        """A neighbor list of its own, for one more trajectory in batched calls."""
        return NeighborCache(self.r_cut, self.nlist.skin)

    def forward(self, atoms, nlist=None):
        """Descriptors (N, dim) of an ASE Atoms and the state the Jacobian needs. nlist: a NeighborCache of its own
        (one per trajectory when several are batched); default: this descriptor's."""
        pos = np.ascontiguousarray(atoms.positions, dtype=np.float64)
        s = np.array([self.elements.index(z) for z in atoms.numbers], dtype=np.int64)
        i, j, shift = (nlist or self.nlist)(pos, atoms.cell.array, atoms.pbc)
        floor = self.r_floor[s[i], s[j]] if self.r_floor is not None else np.zeros(len(i))
        c = np.zeros((len(pos), self.n_species * self.n_max, (self.l_max + 1) ** 2), dtype=self.ctype)
        _density(pos, s, i, j, shift, floor, self.n_max, self.l_max, self.r_cut, self.norm, self.rec, c)
        x = np.empty((len(pos), self.dim), dtype=self.ctype)
        _power(c, self.l_max, x)
        return x, (pos, s, i, j, shift, floor, c)

    def forces(self, state, gx):
        """-dE/dpos (N, 3) for dE/dx = gx (N, dim)."""
        pos, s, i, j, shift, floor, c = state
        G = np.zeros_like(c)
        _power_back(c, np.ascontiguousarray(gx, dtype=c.dtype), self.l_max, G)
        F = np.zeros((len(pos), 3))
        _density_back(pos, s, i, j, shift, floor, self.n_max, self.l_max, self.r_cut, self.norm, self.rec, G, F)
        return F

    def core(self, state):
        """Energy of the short-range core and its forces (0 and zeros without a core)."""
        pos, s, i, j, shift, _, _ = state
        F = np.zeros((len(pos), 3))
        if self.core_params is None:
            return 0.0, F
        return _core(pos, s, i, j, shift, *self.core_params, F), F


class FastStudent:
    """All-digital energies and forces of a cos student (models.Potential) without torch: the CPU reference.
    float32 BLAS for the preconditioner and the network, Numba for the rest."""

    def __init__(self, model, skin=0.0):
        if model.hparams["kind"] != "cos" or (model.hparams.get("net_kw") or {}).get("lin"):
            raise ValueError("FastStudent supports cos students")
        self.model = model
        self.desc = FastDescriptor(model, skin)
        self.e_ref = model.e_ref.detach().double().numpy()
        self.nets = []
        for pre, net in zip(model.precond, model.nets):
            self.nets.append(dict(mean=pre.mean.detach().numpy().astype(np.float32),
                                  P=np.ascontiguousarray(pre.P.detach().numpy().astype(np.float32)),
                                  W=np.ascontiguousarray(net.W.detach().numpy().astype(np.float32)),
                                  b=net.b.detach().numpy().astype(np.float32),
                                  a=net.a.detach().numpy().astype(np.float32), e0=float(net.e0.detach())))

    def __call__(self, atoms):
        x, state = self.desc.forward(atoms)
        s = state[1]
        gx = np.zeros_like(x)
        E = float(self.e_ref[s].sum())
        for k, p in enumerate(self.nets):
            sel = np.flatnonzero(s == k)
            if not len(sel):
                continue
            xt = (x[sel] - p["mean"]) @ p["P"]
            z = xt @ p["W"].T + p["b"]
            E += float((np.cos(z) @ p["a"]).sum()) + p["e0"] * len(sel)
            g = -p["a"] * np.sin(z)
            gx[sel] = (g @ p["W"]) @ p["P"].T
        F = self.desc.forces(state, gx)
        Ec, Fc = self.desc.core(state)
        return E + Ec, F + Fc


try:
    from ase.calculators.calculator import Calculator, all_changes

    class FastCalculator(Calculator):
        """ASE calculator on FastStudent (digital reference, no torch)."""

        implemented_properties = ["energy", "forces"]

        def __init__(self, model, skin=0.0, **kwargs):
            super().__init__(**kwargs)
            self.student = FastStudent(model, skin)

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            E, F = self.student(self.atoms)
            self.results = {"energy": E, "forces": F}
except ImportError:  # pragma: no cover
    pass
