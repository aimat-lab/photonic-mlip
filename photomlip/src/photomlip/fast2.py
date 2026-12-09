"""Optimized host side of a cosine student on one CPU core: the same math as fast.py, rearranged so that it runs at a
useful fraction of what the core can do. fast.py stays as the reference (and as what the NPU runs used so far).

What changes against fast.py, step by step:
- neighbor list: a Verlet list (cutoff r_cut + skin) rebuilt only when an atom has moved more than skin / 2; the
  pair kernels skip pairs beyond r_cut themselves, so there are no per-step numpy filters. Atoms are sorted by
  element once, so every element's atoms are one contiguous block (no gathers / scatters per step).
- density (per pair): the radial basis, the spherical harmonics and their derivatives are computed once, in the
  forward pass, and kept per pair for the force pass; the accumulation into c is float32 throughout (fast.py mixes a
  float64 basis into a float32 array, which blocks vectorization).
- power spectrum and its backward: blocks of BLK atoms (one SIMD register wide) are transposed into a small
  (L, C, BLK) buffer, so every inner loop runs over the atoms of a block and every per-atom sum stays in a register.
  fast.py loops over 1..9 m values innermost, which never vectorizes.
- network: feature-major (D x n) layout per element, BLAS with preallocated outputs; the descriptor mean is folded
  into a K-vector (mean @ P) instead of subtracting it from all D columns.
- forces: one pass over the pairs with the stored basis; the short-range core is evaluated in the same pass.
The kernels are C (csrc/*.c, compiled on first use with -O3 -march=native -ffast-math, restrict pointers), because
Numba could not be made to vectorize the blocked loops (it cannot rule out aliasing between the arrays); the Numba
versions below are the fallback without a C compiler. Agreement with fast.FastStudent: tests/test_fast2.py.
"""

import math
import os

import numpy as np
from numba import njit

from .fast import _floor, _parity, _radial, _sph, _sph_norm, _sph_rec

# ------------------------------------------------------------------------------------------------- Verlet list


@njit(cache=True)
def _max_disp2(pos, ref):
    m = 0.0
    for a in range(pos.shape[0]):
        dx = pos[a, 0] - ref[a, 0]
        dy = pos[a, 1] - ref[a, 1]
        dz = pos[a, 2] - ref[a, 2]
        d = dx * dx + dy * dy + dz * dz
        if d > m:
            m = d
    return m


class VerletList:
    """Half neighbor list (each pair once) for r_cut + skin from vesin, reused until some atom moved more than
    skin / 2 (positions unwrapped, fixed cell). Pairs beyond r_cut stay in the list; the kernels skip them."""

    def __init__(self, r_cut, skin=1.0):
        from vesin import NeighborList

        self.r_cut, self.skin = float(r_cut), float(skin)
        self.nl = NeighborList(cutoff=self.r_cut + self.skin, full_list=False)
        self.ref = None
        self.cell = None
        self.builds = 0
        self.calls = 0

    def __call__(self, pos, cell, periodic):
        self.calls += 1
        if (self.ref is None or self.ref.shape != pos.shape or not np.array_equal(self.cell, cell)
                or _max_disp2(pos, self.ref) > (0.5 * self.skin) ** 2):
            i, j, S = self.nl.compute(points=pos, box=cell if periodic else np.zeros((3, 3)), periodic=periodic,
                                      quantities="ijS")
            self.i = np.ascontiguousarray(i, dtype=np.int64)
            self.j = np.ascontiguousarray(j, dtype=np.int64)
            self.shift = np.ascontiguousarray(S @ cell if periodic else np.zeros((len(i), 3)))
            self.ref = pos.copy()
            self.cell = cell.copy()
            self.builds += 1
        return self.i, self.j, self.shift


# --------------------------------------------------------------------------------------------------- pair kernels


@njit(cache=True, fastmath=True)
def _pairs_fwd(pos, s, ei, ej, shift, rfl, rc, n_max, l_max, norm, rec, par, c, gC, dgC, YC, dYC, geo):
    """c[i, s_j n, lm] += g_n Y_lm(u), c[j, s_i n, lm] += g_n (-1)^l Y_lm(u) for each pair (i, j) with r < rc, and
    the per-pair cache for the force pass: g, dg/dr (with the floor's chain factor), Y, dY (float32) and
    geo = (valid, r, ux, uy, uz)."""
    L = (l_max + 1) ** 2
    g = np.empty(n_max)
    dg = np.empty(n_max)
    Y = np.empty(L)
    dY = np.empty((3, L))
    A = np.empty(l_max + 1)
    B = np.empty(l_max + 1)
    Q = np.zeros((l_max + 1, l_max + 1))
    dQ = np.zeros((l_max + 1, l_max + 1))
    Yf = np.empty(L, np.float32)
    Ypf = np.empty(L, np.float32)
    rc2 = rc * rc
    for e in range(ei.shape[0]):
        i, j = ei[e], ej[e]
        rx = pos[j, 0] - pos[i, 0] + shift[e, 0]
        ry = pos[j, 1] - pos[i, 1] + shift[e, 1]
        rz = pos[j, 2] - pos[i, 2] + shift[e, 2]
        r2 = rx * rx + ry * ry + rz * rz
        if r2 >= rc2:
            geo[e, 0] = 0.0
            continue
        r = math.sqrt(r2)
        si, sj = s[i], s[j]
        re, dre = _floor(r, rfl[si, sj])
        _radial(re, rc, n_max, g, dg)
        ux, uy, uz = rx / r, ry / r, rz / r
        _sph(ux, uy, uz, l_max, norm, rec, A, B, Q, dQ, Y, dY, True)
        geo[e, 0] = 1.0
        geo[e, 1] = r
        geo[e, 2] = ux
        geo[e, 3] = uy
        geo[e, 4] = uz
        for n in range(n_max):
            gC[e, n] = g[n]
            dgC[e, n] = dg[n] * dre
        for k in range(L):
            Yf[k] = Y[k]
            Ypf[k] = par[k] * Y[k]
            YC[e, k] = Y[k]
            dYC[e, 0, k] = dY[0, k]
            dYC[e, 1, k] = dY[1, k]
            dYC[e, 2, k] = dY[2, k]
        bi = sj * n_max
        bj = si * n_max
        for n in range(n_max):
            gn = np.float32(g[n])
            ci = c[i, bi + n]
            cj = c[j, bj + n]
            for k in range(L):
                ci[k] += gn * Yf[k]
            for k in range(L):
                cj[k] += gn * Ypf[k]


@njit(cache=True, fastmath=True)
def _pairs_bwd(s, ei, ej, geo, gC, dgC, YC, dYC, par, n_max, G, F, core_rc, core_alpha, core_coef):
    """F += -dE/dpos from G = dE/dc with the stored per-pair basis, and the short-range core in the same pass
    (core_rc[si, sj] <= 0: no core for that pair). Returns the core energy."""
    L = YC.shape[1]
    h = np.empty(L, np.float32)
    hp = np.empty(L, np.float32)
    Ec = 0.0
    for e in range(ei.shape[0]):
        if geo[e, 0] == 0.0:
            continue
        i, j = ei[e], ej[e]
        si, sj = s[i], s[j]
        r, ux, uy, uz = geo[e, 1], geo[e, 2], geo[e, 3], geo[e, 4]
        bi = sj * n_max
        bj = si * n_max
        for k in range(L):
            h[k] = 0.0
            hp[k] = 0.0
        for n in range(n_max):
            gn = gC[e, n]
            dgn = dgC[e, n]
            Gi = G[i, bi + n]
            Gj = G[j, bj + n]
            for k in range(L):
                w = Gi[k] + par[k] * Gj[k]
                h[k] += w * gn
                hp[k] += w * dgn
        rad = np.float32(0.0)
        gx = np.float32(0.0)
        gy = np.float32(0.0)
        gz = np.float32(0.0)
        for k in range(L):
            rad += hp[k] * YC[e, k]
            gx += h[k] * dYC[e, 0, k]
            gy += h[k] * dYC[e, 1, k]
            gz += h[k] * dYC[e, 2, k]
        ug = ux * gx + uy * gy + uz * gz
        dx = rad * ux + (gx - ux * ug) / r
        dy = rad * uy + (gy - uy * ug) / r
        dz = rad * uz + (gz - uz * ug) / r
        rcc = core_rc[si, sj]
        if rcc > 0.0 and r < rcc:
            u = 1.0 - r / rcc
            a, b = min(si, sj), max(si, sj)
            V = 0.0
            dVdu = 0.0
            for q in range(core_alpha.shape[0]):
                t = core_coef[a, b, q] * math.exp(core_alpha[q] * u)
                V += t * u ** 3
                dVdu += t * (core_alpha[q] * u ** 3 + 3.0 * u ** 2)
            Ec += V
            dEdr = dVdu * (-1.0 / rcc)  # -dE/dpos_i = +dE/dr u, as for the descriptor part
            dx += dEdr * ux
            dy += dEdr * uy
            dz += dEdr * uz
        F[i, 0] += dx
        F[i, 1] += dy
        F[i, 2] += dz
        F[j, 0] -= dx
        F[j, 1] -= dy
        F[j, 2] -= dz
    return Ec


# ------------------------------------------------------------------------------------------ power spectrum, blocked


@njit(cache=True, fastmath=True)
def _power_fwd(c, a0, a1, l_max, xT, cb, acc):
    """xT[:, a - a0] = descriptor of atom a (column order of fast._power) for a0 <= a < a1. cb: (L, C, B) and
    acc: (B,) float32 scratch; the inner loops run over the B atoms of a block."""
    C, L = c.shape[1], c.shape[2]
    Bm = cb.shape[2]
    for b0 in range(a0, a1, Bm):
        nb = min(Bm, a1 - b0)
        o = b0 - a0
        for t in range(nb):
            for ch in range(C):
                for k in range(L):
                    cb[k, ch, t] = c[b0 + t, ch, k]
        for ch in range(C):
            for t in range(nb):
                xT[ch, o + t] = cb[0, ch, t]
        col = C
        for l in range(l_max + 1):
            inv = np.float32(1.0 / (2 * l + 1))
            k0, k1 = l * l, (l + 1) * (l + 1)
            for ch in range(C):
                for d in range(ch, C):
                    for t in range(nb):
                        acc[t] = 0.0
                    for k in range(k0, k1):
                        x1 = cb[k, ch]
                        x2 = cb[k, d]
                        for t in range(nb):
                            acc[t] += x1[t] * x2[t]
                    row = xT[col]
                    for t in range(nb):
                        row[o + t] = acc[t] * inv
                    col += 1


@njit(cache=True, fastmath=True)
def _power_bwd(c, gxT, a0, a1, l_max, G, cb, Gb, w):
    """G[a] = dE/dc[a] for a0 <= a < a1 from gxT[:, a - a0] = dE/dx[a] (overwrites G[a]). cb, Gb: (L, C, B), w: (B,)
    float32 scratch."""
    C, L = c.shape[1], c.shape[2]
    Bm = cb.shape[2]
    for b0 in range(a0, a1, Bm):
        nb = min(Bm, a1 - b0)
        o = b0 - a0
        for t in range(nb):
            for ch in range(C):
                for k in range(L):
                    cb[k, ch, t] = c[b0 + t, ch, k]
        for k in range(L):
            for ch in range(C):
                for t in range(nb):
                    Gb[k, ch, t] = 0.0
        for ch in range(C):
            src = gxT[ch]
            dst = Gb[0, ch]
            for t in range(nb):
                dst[t] += src[o + t]
        col = C
        for l in range(l_max + 1):
            inv = np.float32(1.0 / (2 * l + 1))
            k0, k1 = l * l, (l + 1) * (l + 1)
            for ch in range(C):
                for d in range(ch, C):
                    src = gxT[col]
                    col += 1
                    if d == ch:
                        two = np.float32(2.0) * inv
                        for t in range(nb):
                            w[t] = src[o + t] * two
                        for k in range(k0, k1):
                            g1 = Gb[k, ch]
                            x1 = cb[k, ch]
                            for t in range(nb):
                                g1[t] += w[t] * x1[t]
                    else:
                        for t in range(nb):
                            w[t] = src[o + t] * inv
                        for k in range(k0, k1):
                            g1 = Gb[k, ch]
                            g2 = Gb[k, d]
                            x1 = cb[k, ch]
                            x2 = cb[k, d]
                            for t in range(nb):
                                g1[t] += w[t] * x2[t]
                                g2[t] += w[t] * x1[t]
        for t in range(nb):
            for ch in range(C):
                for k in range(L):
                    G[b0 + t, ch, k] = Gb[k, ch, t]


# ------------------------------------------------------------------------------------------------ C kernels


def _cpu_tag():
    import platform

    name = platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return name


def load_clib(blk=None, vector_width=None):
    """Compile csrc/power.c and csrc/pairs.c (once per source, block width and CPU model) and load them with ctypes.
    blk: atoms per block (default 8). Returns (lib, blk) or (None, blk) without a compiler."""
    import ctypes
    import hashlib
    import pathlib
    import subprocess

    flags = open("/proc/cpuinfo").read() if pathlib.Path("/proc/cpuinfo").exists() else ""
    avx512 = " avx512f" in flags
    # 8 atoms per block and 256-bit vectors: as fast as or faster than 16 / 512 on the Xeon 8368 (AVX-512) too
    blk = blk or int(os.environ.get("PHOTOMLIP_BLK", 8))
    vw = vector_width or int(os.environ.get("PHOTOMLIP_VW", 256))
    src = pathlib.Path(__file__).parent / "csrc"
    files = [src / "power.c", src / "pairs.c"]
    opts = ["-O3", "-march=native", "-ffast-math", "-fopenmp-simd", "-fPIC", "-shared", f"-DBLK={blk}",
            f"-mprefer-vector-width={vw}"]
    key = hashlib.sha1(b"".join(f.read_bytes() for f in files) + " ".join(opts).encode() + _cpu_tag().encode())
    cache = pathlib.Path(os.environ.get("PHOTOMLIP_CACHE", pathlib.Path.home() / ".cache" / "photomlip"))
    so = cache / f"libhost_{key.hexdigest()[:16]}.so"
    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run(["gcc", *opts, "-o", str(tmp), *map(str, files), "-lm"], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            return None, blk
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    P, I, L64, D = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_double
    lib.power_fwd.argtypes = [P, I, I, I, I, P, I, P]
    lib.power_fwd.restype = None
    lib.power_bwd.argtypes = [P, I, I, I, I, P, I, P, P, P]
    lib.power_bwd.restype = None
    lib.power_bwd2.argtypes = [P, I, I, I, I, P, I, P, P, P]
    lib.power_bwd2.restype = None
    lib.pairs_fwd.argtypes = [P, P, P, P, P, L64, P, I, D, I, I, P, P, P, P, P, P, P, P, P]
    lib.pairs_fwd.restype = None
    lib.pairs_fwd_v.argtypes = lib.pairs_fwd.argtypes
    lib.pairs_fwd_v.restype = None
    lib.pairs_bwd.argtypes = [P, P, P, L64, P, P, P, P, P, P, I, I, I, P, P, P, P, I, P]
    lib.pairs_bwd.restype = D
    lib.pairs_fwd2.argtypes = [P, P, P, P, P, L64, P, I, D, I, I, P, P, P, P, P, P, P]
    lib.pairs_fwd2.restype = L64
    lib.pairs_bwd2.argtypes = [P, L64, P, P, P, P, I, D, I, I, P, P, P, P, P, P, P, I, P]
    lib.pairs_bwd2.restype = D
    lib.max_disp2.argtypes = [P, P, L64]
    lib.max_disp2.restype = D
    return lib, blk


# ------------------------------------------------------------------------------------------------ user-facing class


def _ptr(a):
    return a.ctypes.data


class Fast2Student:
    """All-digital energies and forces of a cos student (models.Potential), optimized for one CPU core: the CPU
    reference of the break-even model. Same model and math as fast.FastStudent. skin > 0: Verlet list (skin = 0:
    rebuilt every call). backend: "c" (default; falls back to "numba" without a C compiler) or "numba".
    `timers`: if a dict, per-part times (s) are added to it. descriptor_only: only the descriptor, its Jacobian and
    the core are used (Fast2Descriptor, the host side of the engine), so any network kind is accepted."""

    def __init__(self, model, skin=1.0, backend="c", blk=None, descriptor_only=False):
        if (model.hparams["kind"] != "cos" or (model.hparams.get("net_kw") or {}).get("lin")) and not descriptor_only:
            raise ValueError("Fast2Student supports cos students without the linear readout")
        d = model.descriptor
        self.elements = list(model.elements)
        self.n_species, self.n_max, self.l_max, self.r_cut = d.n_species, d.n_max, d.l_max, float(d.r_cut)
        self.C = self.n_species * self.n_max
        self.L = (self.l_max + 1) ** 2
        self.dim = d.dim
        self.norm, self.rec, self.par = _sph_norm(self.l_max), _sph_rec(self.l_max), _parity(self.l_max)
        self.par32 = self.par.astype(np.float32)
        S = self.n_species
        self.rfl = np.ascontiguousarray(model.core.r_c.detach().double().numpy() if model.core is not None
                                        else np.zeros((S, S)))
        if model.core is not None:
            self.core = tuple(np.ascontiguousarray(a) for a in (
                model.core.r_c.detach().double().numpy(), model.core.alpha.detach().double().numpy(),
                np.log1p(np.exp(model.core.raw.detach().double().numpy()))))
        else:
            self.core = (np.zeros((S, S)), np.zeros(1), np.zeros((S, S, 1)))
        self.lib = None
        if backend == "c":
            self.lib, blk = load_clib(blk)
        self.backend = "c" if self.lib is not None else "numba"
        if self.lib is not None:
            self._pairs = os.environ.get("PHOTOMLIP_PAIRS", "2")  # "2": no basis cache (default); "v", "s": cached
            self._pfwd = self.lib.pairs_fwd_v if self._pairs == "v" else self.lib.pairs_fwd
            pb = os.environ.get("PHOTOMLIP_PBWD")  # "1" / "2": power_bwd form; unset: the faster on this CPU,
            self._pbwd = None if pb is None else int(pb)  # timed on the first step
        self.block = blk or 16
        self.vl = VerletList(self.r_cut, skin) if skin > 0 else None
        self.skin = skin
        self.e_ref = model.e_ref.detach().double().numpy()
        self.nets = []
        for pre, net in zip(model.precond, model.nets):
            P = pre.P.detach().numpy().astype(np.float32)
            W = net.W.detach().numpy().astype(np.float32)
            mean = pre.mean.detach().numpy().astype(np.float32)
            self.nets.append(dict(PT=np.ascontiguousarray(P.T), P=np.ascontiguousarray(P), W=np.ascontiguousarray(W),
                                  WT=np.ascontiguousarray(W.T), mP=(mean @ P).astype(np.float32)[:, None],
                                  b=net.b.detach().numpy().astype(np.float32)[:, None],
                                  a=net.a.detach().numpy().astype(np.float32),
                                  am=(-net.a.detach().numpy().astype(np.float32))[:, None],
                                  e0=float(net.e0.detach())))
        self.numbers = None
        self.timers = None

    def _setup(self, numbers):
        s = np.array([self.elements.index(z) for z in numbers], dtype=np.int64)
        self.perm = np.argsort(s, kind="stable")
        self.inv = np.argsort(self.perm)
        self.s = np.ascontiguousarray(s[self.perm])
        self.numbers = np.array(numbers)
        N, B = len(s), self.block
        self.blocks = []
        for k in range(self.n_species):
            idx = np.flatnonzero(self.s == k)
            if len(idx):
                self.blocks.append((k, int(idx[0]), int(idx[-1]) + 1))
        self.c = np.zeros((N + B, self.C, self.L), np.float32)  # B zero atoms of padding for the blocked kernels
        self.G = np.zeros_like(self.c)
        self.cb = np.zeros((self.L, self.C, B), np.float32)
        self.Gb = np.zeros_like(self.cb)
        self.Sw = np.zeros((self.l_max + 1) * self.C * self.C * B, np.float32)
        self.acc = np.zeros(B, np.float32)
        self.wv = np.zeros(B, np.float32)
        self.buf = {}
        for k, a0, a1 in self.blocks:
            n = a1 - a0
            npad = -(-n // B) * B
            p = self.nets[k]
            K, h = p["W"].shape[1], p["W"].shape[0]
            xT = np.zeros((self.dim, npad), np.float32)
            gxT = np.zeros((self.dim, npad), np.float32)
            self.buf[k] = dict(xT=xT, xTv=xT[:, :n], xtT=np.zeros((K, n), np.float32),
                               zT=np.zeros((h, n), np.float32), cz=np.zeros((h, n), np.float32),
                               sz=np.zeros((h, n), np.float32), uT=np.zeros((K, n), np.float32),
                               gxT=gxT, gxTv=gxT[:, :n])
        self.F = np.zeros((N, 3))
        self.E_cap = 0

    def _pair_cache(self, E):
        if E > self.E_cap:
            cap = int(E * 1.3) + 16
            self.gC = np.zeros((cap, self.n_max), np.float32)
            self.dgC = np.zeros((cap, self.n_max), np.float32)
            self.YC = np.zeros((cap, self.L), np.float32)
            self.dYC = np.zeros((cap, 3, self.L), np.float32)
            self.geo = np.zeros((cap, 5), np.float64)
            self.vi = np.zeros(cap, np.int64)
            self.vj = np.zeros(cap, np.int64)
            self.vgeo = np.zeros((cap, 4), np.float64)
            self.E_cap = cap

    def _neighbors(self, pos, cell, periodic):
        if self.vl is not None:
            return self.vl(pos, cell, periodic)
        from vesin import NeighborList

        ii, jj, S = NeighborList(cutoff=self.r_cut, full_list=False).compute(
            points=pos, box=cell if periodic else np.zeros((3, 3)), periodic=periodic, quantities="ijS")
        shift = np.ascontiguousarray(S @ cell if periodic else np.zeros((len(ii), 3)))
        return ii.astype(np.int64), jj.astype(np.int64), shift

    def energy_forces(self, positions, cell, pbc):
        """Energy and forces (original atom order) for positions (N, 3); call _setup(numbers) first."""
        import time

        tm = self.timers
        lib = self.lib
        t0 = time.perf_counter()
        pos = np.ascontiguousarray(positions[self.perm], dtype=np.float64)
        cell = np.asarray(cell, dtype=np.float64)
        i, j, shift = self._neighbors(pos, cell, bool(np.any(pbc)))
        E_pairs = len(i)
        self._pair_cache(E_pairs)
        t1 = time.perf_counter()
        self.c.fill(0.0)
        if lib is not None and self._pairs == "2":
            self.nvalid = lib.pairs_fwd2(_ptr(pos), _ptr(self.s), _ptr(i), _ptr(j), _ptr(shift), E_pairs, _ptr(self.rfl),
                                         self.n_species, self.r_cut, self.n_max, self.l_max, _ptr(self.norm),
                                         _ptr(self.rec), _ptr(self.par32), _ptr(self.c), _ptr(self.vi), _ptr(self.vj),
                                         _ptr(self.vgeo))
        elif lib is not None:
            self._pfwd(_ptr(pos), _ptr(self.s), _ptr(i), _ptr(j), _ptr(shift), E_pairs, _ptr(self.rfl),
                          self.n_species, self.r_cut, self.n_max, self.l_max, _ptr(self.norm), _ptr(self.rec),
                          _ptr(self.par32), _ptr(self.c), _ptr(self.gC), _ptr(self.dgC), _ptr(self.YC),
                          _ptr(self.dYC), _ptr(self.geo))
        else:
            _pairs_fwd(pos, self.s, i, j, shift, self.rfl, self.r_cut, self.n_max, self.l_max, self.norm, self.rec,
                       self.par, self.c, self.gC, self.dgC, self.YC, self.dYC, self.geo)
        t2 = time.perf_counter()
        E = float(self.e_ref[self.s].sum())
        tp = tn = tb = 0.0
        for k, a0, a1 in self.blocks:
            p, bf = self.nets[k], self.buf[k]
            ta = time.perf_counter()
            if lib is not None:
                lib.power_fwd(_ptr(self.c), self.C, self.l_max, a0, a1, _ptr(bf["xT"]), bf["xT"].shape[1],
                              _ptr(self.cb))
            else:
                _power_fwd(self.c, a0, a1, self.l_max, bf["xT"], self.cb, self.acc)
            tb_ = time.perf_counter()
            np.matmul(p["PT"], bf["xTv"], out=bf["xtT"])
            bf["xtT"] -= p["mP"]
            np.matmul(p["W"], bf["xtT"], out=bf["zT"])
            bf["zT"] += p["b"]
            np.cos(bf["zT"], out=bf["cz"])
            E += float(p["a"] @ bf["cz"].sum(axis=1)) + p["e0"] * (a1 - a0)
            np.sin(bf["zT"], out=bf["sz"])
            bf["sz"] *= p["am"]
            np.matmul(p["WT"], bf["sz"], out=bf["uT"])
            np.matmul(p["P"], bf["uT"], out=bf["gxTv"])
            tc_ = time.perf_counter()
            tp += tb_ - ta
            tn += tc_ - tb_
        td_ = time.perf_counter()
        if lib is not None and self._pbwd is None:
            best = {}
            for form in (1, 2):
                self._pbwd = form
                best[form] = min(self._timed(self._power_backward) for _ in range(5))
            self._pbwd = min(best, key=best.get)
        self._power_backward()
        t3 = time.perf_counter()
        tb = t3 - td_
        F = self.F
        F.fill(0.0)
        if lib is not None and self._pairs == "2":
            rc_, al_, co_ = self.core
            Ec = lib.pairs_bwd2(_ptr(self.s), self.nvalid, _ptr(self.vi), _ptr(self.vj), _ptr(self.vgeo), _ptr(self.rfl),
                                self.n_species, self.r_cut, self.n_max, self.l_max, _ptr(self.norm), _ptr(self.rec),
                                _ptr(self.par32), _ptr(self.G), _ptr(F), _ptr(rc_), _ptr(al_), len(al_), _ptr(co_))
        elif lib is not None:
            rc_, al_, co_ = self.core
            Ec = lib.pairs_bwd(_ptr(self.s), _ptr(i), _ptr(j), E_pairs, _ptr(self.geo), _ptr(self.gC), _ptr(self.dgC),
                               _ptr(self.YC), _ptr(self.dYC), _ptr(self.par32), self.n_species, self.n_max, self.L,
                               _ptr(self.G), _ptr(F), _ptr(rc_), _ptr(al_), len(al_), _ptr(co_))
        else:
            Ec = _pairs_bwd(self.s, i, j, self.geo, self.gC, self.dgC, self.YC, self.dYC, self.par32, self.n_max,
                            self.G, F, *self.core)
        out = F[self.inv]
        t4 = time.perf_counter()
        if tm is not None:
            for key, v in (("neighbor list", t1 - t0), ("density", t2 - t1), ("power spectrum", tp),
                           ("network (P, W, cos, sin, W^T, P^T)", tn), ("power spectrum backward", tb),
                           ("density backward + core", t4 - t3), ("total", t4 - t0)):
                tm[key] = tm.get(key, 0.0) + v
        return E + Ec, out

    @staticmethod
    def _timed(fn):
        import time

        t = time.perf_counter()
        fn()
        return time.perf_counter() - t

    def _power_backward(self):
        lib = self.lib
        for k, a0, a1 in self.blocks:
            bf = self.buf[k]
            args = (_ptr(self.c), self.C, self.l_max, a0, a1, _ptr(bf["gxT"]), bf["gxT"].shape[1], _ptr(self.G),
                    _ptr(self.cb))
            if lib is not None:
                (lib.power_bwd2 if self._pbwd == 2 else lib.power_bwd)(*args, _ptr(self.Sw if self._pbwd == 2 else self.Gb))
            else:
                _power_bwd(self.c, bf["gxT"], a0, a1, self.l_max, self.G, self.cb, self.Gb, self.wv)

    def __call__(self, atoms):
        if self.numbers is None or len(self.numbers) != len(atoms) or np.any(self.numbers != atoms.numbers):
            self._setup(atoms.numbers)
        return self.energy_forces(atoms.positions, atoms.cell.array, atoms.pbc)


# ------------------------------------------------------------------------------- host side of the NPU engine (API of fast.py)


@njit(cache=True, fastmath=True)
def _core_compact(s, nvalid, vi, vj, vgeo, rc_mat, alpha, coef, F):
    """models.PairCore over the compact pair list of pairs_fwd2; returns the energy and adds -dE/dpos to F."""
    E = 0.0
    for q in range(nvalid):
        i, j = vi[q], vj[q]
        si, sj = s[i], s[j]
        rc = rc_mat[si, sj]
        r = vgeo[q, 0]
        if rc <= 0.0 or r >= rc:
            continue
        u = 1.0 - r / rc
        a, b = min(si, sj), max(si, sj)
        V = 0.0
        dVdu = 0.0
        for k in range(alpha.shape[0]):
            t = coef[a, b, k] * math.exp(alpha[k] * u)
            V += t * u ** 3
            dVdu += t * (alpha[k] * u ** 3 + 3.0 * u ** 2)
        E += V
        d = dVdu * (-1.0 / rc)
        F[i, 0] += d * vgeo[q, 1]
        F[i, 1] += d * vgeo[q, 2]
        F[i, 2] += d * vgeo[q, 3]
        F[j, 0] -= d * vgeo[q, 1]
        F[j, 1] -= d * vgeo[q, 2]
        F[j, 2] -= d * vgeo[q, 3]
    return E


class Fast2Descriptor:
    """The host side of the NPU engine on the optimized C kernels, with the interface of fast.FastDescriptor:
    forward(atoms, nlist) -> (x, state), forces(state, gx) -> F, core(state) -> (E, F); several configurations can
    be in flight. x, gx and state[1] (species) are in the order of the atoms sorted by element; forces and core
    return the original atom order. nlist: a VerletList per trajectory (new_list()), default: this descriptor's own.
    Raises RuntimeError without a C compiler (the engine then falls back to fast.FastDescriptor)."""

    def __init__(self, model, skin=0.0, blk=None):
        self.st = Fast2Student(model, skin=skin, backend="c", blk=blk, descriptor_only=True)
        if self.st.lib is None:
            raise RuntimeError("fast2: no C compiler, use fast.FastDescriptor")
        st = self.st
        self.lib, self.block, self.skin = st.lib, st.block, skin
        self.elements, self.n_species, self.n_max, self.l_max, self.r_cut = (st.elements, st.n_species, st.n_max,
                                                                             st.l_max, st.r_cut)
        self.C, self.L, self.dim = st.C, st.L, st.dim
        self.nlist = st.vl
        self.no_core = np.zeros_like(st.core[0])
        self._pbwd = None
        self._setups = {}

    def new_list(self):
        return VerletList(self.r_cut, self.skin) if self.skin > 0 else None

    def _setup(self, numbers):
        key = tuple(int(z) for z in numbers)
        if key not in self._setups:
            st = self.st
            st._setup(numbers)
            self._setups[key] = dict(perm=st.perm, inv=st.inv, s=st.s, blocks=st.blocks,
                                     xT={k: b["xT"] for k, b in st.buf.items()},
                                     gxT={k: b["gxT"] for k, b in st.buf.items()})
        return self._setups[key]

    def forward(self, atoms, nlist=None):
        su = self._setup(atoms.numbers)
        st, lib = self.st, self.lib
        pos = np.ascontiguousarray(atoms.positions[su["perm"]], dtype=np.float64)
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        periodic = bool(np.any(atoms.pbc))
        vl = nlist or self.nlist
        if vl is not None:
            i, j, shift = vl(pos, cell, periodic)
        else:
            i, j, shift = st._neighbors(pos, cell, periodic)
        N, E = len(pos), len(i)
        c = np.zeros((N + self.block, self.C, self.L), np.float32)
        vi, vj, vgeo = np.empty(E, np.int64), np.empty(E, np.int64), np.empty((E, 4))
        nvalid = lib.pairs_fwd2(_ptr(pos), _ptr(su["s"]), _ptr(i), _ptr(j), _ptr(shift), E, _ptr(st.rfl),
                                self.n_species, self.r_cut, self.n_max, self.l_max, _ptr(st.norm), _ptr(st.rec),
                                _ptr(st.par32), _ptr(c), _ptr(vi), _ptr(vj), _ptr(vgeo))
        x = np.empty((N, self.dim), np.float32)
        for k, a0, a1 in su["blocks"]:
            xT = su["xT"][k]
            lib.power_fwd(_ptr(c), self.C, self.l_max, a0, a1, _ptr(xT), xT.shape[1], _ptr(st.cb))
            x[a0:a1] = xT[:, :a1 - a0].T
        return x, (pos, su["s"], nvalid, vi, vj, vgeo, c, su)

    def _power_backward(self, c, gx, su, G):
        st, lib = self.st, self.lib
        for k, a0, a1 in su["blocks"]:
            gxT = su["gxT"][k]
            gxT[:, :a1 - a0] = gx[a0:a1].T
            args = (_ptr(c), self.C, self.l_max, a0, a1, _ptr(gxT), gxT.shape[1], _ptr(G), _ptr(st.cb))
            (lib.power_bwd2 if self._pbwd == 2 else lib.power_bwd)(*args, _ptr(st.Sw if self._pbwd == 2 else st.Gb))

    def forces(self, state, gx):
        pos, s, nvalid, vi, vj, vgeo, c, su = state
        st = self.st
        G = np.zeros_like(c)
        if self._pbwd is None:
            best = {}
            for form in (1, 2):
                self._pbwd = form
                best[form] = min(st._timed(lambda: self._power_backward(c, gx, su, G)) for _ in range(5))
            self._pbwd = min(best, key=best.get)
        self._power_backward(c, gx, su, G)
        F = np.zeros((len(pos), 3))
        rc_, al_, co_ = st.core
        self.lib.pairs_bwd2(_ptr(s), nvalid, _ptr(vi), _ptr(vj), _ptr(vgeo), _ptr(st.rfl), self.n_species,
                            self.r_cut, self.n_max, self.l_max, _ptr(st.norm), _ptr(st.rec), _ptr(st.par32),
                            _ptr(G), _ptr(F), _ptr(self.no_core), _ptr(al_), len(al_), _ptr(co_))
        return F[su["inv"]]

    def core(self, state):
        pos, s, nvalid, vi, vj, vgeo, c, su = state
        F = np.zeros((len(pos), 3))
        E = _core_compact(s, nvalid, vi, vj, vgeo, *self.st.core, F)
        return E, F[su["inv"]]


try:
    from ase.calculators.calculator import Calculator, all_changes

    class Fast2Calculator(Calculator):
        """ASE calculator on Fast2Student (the optimized digital reference)."""

        implemented_properties = ["energy", "forces"]

        def __init__(self, model, skin=1.0, **kwargs):
            super().__init__(**kwargs)
            self.student = Fast2Student(model, skin)

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            E, F = self.student(self.atoms)
            self.results = {"energy": E, "forces": F}
except ImportError:  # pragma: no cover
    pass
