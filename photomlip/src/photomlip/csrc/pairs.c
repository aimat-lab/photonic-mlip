/* Per-pair kernels of the host side (see fast2.py): density coefficients with a per-pair basis cache, and the force
   pass (descriptor Jacobian contracted with dE/dc, plus the short-range core). Same math as fast.py. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define LMAXMAX 8
#define NMAXMAX 16

static inline void radial(double re, double rc, int nmax, double *g, double *dg)
{
    const double w = M_PI / rc, s1 = sin(w * re), c1 = cos(w * re);
    const double fc = 0.5 * (c1 + 1.0), dfc = -0.5 * w * s1, inv = 1.0 / re;
    double s = s1, c = c1;
    for (int n = 0; n < nmax; n++) {
        const double k = (n + 1) * w;
        g[n] = s * inv * fc;
        dg[n] = (k * c * inv - s * inv * inv) * fc + s * inv * dfc;
        const double s2 = s * c1 + c * s1, c2 = c * c1 - s * s1;
        s = s2;
        c = c2;
    }
}

/* real spherical harmonics (order l, m = -l..l) and d/dx, d/dy, d/dz with x, y, z independent, as fast._sph */
static inline void sph(double x, double y, double z, int lmax, const double *norm, const double *rec, double *Y,
                       double *dY /* (3, L) */, int L)
{
    double A[LMAXMAX + 1], B[LMAXMAX + 1], Q[LMAXMAX + 1][LMAXMAX + 1], dQ[LMAXMAX + 1][LMAXMAX + 1];
    A[0] = 1.0;
    B[0] = 0.0;
    for (int m = 1; m <= lmax; m++) {
        A[m] = A[m - 1] * x - B[m - 1] * y;
        B[m] = A[m - 1] * y + B[m - 1] * x;
    }
    for (int m = 0; m <= lmax; m++) {
        Q[m][m] = rec[(m * (lmax + 1) + m) * 2];
        dQ[m][m] = 0.0;
        if (m + 1 <= lmax) {
            Q[m + 1][m] = (2 * m + 1) * z * Q[m][m];
            dQ[m + 1][m] = (2 * m + 1) * Q[m][m];
        }
        for (int l = m + 2; l <= lmax; l++) {
            const double ca = rec[(l * (lmax + 1) + m) * 2], cb = rec[(l * (lmax + 1) + m) * 2 + 1];
            Q[l][m] = ca * z * Q[l - 1][m] - cb * Q[l - 2][m];
            dQ[l][m] = ca * (Q[l - 1][m] + z * dQ[l - 1][m]) - cb * dQ[l - 2][m];
        }
    }
    int k = 0;
    for (int l = 0; l <= lmax; l++)
        for (int m = -l; m <= l; m++, k++) {
            const int am = m < 0 ? -m : m;
            const double q = norm[k] * Q[l][am];
            if (m >= 0) {
                Y[k] = q * A[am];
                dY[k] = am > 0 ? q * am * A[am - 1] : 0.0;
                dY[L + k] = am > 0 ? -q * am * B[am - 1] : 0.0;
                dY[2 * L + k] = norm[k] * dQ[l][am] * A[am];
            } else {
                Y[k] = q * B[am];
                dY[k] = q * am * B[am - 1];
                dY[L + k] = q * am * A[am - 1];
                dY[2 * L + k] = norm[k] * dQ[l][am] * B[am];
            }
        }
}

static inline void floor_r(double r, double f, double *re, double *dre)
{
    if (f <= 0.0) { *re = r; *dre = 1.0; return; }
    const double t = (r - f) / 0.05;
    if (t > 30.0) { *re = f + 0.05 * t; *dre = 1.0; return; }
    const double e = exp(t);
    *re = f + 0.05 * log1p(e);
    *dre = e / (1.0 + e);
}

/* c[i, s_j n, lm] += g_n Y_lm(u), c[j, s_i n, lm] += g_n (-1)^l Y_lm(u); cache g, dg (times the floor's dre), Y,
   dY (float32) and geo = (valid, r, ux, uy, uz) per pair. */
void pairs_fwd(const double *restrict pos, const int64_t *restrict s, const int64_t *restrict ei,
               const int64_t *restrict ej, const double *restrict shift, int64_t E, const double *restrict rfl, int S,
               double rc, int nmax, int lmax, const double *restrict norm, const double *restrict rec,
               const float *restrict par, float *restrict c, float *restrict gC, float *restrict dgC,
               float *restrict YC, float *restrict dYC, double *restrict geo)
{
    const int L = (lmax + 1) * (lmax + 1), C = S * nmax;
    const double rc2 = rc * rc;
    double g[NMAXMAX], dg[NMAXMAX], Y[(LMAXMAX + 1) * (LMAXMAX + 1)], dY[3 * (LMAXMAX + 1) * (LMAXMAX + 1)];
    float Yf[(LMAXMAX + 1) * (LMAXMAX + 1)], Ypf[(LMAXMAX + 1) * (LMAXMAX + 1)];
    for (int64_t e = 0; e < E; e++) {
        const int64_t i = ei[e], j = ej[e];
        const double rx = pos[3 * j] - pos[3 * i] + shift[3 * e], ry = pos[3 * j + 1] - pos[3 * i + 1] + shift[3 * e + 1],
                     rz = pos[3 * j + 2] - pos[3 * i + 2] + shift[3 * e + 2];
        const double r2 = rx * rx + ry * ry + rz * rz;
        if (r2 >= rc2) { geo[5 * e] = 0.0; continue; }
        const double r = sqrt(r2);
        const int64_t si = s[i], sj = s[j];
        double re, dre;
        floor_r(r, rfl[si * S + sj], &re, &dre);
        radial(re, rc, nmax, g, dg);
        const double ux = rx / r, uy = ry / r, uz = rz / r;
        sph(ux, uy, uz, lmax, norm, rec, Y, dY, L);
        double *ge = geo + 5 * e;
        ge[0] = 1.0; ge[1] = r; ge[2] = ux; ge[3] = uy; ge[4] = uz;
        float *gc = gC + e * nmax, *dgc = dgC + e * nmax, *yc = YC + e * L, *dyc = dYC + e * 3 * L;
        for (int n = 0; n < nmax; n++) { gc[n] = (float)g[n]; dgc[n] = (float)(dg[n] * dre); }
        for (int k = 0; k < L; k++) {
            Yf[k] = (float)Y[k];
            Ypf[k] = par[k] * Yf[k];
            yc[k] = Yf[k];
        }
        for (int k = 0; k < 3 * L; k++) dyc[k] = (float)dY[k];
        float *ci = c + ((size_t)i * C + sj * nmax) * L, *cj = c + ((size_t)j * C + si * nmax) * L;
        for (int n = 0; n < nmax; n++) {
            const float gn = gc[n];
            for (int k = 0; k < L; k++) ci[n * L + k] += gn * Yf[k];
            for (int k = 0; k < L; k++) cj[n * L + k] += gn * Ypf[k];
        }
    }
}

/* F += -dE/dpos from G = dE/dc with the cached basis; the short-range core in the same pass. Returns the core energy. */
double pairs_bwd(const int64_t *restrict s, const int64_t *restrict ei, const int64_t *restrict ej, int64_t E,
                 const double *restrict geo, const float *restrict gC, const float *restrict dgC,
                 const float *restrict YC, const float *restrict dYC, const float *restrict par, int S, int nmax, int L,
                 const float *restrict G, double *restrict F, const double *restrict core_rc,
                 const double *restrict core_alpha, int nq, const double *restrict core_coef)
{
    const int C = S * nmax;
    double Ec = 0.0;
    float h[(LMAXMAX + 1) * (LMAXMAX + 1)], hp[(LMAXMAX + 1) * (LMAXMAX + 1)];
    for (int64_t e = 0; e < E; e++) {
        const double *ge = geo + 5 * e;
        if (ge[0] == 0.0) continue;
        const int64_t i = ei[e], j = ej[e], si = s[i], sj = s[j];
        const double r = ge[1], ux = ge[2], uy = ge[3], uz = ge[4];
        const float *gc = gC + e * nmax, *dgc = dgC + e * nmax, *yc = YC + e * L, *dyc = dYC + e * 3 * L;
        const float *Gi = G + ((size_t)i * C + sj * nmax) * L, *Gj = G + ((size_t)j * C + si * nmax) * L;
        for (int k = 0; k < L; k++) { h[k] = 0.0f; hp[k] = 0.0f; }
        for (int n = 0; n < nmax; n++) {
            const float gn = gc[n], dgn = dgc[n];
            for (int k = 0; k < L; k++) {
                const float w = Gi[n * L + k] + par[k] * Gj[n * L + k];
                h[k] += w * gn;
                hp[k] += w * dgn;
            }
        }
        float rad = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
        for (int k = 0; k < L; k++) {
            rad += hp[k] * yc[k];
            gx += h[k] * dyc[k];
            gy += h[k] * dyc[L + k];
            gz += h[k] * dyc[2 * L + k];
        }
        const double ug = ux * gx + uy * gy + uz * gz;
        double dx = rad * ux + (gx - ux * ug) / r, dy = rad * uy + (gy - uy * ug) / r, dz = rad * uz + (gz - uz * ug) / r;
        const double rcc = core_rc[si * S + sj];
        if (rcc > 0.0 && r < rcc) {
            const double u = 1.0 - r / rcc;
            const int64_t a = si < sj ? si : sj, b = si < sj ? sj : si;
            double V = 0.0, dVdu = 0.0;
            for (int q = 0; q < nq; q++) {
                const double t = core_coef[(a * S + b) * nq + q] * exp(core_alpha[q] * u);
                V += t * u * u * u;
                dVdu += t * (core_alpha[q] * u * u * u + 3.0 * u * u);
            }
            Ec += V;
            const double dEdr = dVdu * (-1.0 / rcc);
            dx += dEdr * ux; dy += dEdr * uy; dz += dEdr * uz;
        }
        F[3 * i] += dx; F[3 * i + 1] += dy; F[3 * i + 2] += dz;
        F[3 * j] -= dx; F[3 * j + 1] -= dy; F[3 * j + 2] -= dz;
    }
    return Ec;
}

double max_disp2(const double *restrict pos, const double *restrict ref, int64_t N)
{
    double m = 0.0;
    for (int64_t a = 0; a < 3 * N; a += 3) {
        const double dx = pos[a] - ref[a], dy = pos[a + 1] - ref[a + 1], dz = pos[a + 2] - ref[a + 2];
        const double d = dx * dx + dy * dy + dz * dz;
        if (d > m) m = d;
    }
    return m;
}

/* As pairs_fwd, but the basis (radial functions, spherical harmonics and their derivatives) is computed for VP pairs
   at once with the pair index innermost, so it vectorizes (sin / cos from glibc's libmvec with -fopenmp-simd). */
#ifndef VP
#define VP 8
#endif
void pairs_fwd_v(const double *restrict pos, const int64_t *restrict s, const int64_t *restrict ei,
                 const int64_t *restrict ej, const double *restrict shift, int64_t E, const double *restrict rfl,
                 int S, double rc, int nmax, int lmax, const double *restrict norm, const double *restrict rec,
                 const float *restrict par, float *restrict c, float *restrict gC, float *restrict dgC,
                 float *restrict YC, float *restrict dYC, double *restrict geo)
{
    const int L = (lmax + 1) * (lmax + 1), C = S * nmax;
    const double rc2 = rc * rc, w = M_PI / rc;
    int64_t idx[VP];
    double re[VP], dre[VP], r_[VP], ux[VP], uy[VP], uz[VP], s1[VP], c1[VP];
    double g[NMAXMAX][VP], dg[NMAXMAX][VP];
    double A[LMAXMAX + 1][VP], B[LMAXMAX + 1][VP], Q[LMAXMAX + 1][LMAXMAX + 1][VP], dQ[LMAXMAX + 1][LMAXMAX + 1][VP];
    double Y[(LMAXMAX + 1) * (LMAXMAX + 1)][VP], dY[3][(LMAXMAX + 1) * (LMAXMAX + 1)][VP];
    float gY[NMAXMAX * (LMAXMAX + 1) * (LMAXMAX + 1)], gYp[NMAXMAX * (LMAXMAX + 1) * (LMAXMAX + 1)];
    int nv = 0;
    for (int64_t e = 0; e <= E; e++) {
        if (e < E) {
            const int64_t i = ei[e], j = ej[e];
            const double rx = pos[3 * j] - pos[3 * i] + shift[3 * e],
                         ry = pos[3 * j + 1] - pos[3 * i + 1] + shift[3 * e + 1],
                         rz = pos[3 * j + 2] - pos[3 * i + 2] + shift[3 * e + 2];
            const double r2 = rx * rx + ry * ry + rz * rz;
            if (r2 >= rc2) { geo[5 * e] = 0.0; continue; }
            const double r = sqrt(r2);
            idx[nv] = e;
            r_[nv] = r;
            ux[nv] = rx / r; uy[nv] = ry / r; uz[nv] = rz / r;
            floor_r(r, rfl[s[i] * S + s[j]], &re[nv], &dre[nv]);
            nv++;
            if (nv < VP) continue;
        }
        if (nv == 0) break;
        for (int v = nv; v < VP; v++) { re[v] = re[0]; dre[v] = 1.0; ux[v] = 0.0; uy[v] = 0.0; uz[v] = 1.0; }
        /* radial basis, VP pairs at once */
#pragma omp simd
        for (int v = 0; v < VP; v++) { s1[v] = sin(w * re[v]); c1[v] = cos(w * re[v]); }
        {
            double sv[VP], cv[VP], fc[VP], dfc[VP], inv[VP];
#pragma omp simd
            for (int v = 0; v < VP; v++) {
                fc[v] = 0.5 * (c1[v] + 1.0); dfc[v] = -0.5 * w * s1[v]; inv[v] = 1.0 / re[v];
                sv[v] = s1[v]; cv[v] = c1[v];
            }
            for (int n = 0; n < nmax; n++) {
                const double k = (n + 1) * w;
#pragma omp simd
                for (int v = 0; v < VP; v++) {
                    g[n][v] = sv[v] * inv[v] * fc[v];
                    dg[n][v] = ((k * cv[v] * inv[v] - sv[v] * inv[v] * inv[v]) * fc[v] + sv[v] * inv[v] * dfc[v]) * dre[v];
                    const double s2 = sv[v] * c1[v] + cv[v] * s1[v], c2 = cv[v] * c1[v] - sv[v] * s1[v];
                    sv[v] = s2; cv[v] = c2;
                }
            }
        }
        /* spherical harmonics and their gradients, VP pairs at once */
#pragma omp simd
        for (int v = 0; v < VP; v++) { A[0][v] = 1.0; B[0][v] = 0.0; }
        for (int m = 1; m <= lmax; m++)
#pragma omp simd
            for (int v = 0; v < VP; v++) {
                A[m][v] = A[m - 1][v] * ux[v] - B[m - 1][v] * uy[v];
                B[m][v] = A[m - 1][v] * uy[v] + B[m - 1][v] * ux[v];
            }
        for (int m = 0; m <= lmax; m++) {
            const double qmm = rec[(m * (lmax + 1) + m) * 2];
#pragma omp simd
            for (int v = 0; v < VP; v++) { Q[m][m][v] = qmm; dQ[m][m][v] = 0.0; }
            if (m + 1 <= lmax)
#pragma omp simd
                for (int v = 0; v < VP; v++) {
                    Q[m + 1][m][v] = (2 * m + 1) * uz[v] * qmm;
                    dQ[m + 1][m][v] = (2 * m + 1) * qmm;
                }
            for (int l = m + 2; l <= lmax; l++) {
                const double ca = rec[(l * (lmax + 1) + m) * 2], cb = rec[(l * (lmax + 1) + m) * 2 + 1];
#pragma omp simd
                for (int v = 0; v < VP; v++) {
                    Q[l][m][v] = ca * uz[v] * Q[l - 1][m][v] - cb * Q[l - 2][m][v];
                    dQ[l][m][v] = ca * (Q[l - 1][m][v] + uz[v] * dQ[l - 1][m][v]) - cb * dQ[l - 2][m][v];
                }
            }
        }
        {
            int k = 0;
            for (int l = 0; l <= lmax; l++)
                for (int m = -l; m <= l; m++, k++) {
                    const int am = m < 0 ? -m : m;
                    const double nk = norm[k];
                    if (m >= 0) {
#pragma omp simd
                        for (int v = 0; v < VP; v++) {
                            const double q = nk * Q[l][am][v];
                            Y[k][v] = q * A[am][v];
                            dY[0][k][v] = am > 0 ? q * am * A[am - 1][v] : 0.0;
                            dY[1][k][v] = am > 0 ? -q * am * B[am - 1][v] : 0.0;
                            dY[2][k][v] = nk * dQ[l][am][v] * A[am][v];
                        }
                    } else {
#pragma omp simd
                        for (int v = 0; v < VP; v++) {
                            const double q = nk * Q[l][am][v];
                            Y[k][v] = q * B[am][v];
                            dY[0][k][v] = q * am * B[am - 1][v];
                            dY[1][k][v] = q * am * A[am - 1][v];
                            dY[2][k][v] = nk * dQ[l][am][v] * B[am][v];
                        }
                    }
                }
        }
        /* per pair: cache (AoS, for the force pass) and accumulation into c */
        for (int v = 0; v < nv; v++) {
            const int64_t e2 = idx[v], i = ei[e2], j = ej[e2], si = s[i], sj = s[j];
            double *ge = geo + 5 * e2;
            ge[0] = 1.0; ge[1] = r_[v]; ge[2] = ux[v]; ge[3] = uy[v]; ge[4] = uz[v];
            float *gc = gC + e2 * nmax, *dgc = dgC + e2 * nmax, *yc = YC + e2 * L, *dyc = dYC + e2 * 3 * L;
            for (int n = 0; n < nmax; n++) { gc[n] = (float)g[n][v]; dgc[n] = (float)dg[n][v]; }
            for (int k = 0; k < L; k++) {
                yc[k] = (float)Y[k][v];
                dyc[k] = (float)dY[0][k][v];
                dyc[L + k] = (float)dY[1][k][v];
                dyc[2 * L + k] = (float)dY[2][k][v];
            }
            for (int n = 0; n < nmax; n++)
                for (int k = 0; k < L; k++) {
                    gY[n * L + k] = gc[n] * yc[k];
                    gYp[n * L + k] = gY[n * L + k] * par[k];
                }
            float *ci = c + ((size_t)i * C + sj * nmax) * L, *cj = c + ((size_t)j * C + si * nmax) * L;
            const int nl = nmax * L;
            for (int q = 0; q < nl; q++) ci[q] += gY[q];
            for (int q = 0; q < nl; q++) cj[q] += gYp[q];
        }
        nv = 0;
    }
}

/* ---------------------------------------------------------------------------------------------------------------
   Second form of the pair kernels: no per-pair basis cache. The forward pass compacts the pairs within rc into
   (vi, vj, vgeo = r, ux, uy, uz) and computes, VP pairs at a time with the pair index innermost, the distance floor,
   the radial functions and the spherical harmonics (no derivatives); the force pass recomputes the basis with its
   derivatives in the same vectorized way for the compact list only. */

static inline void basis_chunk(int nv, const double *restrict r_, const double *restrict f_,
                               const double *restrict ux, const double *restrict uy, const double *restrict uz,
                               double rc, int nmax, int lmax, const double *restrict norm, const double *restrict rec,
                               int grad, double g[][VP], double dg[][VP], double Y[][VP], double dY[3][(LMAXMAX + 1) * (LMAXMAX + 1)][VP])
{
    const double w = M_PI / rc;
    double re[VP], dre[VP], s1[VP], c1[VP];
    /* distance floor: re = f + 0.05 softplus((r - f) / 0.05) for f > 0 (exact to < 1e-13 A above t = 30) */
#pragma omp simd
    for (int v = 0; v < VP; v++) {
        const double t = (r_[v] - f_[v]) * 20.0;
        const double tc = t < 30.0 ? t : 30.0;
        const double e = exp(tc);
        const double sp = t < 30.0 ? log(1.0 + e) : t;
        const int fl = f_[v] > 0.0;
        re[v] = fl ? f_[v] + 0.05 * sp : r_[v];
        dre[v] = fl ? (t < 30.0 ? e / (1.0 + e) : 1.0) : 1.0;
    }
#pragma omp simd
    for (int v = 0; v < VP; v++) { s1[v] = sin(w * re[v]); c1[v] = cos(w * re[v]); }
    {
        double sv[VP], cv[VP], fc[VP], dfc[VP], inv[VP];
#pragma omp simd
        for (int v = 0; v < VP; v++) {
            fc[v] = 0.5 * (c1[v] + 1.0); dfc[v] = -0.5 * w * s1[v]; inv[v] = 1.0 / re[v];
            sv[v] = s1[v]; cv[v] = c1[v];
        }
        for (int n = 0; n < nmax; n++) {
            const double k = (n + 1) * w;
#pragma omp simd
            for (int v = 0; v < VP; v++) {
                g[n][v] = sv[v] * inv[v] * fc[v];
                if (grad) dg[n][v] = ((k * cv[v] * inv[v] - sv[v] * inv[v] * inv[v]) * fc[v] + sv[v] * inv[v] * dfc[v]) * dre[v];
                const double s2 = sv[v] * c1[v] + cv[v] * s1[v], c2 = cv[v] * c1[v] - sv[v] * s1[v];
                sv[v] = s2; cv[v] = c2;
            }
        }
    }
    double A[LMAXMAX + 1][VP], B[LMAXMAX + 1][VP], Q[LMAXMAX + 1][LMAXMAX + 1][VP], dQ[LMAXMAX + 1][LMAXMAX + 1][VP];
#pragma omp simd
    for (int v = 0; v < VP; v++) { A[0][v] = 1.0; B[0][v] = 0.0; }
    for (int m = 1; m <= lmax; m++)
#pragma omp simd
        for (int v = 0; v < VP; v++) {
            A[m][v] = A[m - 1][v] * ux[v] - B[m - 1][v] * uy[v];
            B[m][v] = A[m - 1][v] * uy[v] + B[m - 1][v] * ux[v];
        }
    for (int m = 0; m <= lmax; m++) {
        const double qmm = rec[(m * (lmax + 1) + m) * 2];
#pragma omp simd
        for (int v = 0; v < VP; v++) { Q[m][m][v] = qmm; dQ[m][m][v] = 0.0; }
        if (m + 1 <= lmax)
#pragma omp simd
            for (int v = 0; v < VP; v++) { Q[m + 1][m][v] = (2 * m + 1) * uz[v] * qmm; dQ[m + 1][m][v] = (2 * m + 1) * qmm; }
        for (int l = m + 2; l <= lmax; l++) {
            const double ca = rec[(l * (lmax + 1) + m) * 2], cb = rec[(l * (lmax + 1) + m) * 2 + 1];
#pragma omp simd
            for (int v = 0; v < VP; v++) {
                Q[l][m][v] = ca * uz[v] * Q[l - 1][m][v] - cb * Q[l - 2][m][v];
                dQ[l][m][v] = ca * (Q[l - 1][m][v] + uz[v] * dQ[l - 1][m][v]) - cb * dQ[l - 2][m][v];
            }
        }
    }
    int k = 0;
    for (int l = 0; l <= lmax; l++)
        for (int m = -l; m <= l; m++, k++) {
            const int am = m < 0 ? -m : m;
            const double nk = norm[k];
            if (m >= 0) {
#pragma omp simd
                for (int v = 0; v < VP; v++) Y[k][v] = nk * Q[l][am][v] * A[am][v];
                if (grad)
#pragma omp simd
                    for (int v = 0; v < VP; v++) {
                        const double q = nk * Q[l][am][v];
                        dY[0][k][v] = am > 0 ? q * am * A[am - 1][v] : 0.0;
                        dY[1][k][v] = am > 0 ? -q * am * B[am - 1][v] : 0.0;
                        dY[2][k][v] = nk * dQ[l][am][v] * A[am][v];
                    }
            } else {
#pragma omp simd
                for (int v = 0; v < VP; v++) Y[k][v] = nk * Q[l][am][v] * B[am][v];
                if (grad)
#pragma omp simd
                    for (int v = 0; v < VP; v++) {
                        const double q = nk * Q[l][am][v];
                        dY[0][k][v] = q * am * B[am - 1][v];
                        dY[1][k][v] = q * am * A[am - 1][v];
                        dY[2][k][v] = nk * dQ[l][am][v] * B[am][v];
                    }
            }
        }
}

/* returns the number of pairs within rc (written to vi, vj, vgeo) */
int64_t pairs_fwd2(const double *restrict pos, const int64_t *restrict s, const int64_t *restrict ei,
                   const int64_t *restrict ej, const double *restrict shift, int64_t E, const double *restrict rfl,
                   int S, double rc, int nmax, int lmax, const double *restrict norm, const double *restrict rec,
                   const float *restrict par, float *restrict c, int64_t *restrict vi, int64_t *restrict vj,
                   double *restrict vgeo)
{
    const int L = (lmax + 1) * (lmax + 1), C = S * nmax, nl = nmax * L;
    const double rc2 = rc * rc;
    int64_t nvalid = 0;
    for (int64_t e = 0; e < E; e++) {
        const int64_t i = ei[e], j = ej[e];
        const double rx = pos[3 * j] - pos[3 * i] + shift[3 * e], ry = pos[3 * j + 1] - pos[3 * i + 1] + shift[3 * e + 1],
                     rz = pos[3 * j + 2] - pos[3 * i + 2] + shift[3 * e + 2];
        const double r2 = rx * rx + ry * ry + rz * rz;
        if (r2 >= rc2) continue;
        const double r = sqrt(r2), ir = 1.0 / r;
        vi[nvalid] = i; vj[nvalid] = j;
        double *gq = vgeo + 4 * nvalid;
        gq[0] = r; gq[1] = rx * ir; gq[2] = ry * ir; gq[3] = rz * ir;
        nvalid++;
    }
    double r_[VP], f_[VP], ux[VP], uy[VP], uz[VP];
    double g[NMAXMAX][VP], Y[(LMAXMAX + 1) * (LMAXMAX + 1)][VP];
    float gY[NMAXMAX * (LMAXMAX + 1) * (LMAXMAX + 1)], gYp[NMAXMAX * (LMAXMAX + 1) * (LMAXMAX + 1)], Yv[(LMAXMAX + 1) * (LMAXMAX + 1)];
    for (int64_t q0 = 0; q0 < nvalid; q0 += VP) {
        const int nv = (nvalid - q0 < VP) ? (int)(nvalid - q0) : VP;
        for (int v = 0; v < VP; v++) {
            const int64_t q = q0 + (v < nv ? v : 0);
            const double *gq = vgeo + 4 * q;
            r_[v] = gq[0]; ux[v] = gq[1]; uy[v] = gq[2]; uz[v] = gq[3];
            f_[v] = rfl[s[vi[q]] * S + s[vj[q]]];
        }
        basis_chunk(nv, r_, f_, ux, uy, uz, rc, nmax, lmax, norm, rec, 0, g, NULL, Y, NULL);
        for (int v = 0; v < nv; v++) {
            const int64_t i = vi[q0 + v], j = vj[q0 + v], si = s[i], sj = s[j];
            for (int k = 0; k < L; k++) Yv[k] = (float)Y[k][v];
            for (int n = 0; n < nmax; n++) {
                const float gn = (float)g[n][v];
                for (int k = 0; k < L; k++) { gY[n * L + k] = gn * Yv[k]; gYp[n * L + k] = gn * Yv[k] * par[k]; }
            }
            float *ci = c + ((size_t)i * C + sj * nmax) * L, *cj = c + ((size_t)j * C + si * nmax) * L;
            for (int q = 0; q < nl; q++) ci[q] += gY[q];
            for (int q = 0; q < nl; q++) cj[q] += gYp[q];
        }
    }
    return nvalid;
}

double pairs_bwd2(const int64_t *restrict s, int64_t nvalid, const int64_t *restrict vi, const int64_t *restrict vj,
                  const double *restrict vgeo, const double *restrict rfl, int S, double rc, int nmax, int lmax,
                  const double *restrict norm, const double *restrict rec, const float *restrict par,
                  const float *restrict G, double *restrict F, const double *restrict core_rc,
                  const double *restrict core_alpha, int nq, const double *restrict core_coef)
{
    const int L = (lmax + 1) * (lmax + 1), C = S * nmax;
    double Ec = 0.0;
    double r_[VP], f_[VP], ux[VP], uy[VP], uz[VP];
    double g[NMAXMAX][VP], dg[NMAXMAX][VP], Y[(LMAXMAX + 1) * (LMAXMAX + 1)][VP], dY[3][(LMAXMAX + 1) * (LMAXMAX + 1)][VP];
    float h[(LMAXMAX + 1) * (LMAXMAX + 1)], hp[(LMAXMAX + 1) * (LMAXMAX + 1)];
    for (int64_t q0 = 0; q0 < nvalid; q0 += VP) {
        const int nv = (nvalid - q0 < VP) ? (int)(nvalid - q0) : VP;
        for (int v = 0; v < VP; v++) {
            const int64_t q = q0 + (v < nv ? v : 0);
            const double *gq = vgeo + 4 * q;
            r_[v] = gq[0]; ux[v] = gq[1]; uy[v] = gq[2]; uz[v] = gq[3];
            f_[v] = rfl[s[vi[q]] * S + s[vj[q]]];
        }
        basis_chunk(nv, r_, f_, ux, uy, uz, rc, nmax, lmax, norm, rec, 1, g, dg, Y, dY);
        for (int v = 0; v < nv; v++) {
            const int64_t i = vi[q0 + v], j = vj[q0 + v], si = s[i], sj = s[j];
            const float *Gi = G + ((size_t)i * C + sj * nmax) * L, *Gj = G + ((size_t)j * C + si * nmax) * L;
            for (int k = 0; k < L; k++) { h[k] = 0.0f; hp[k] = 0.0f; }
            for (int n = 0; n < nmax; n++) {
                const float gn = (float)g[n][v], dgn = (float)dg[n][v];
                for (int k = 0; k < L; k++) {
                    const float wv = Gi[n * L + k] + par[k] * Gj[n * L + k];
                    h[k] += wv * gn;
                    hp[k] += wv * dgn;
                }
            }
            double rad = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
            for (int k = 0; k < L; k++) {
                rad += hp[k] * Y[k][v];
                gx += h[k] * dY[0][k][v];
                gy += h[k] * dY[1][k][v];
                gz += h[k] * dY[2][k][v];
            }
            const double r = r_[v], x = ux[v], y = uy[v], z = uz[v];
            const double ug = x * gx + y * gy + z * gz;
            double dx = rad * x + (gx - x * ug) / r, dy = rad * y + (gy - y * ug) / r, dz = rad * z + (gz - z * ug) / r;
            const double rcc = core_rc[si * S + sj];
            if (rcc > 0.0 && r < rcc) {
                const double u = 1.0 - r / rcc;
                const int64_t a = si < sj ? si : sj, b = si < sj ? sj : si;
                double V = 0.0, dVdu = 0.0;
                for (int qq = 0; qq < nq; qq++) {
                    const double t = core_coef[(a * S + b) * nq + qq] * exp(core_alpha[qq] * u);
                    V += t * u * u * u;
                    dVdu += t * (core_alpha[qq] * u * u * u + 3.0 * u * u);
                }
                Ec += V;
                const double dEdr = dVdu * (-1.0 / rcc);
                dx += dEdr * x; dy += dEdr * y; dz += dEdr * z;
            }
            F[3 * i] += dx; F[3 * i + 1] += dy; F[3 * i + 2] += dz;
            F[3 * j] -= dx; F[3 * j + 1] -= dy; F[3 * j + 2] -= dz;
        }
    }
    return Ec;
}
