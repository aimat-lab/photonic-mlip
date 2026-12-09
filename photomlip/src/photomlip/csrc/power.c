/* Power spectrum forward/backward on blocks of BLK atoms with the atom index innermost (see fast2.py).
   c: (N + BLK, C, L) float32, padded with BLK zero atoms; xT, gxT: (D, ld) float32 per element, ld >= ceil(n/BLK)*BLK;
   G: (N + BLK, C, L). Column order of the descriptor: C linear terms, then for l = 0..lmax, for ch <= d. */
#include <string.h>
#ifndef BLK
#define BLK 16
#endif
#define LMAXMAX 8

void power_fwd(const float *restrict c, int C, int lmax, int a0, int a1, float *restrict xT, int ld,
               float *restrict cb)
{
    const int L = (lmax + 1) * (lmax + 1), npair = C * (C + 1) / 2;
    float inv[LMAXMAX + 1];
    for (int l = 0; l <= lmax; l++) inv[l] = 1.0f / (2 * l + 1);
    for (int b0 = a0; b0 < a1; b0 += BLK) {
        const int o = b0 - a0;
        for (int t = 0; t < BLK; t++)
            for (int ch = 0; ch < C; ch++)
                for (int k = 0; k < L; k++)
                    cb[(k * C + ch) * BLK + t] = c[((size_t)(b0 + t) * C + ch) * L + k];
        for (int ch = 0; ch < C; ch++)
            for (int t = 0; t < BLK; t++) xT[(size_t)ch * ld + o + t] = cb[ch * BLK + t];
        int p = 0;
        for (int ch = 0; ch < C; ch++)
            for (int d = ch; d < C; d++, p++)
                for (int l = 0; l <= lmax; l++) {
                    float acc[BLK];
                    for (int t = 0; t < BLK; t++) acc[t] = 0.0f;
                    for (int k = l * l; k < (l + 1) * (l + 1); k++) {
                        const float *restrict x1 = cb + (k * C + ch) * BLK, *restrict x2 = cb + (k * C + d) * BLK;
                        for (int t = 0; t < BLK; t++) acc[t] += x1[t] * x2[t];
                    }
                    float *restrict out = xT + (size_t)(C + l * npair + p) * ld + o;
                    for (int t = 0; t < BLK; t++) out[t] = acc[t] * inv[l];
                }
    }
}

void power_bwd(const float *restrict c, int C, int lmax, int a0, int a1, const float *restrict gxT, int ld,
               float *restrict G, float *restrict cb, float *restrict Gb)
{
    const int L = (lmax + 1) * (lmax + 1), npair = C * (C + 1) / 2;
    float inv[LMAXMAX + 1];
    for (int l = 0; l <= lmax; l++) inv[l] = 1.0f / (2 * l + 1);
    for (int b0 = a0; b0 < a1; b0 += BLK) {
        const int o = b0 - a0, nb = (a1 - b0 < BLK) ? a1 - b0 : BLK;
        for (int t = 0; t < BLK; t++)
            for (int ch = 0; ch < C; ch++)
                for (int k = 0; k < L; k++)
                    cb[(k * C + ch) * BLK + t] = c[((size_t)(b0 + t) * C + ch) * L + k];
        memset(Gb, 0, sizeof(float) * L * C * BLK);
        for (int ch = 0; ch < C; ch++)
            for (int t = 0; t < BLK; t++) Gb[ch * BLK + t] = gxT[(size_t)ch * ld + o + t];
        int p = 0;
        for (int ch = 0; ch < C; ch++)
            for (int d = ch; d < C; d++, p++)
                for (int l = 0; l <= lmax; l++) {
                    float w[BLK];
                    const float *restrict src = gxT + (size_t)(C + l * npair + p) * ld + o;
                    const float f = (d == ch ? 2.0f : 1.0f) * inv[l];
                    for (int t = 0; t < BLK; t++) w[t] = src[t] * f;
                    for (int k = l * l; k < (l + 1) * (l + 1); k++) {
                        float *restrict g1 = Gb + (k * C + ch) * BLK;
                        const float *restrict x2 = cb + (k * C + d) * BLK;
                        if (d == ch) {
                            for (int t = 0; t < BLK; t++) g1[t] += w[t] * x2[t];
                        } else {
                            float *restrict g2 = Gb + (k * C + d) * BLK;
                            const float *restrict x1 = cb + (k * C + ch) * BLK;
                            for (int t = 0; t < BLK; t++) {
                                g1[t] += w[t] * x2[t];
                                g2[t] += w[t] * x1[t];
                            }
                        }
                    }
                }
        for (int t = 0; t < nb; t++)
            for (int ch = 0; ch < C; ch++)
                for (int k = 0; k < L; k++)
                    G[((size_t)(b0 + t) * C + ch) * L + k] = Gb[(k * C + ch) * BLK + t];
    }
}

/* Backward, second form: per block the symmetric gradient S_l[ch][d] (C x C, per l) is expanded once, and then
   G[k, ch] = sum_d S_l(k)[ch][d] * c[k, d] with the sum over d in a register (no read-modify-write per FMA).
   Sw: scratch of (lmax + 1) * C * C * BLK floats. */
void power_bwd2(const float *restrict c, int C, int lmax, int a0, int a1, const float *restrict gxT, int ld,
                float *restrict G, float *restrict cb, float *restrict Sw)
{
    const int L = (lmax + 1) * (lmax + 1), npair = C * (C + 1) / 2;
    for (int b0 = a0; b0 < a1; b0 += BLK) {
        const int o = b0 - a0, nb = (a1 - b0 < BLK) ? a1 - b0 : BLK;
        for (int t = 0; t < BLK; t++)
            for (int ch = 0; ch < C; ch++)
                for (int k = 0; k < L; k++)
                    cb[(k * C + ch) * BLK + t] = c[((size_t)(b0 + t) * C + ch) * L + k];
        for (int l = 0; l <= lmax; l++) {
            const float inv = 1.0f / (2 * l + 1);
            float *restrict Sl = Sw + (size_t)l * C * C * BLK;
            int p = 0;
            for (int ch = 0; ch < C; ch++)
                for (int d = ch; d < C; d++, p++) {
                    const float *restrict src = gxT + (size_t)(C + l * npair + p) * ld + o;
                    float *restrict s1 = Sl + (ch * C + d) * BLK, *restrict s2 = Sl + (d * C + ch) * BLK;
                    const float f = (d == ch ? 2.0f : 1.0f) * inv;
                    for (int t = 0; t < BLK; t++) s1[t] = src[t] * f;
                    if (d != ch)
                        for (int t = 0; t < BLK; t++) s2[t] = s1[t];
                }
        }
        for (int l = 0; l <= lmax; l++) {
            const float *restrict Sl = Sw + (size_t)l * C * C * BLK;
            for (int k = l * l; k < (l + 1) * (l + 1); k++)
                for (int ch = 0; ch < C; ch++) {
                    float acc[BLK];
                    if (k == 0)
                        for (int t = 0; t < BLK; t++) acc[t] = gxT[(size_t)ch * ld + o + t];
                    else
                        for (int t = 0; t < BLK; t++) acc[t] = 0.0f;
                    const float *restrict srow = Sl + (size_t)ch * C * BLK;
                    const float *restrict crow = cb + (size_t)k * C * BLK;
                    for (int d = 0; d < C; d++)
                        for (int t = 0; t < BLK; t++) acc[t] += srow[d * BLK + t] * crow[d * BLK + t];
                    for (int t = 0; t < nb; t++) G[((size_t)(b0 + t) * C + ch) * L + k] = acc[t];
                }
        }
    }
}

