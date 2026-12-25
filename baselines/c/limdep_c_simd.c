/*
 * limdep_c_simd.c — Fair Matched ARM64 NEON-Intrinsics C baseline (<arm_neon.h>)
 *
 * Compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror ... -lm` (strict IEEE-754,
 * NEVER -ffast-math). Uses the EXACT SAME algorithmic design and loop nests as dist/limdep_arm64:
 *   - 2-wide NEON FP64 exp_2d (range reduction + degree-11 Horner FMA)
 *   - 2-wide NEON FP64 ln_2d (exponent extraction + degree-19 odd-series Horner FMA)
 *   - 2-wide NEON FP64 norm_stats_2d (branchless Cody Table I/II + Laplace CF tail guard)
 *   - 2-wide NEON FP64 column-major linear predictor, gradient, and Hessian passes with
 *     `restrict` pointers and 4x float64x2_t FMA accumulators (matching Clang strict-FP rules)
 *   - Zero-padded even N_pad = (N + 1) & ~1 scratch copy prepared BEFORE compute timer
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN  0x314D444C494C534EULL
#define MAGIC_OUT 0x314F444C494C534EULL
#define MAX_N     1000000ULL
#define MAX_K     24ULL
#define MAX_BOOT  10000ULL
#define MAX_SPECS 1024ULL
#define MAX_P     52

static const double INV_SQRT_PI    = 0.56418958354775628695;
static const double INV_SQRT_2     = 0.70710678118654752440;
static const double SQRT_2_OVER_PI = 0.79788456080286535588;
static const double INV_SQRT_2PI   = 0.39894228040143267794;
static const double LN2_VAL        = 0.69314718055994530942;
static const double LN2_HI         = 0.6931471803691238;
static const double LN2_LO         = 1.9082149292705877e-10;
static const double INV_LN2        = 1.44269504088896340736;
static const double HALF_LOG_2PI   = 0.91893853320467274178;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

/* 2-wide NEON FP64 exp(x) — identical degree-11 Horner FMA to dist/limdep_arm64 */
static inline float64x2_t neon_exp_2d(float64x2_t x) {
    uint64x2_t under = vcltq_f64(x, vdupq_n_f64(-708.0));
    float64x2_t xc = vmaxq_f64(vdupq_n_f64(-708.0), vminq_f64(vdupq_n_f64(709.0), x));
    float64x2_t kf = vrndnq_f64(vmulq_f64(xc, vdupq_n_f64(INV_LN2)));
    int64x2_t ki = vcvtnq_s64_f64(kf);
    float64x2_t r = vfmsq_f64(xc, kf, vdupq_n_f64(LN2_HI));
    r = vfmsq_f64(r, kf, vdupq_n_f64(LN2_LO));

    float64x2_t p = vdupq_n_f64(1.0 / 39916800.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),  p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),   p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),    p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),     p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),     p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),      p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),       p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5),             p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0),             p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0),             p, r);

    int64x2_t exp_bits = vshlq_n_s64(vaddq_s64(ki, vdupq_n_s64(1023)), 52);
    float64x2_t res = vmulq_f64(p, vreinterpretq_f64_s64(exp_bits));
    return vbslq_f64(under, vdupq_n_f64(0.0), res);
}

/* 2-wide NEON FP64 ln(x) — identical degree-19 odd-series Horner FMA to dist/limdep_arm64 */
static inline float64x2_t neon_log_2d(float64x2_t x) {
    int64x2_t bias = vdupq_n_s64(0x3FE6A09E667F3BCDLL);
    int64x2_t xi = vreinterpretq_s64_f64(x);
    int64x2_t e = vshrq_n_s64(vsubq_s64(xi, bias), 52);
    float64x2_t m = vreinterpretq_f64_s64(vsubq_s64(xi, vshlq_n_s64(e, 52)));
    float64x2_t ef = vcvtq_f64_s64(e);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(z, z);

    float64x2_t p = vdupq_n_f64(2.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 17.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 15.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 13.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 11.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 9.0),  p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 7.0),  p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 5.0),  p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 3.0),  p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0),        p, s);
    return vfmaq_f64(vmulq_f64(ef, vdupq_n_f64(LN2_VAL)), p, z);
}

/* 2-wide NEON FP64 normal stats using ONE exp_2d and ONE log_2d per pair!
 * Uses identity exp(x^2) = 1 / exp(-0.5 * z^2) inside Cody Table I (x <= 0.46875). */
static inline void neon_norm_stats_2d(
    float64x2_t z, float64x2_t *phi_o, float64x2_t *Phi_o, float64x2_t *logPhi_o, float64x2_t *imr_o
) {
    float64x2_t az = vabsq_f64(z);
    float64x2_t x = vmulq_f64(az, vdupq_n_f64(INV_SQRT_2));
    float64x2_t half_z2 = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(z, z));
    float64x2_t ez = neon_exp_2d(vnegq_f64(half_z2));
    float64x2_t vone = vdupq_n_f64(1.0);

    uint64x2_t m_small = vcleq_f64(x, vdupq_n_f64(0.46875));
    uint64x2_t m_tail  = vcgtq_f64(x, vdupq_n_f64(4.0));

    /* Cody Table I (x <= 0.46875): erfcx(x) = (1 - erf(x)) / ez (reuses ez, zero extra exp!) */
    float64x2_t xs = vminq_f64(x, vdupq_n_f64(0.46875));
    float64x2_t x2 = vmulq_f64(xs, xs);
    float64x2_t p1 = vdupq_n_f64(1.85777706184603153e-1);
    float64x2_t q1 = vone;
    p1 = vfmaq_f64(vdupq_n_f64(3.16112374387056560e00), p1, x2);
    q1 = vfmaq_f64(vdupq_n_f64(2.36012909523441209e01), q1, x2);
    p1 = vfmaq_f64(vdupq_n_f64(1.13864154151050156e02), p1, x2);
    q1 = vfmaq_f64(vdupq_n_f64(2.44024637934444173e02), q1, x2);
    p1 = vfmaq_f64(vdupq_n_f64(3.77485237685302021e02), p1, x2);
    q1 = vfmaq_f64(vdupq_n_f64(1.28261652607737228e03), q1, x2);
    p1 = vfmaq_f64(vdupq_n_f64(3.20937758913846947e03), p1, x2);
    q1 = vfmaq_f64(vdupq_n_f64(2.84423683343917062e03), q1, x2);
    float64x2_t r1 = vdivq_f64(vsubq_f64(vone, vmulq_f64(xs, vdivq_f64(p1, q1))), vmaxq_f64(ez, vdupq_n_f64(0.5)));

    /* Cody Table II (0.46875 < x <= 4.0) */
    float64x2_t xm = vminq_f64(x, vdupq_n_f64(4.0));
    float64x2_t p2 = vdupq_n_f64(2.15311535474403846e-8);
    float64x2_t q2 = vone;
    p2 = vfmaq_f64(vdupq_n_f64(5.64188496988670089e-1), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(1.57449261107098347e01), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(8.88314979438837594e00), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(1.17693950891312499e02), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(6.61191906371416295e01), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(5.37181101862009858e02), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(2.98635138197400131e02), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(1.62138957456669019e03), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(8.81952221241769090e02), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(3.29079923573345963e03), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(1.71204761263407058e03), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(4.36261909014324716e03), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(2.05107837782607147e03), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(3.43936767414372164e03), q2, xm);
    p2 = vfmaq_f64(vdupq_n_f64(1.23033935479799725e03), p2, xm);
    q2 = vfmaq_f64(vdupq_n_f64(1.23033935480374942e03), q2, xm);
    float64x2_t ex = vbslq_f64(m_small, r1, vdivq_f64(p2, q2));

    if (__builtin_expect((vgetq_lane_u64(m_tail, 0) | vgetq_lane_u64(m_tail, 1)) != 0, 0)) {
        float64x2_t xt = vmaxq_f64(x, vdupq_n_f64(4.0));
        float64x2_t cf = vdupq_n_f64(0.0);
        for (int k = 36; k >= 1; --k)
            cf = vdivq_f64(vdupq_n_f64(0.5 * (double)k), vaddq_f64(xt, cf));
        ex = vbslq_f64(m_tail, vdivq_f64(vdupq_n_f64(INV_SQRT_PI), vaddq_f64(xt, cf)), ex);
    }

    float64x2_t phi = vmulq_f64(vdupq_n_f64(INV_SQRT_2PI), ez);
    float64x2_t q = vmulq_f64(vmulq_f64(vdupq_n_f64(0.5), ez), ex);
    uint64x2_t is_neg = vcleq_f64(z, vdupq_n_f64(0.0));
    float64x2_t Phi_pos = vsubq_f64(vone, q);
    float64x2_t safe_Phi = vmaxq_f64(Phi_pos, vdupq_n_f64(1e-300));

    if (phi_o) *phi_o = phi;
    if (Phi_o) *Phi_o = vbslq_f64(is_neg, q, Phi_pos);
    if (logPhi_o) {
        /* Single neon_log_2d call for both negative (ln(ex)) and positive (ln(1-q)) lanes! */
        float64x2_t ln_val = neon_log_2d(vbslq_f64(is_neg, ex, safe_Phi));
        float64x2_t lp_neg = vaddq_f64(vsubq_f64(vnegq_f64(half_z2), vdupq_n_f64(LN2_VAL)), ln_val);
        uint64x2_t q_small = vcltq_f64(q, vdupq_n_f64(1e-3));
        float64x2_t tp = vdupq_n_f64(0.2);
        tp = vfmaq_f64(vdupq_n_f64(0.25), tp, q);
        tp = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), tp, q);
        tp = vfmaq_f64(vdupq_n_f64(0.5), tp, q);
        tp = vfmaq_f64(vone, tp, q);
        float64x2_t lp_pos = vbslq_f64(q_small, vnegq_f64(vmulq_f64(q, tp)), ln_val);
        *logPhi_o = vbslq_f64(is_neg, lp_neg, lp_pos);
    }
    if (imr_o) {
        *imr_o = vbslq_f64(is_neg, vdivq_f64(vdupq_n_f64(SQRT_2_OVER_PI), ex), vdivq_f64(phi, safe_Phi));
    }
}

static inline double hsum_2d(float64x2_t v) {
    return vaddvq_f64(v);
}

static int lin_solve(double * restrict A, double * restrict B, int n, int nrhs) {
    double max_diag = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs(A[i * n + i]);
        if (!isfinite(d)) return 9;
        if (d > max_diag) max_diag = d;
    }
    double piv_tol = fmax(1e-18, 1e-14 * max_diag);
    for (int col = 0; col < n; ++col) {
        int piv_row = col;
        double piv_abs = fabs(A[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = fabs(A[r * n + col]);
            if (v > piv_abs) { piv_abs = v; piv_row = r; }
        }
        if (!isfinite(piv_abs) || piv_abs < piv_tol) return 9;
        if (piv_row != col) {
            for (int c = col; c < n; ++c) {
                double t = A[col * n + c]; A[col * n + c] = A[piv_row * n + c]; A[piv_row * n + c] = t;
            }
            for (int c = 0; c < nrhs; ++c) {
                double t = B[col * nrhs + c]; B[col * nrhs + c] = B[piv_row * nrhs + c]; B[piv_row * nrhs + c] = t;
            }
        }
        double inv_piv = 1.0 / A[col * n + col];
        for (int c = col; c < n; ++c) A[col * n + c] *= inv_piv;
        for (int c = 0; c < nrhs; ++c) B[col * nrhs + c] *= inv_piv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = A[r * n + col];
            if (f == 0.0) continue;
            for (int c = col; c < n; ++c) A[r * n + c] -= f * A[col * n + c];
            for (int c = 0; c < nrhs; ++c) B[r * nrhs + c] -= f * B[col * nrhs + c];
        }
    }
    return 0;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Compute eta[0..N_pad-1] = X * beta in 2-wide NEON (restrict + 4x unrolled, strict IEEE-754) */
static void neon_matvec(
    const double * restrict X, const double * restrict beta, double * restrict eta, int N_pad, int K
) {
    memset(eta, 0, (size_t)N_pad * sizeof(double));
    for (int j = 0; j < K; ++j) {
        float64x2_t bj = vdupq_n_f64(beta[j]);
        const double * restrict xj = X + (size_t)j * N_pad;
        int i = 0;
        for (; i + 8 <= N_pad; i += 8) {
            vst1q_f64(eta + i,     vfmaq_f64(vld1q_f64(eta + i),     bj, vld1q_f64(xj + i)));
            vst1q_f64(eta + i + 2, vfmaq_f64(vld1q_f64(eta + i + 2), bj, vld1q_f64(xj + i + 2)));
            vst1q_f64(eta + i + 4, vfmaq_f64(vld1q_f64(eta + i + 4), bj, vld1q_f64(xj + i + 4)));
            vst1q_f64(eta + i + 6, vfmaq_f64(vld1q_f64(eta + i + 6), bj, vld1q_f64(xj + i + 6)));
        }
        for (; i < N_pad; i += 2) {
            float64x2_t e = vld1q_f64(eta + i);
            float64x2_t x = vld1q_f64(xj + i);
            vst1q_f64(eta + i, vfmaq_f64(e, bj, x));
        }
    }
}

/* Compute g[j] = X[:,j]' r and H[j,l] = sum_i h[i]*X[j,i]*X[l,i] in 2-wide NEON
 * (restrict + 4x float64x2_t FMA accumulators matching strict IEEE-754 rules) */
static void neon_accum_gH(
    const double * restrict X, const double * restrict r_vec, const double * restrict h_vec,
    int N_pad, int K, double * restrict g, double * restrict H, int H_stride
) {
    float64x2_t vzero = vdupq_n_f64(0.0);
    for (int j = 0; j < K; ++j) {
        const double * restrict xj = X + (size_t)j * N_pad;
        if (g) {
            float64x2_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
            int i = 0;
            for (; i + 8 <= N_pad; i += 8) {
                a0 = vfmaq_f64(a0, vld1q_f64(r_vec + i),     vld1q_f64(xj + i));
                a1 = vfmaq_f64(a1, vld1q_f64(r_vec + i + 2), vld1q_f64(xj + i + 2));
                a2 = vfmaq_f64(a2, vld1q_f64(r_vec + i + 4), vld1q_f64(xj + i + 4));
                a3 = vfmaq_f64(a3, vld1q_f64(r_vec + i + 6), vld1q_f64(xj + i + 6));
            }
            for (; i < N_pad; i += 2)
                a0 = vfmaq_f64(a0, vld1q_f64(r_vec + i), vld1q_f64(xj + i));
            g[j] = hsum_2d(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
        }
        if (H) {
            for (int l = j; l < K; ++l) {
                const double * restrict xl = X + (size_t)l * N_pad;
                float64x2_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
                int i = 0;
                for (; i + 8 <= N_pad; i += 8) {
                    float64x2_t hx0 = vmulq_f64(vld1q_f64(h_vec + i),     vld1q_f64(xj + i));
                    float64x2_t hx1 = vmulq_f64(vld1q_f64(h_vec + i + 2), vld1q_f64(xj + i + 2));
                    float64x2_t hx2 = vmulq_f64(vld1q_f64(h_vec + i + 4), vld1q_f64(xj + i + 4));
                    float64x2_t hx3 = vmulq_f64(vld1q_f64(h_vec + i + 6), vld1q_f64(xj + i + 6));
                    a0 = vfmaq_f64(a0, hx0, vld1q_f64(xl + i));
                    a1 = vfmaq_f64(a1, hx1, vld1q_f64(xl + i + 2));
                    a2 = vfmaq_f64(a2, hx2, vld1q_f64(xl + i + 4));
                    a3 = vfmaq_f64(a3, hx3, vld1q_f64(xl + i + 6));
                }
                for (; i < N_pad; i += 2) {
                    float64x2_t hx = vmulq_f64(vld1q_f64(h_vec + i), vld1q_f64(xj + i));
                    a0 = vfmaq_f64(a0, hx, vld1q_f64(xl + i));
                }
                double v = hsum_2d(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
                H[j * H_stride + l] = v;
                H[l * H_stride + j] = v;
            }
        }
    }
}

/* 4x-accumulator strict-FP dot(a * b, c) for Tobit H[j,K] and Heckman 2S M[j,k] */
static inline double neon_dot3_4acc(
    const double * restrict a, const double * restrict b, const double * restrict c, int N_pad
) {
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
    int i = 0;
    for (; i + 8 <= N_pad; i += 8) {
        a0 = vfmaq_f64(a0, vmulq_f64(vld1q_f64(a + i),     vld1q_f64(b + i)),     vld1q_f64(c + i));
        a1 = vfmaq_f64(a1, vmulq_f64(vld1q_f64(a + i + 2), vld1q_f64(b + i + 2)), vld1q_f64(c + i + 2));
        a2 = vfmaq_f64(a2, vmulq_f64(vld1q_f64(a + i + 4), vld1q_f64(b + i + 4)), vld1q_f64(c + i + 4));
        a3 = vfmaq_f64(a3, vmulq_f64(vld1q_f64(a + i + 6), vld1q_f64(b + i + 6)), vld1q_f64(c + i + 6));
    }
    for (; i < N_pad; i += 2)
        a0 = vfmaq_f64(a0, vmulq_f64(vld1q_f64(a + i), vld1q_f64(b + i)), vld1q_f64(c + i));
    return hsum_2d(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
}

/* ---------- Mode 0: NEON Logit MLE ---------- */
static int fit_logit_simd(
    const double * restrict y, const double * restrict X, const double * restrict wt, int N_pad, int K, int max_iter,
    double * restrict beta, double * restrict V_out, double * restrict ame_out, double * restrict ll_out, int * restrict iters_out,
    double * restrict eta, double * restrict r_vec, double * restrict h_vec
) {
    double H[MAX_K * MAX_K], Hwork[MAX_K * MAX_K], g[MAX_K], step[MAX_K], b_try[MAX_K];
    memset(beta, 0, (size_t)K * sizeof(double));
    int it = 0;
    double ll = -1e300;
    float64x2_t vzero = vdupq_n_f64(0.0), vone = vdupq_n_f64(1.0);
    for (it = 1; it <= max_iter; ++it) {
        neon_matvec(X, beta, eta, N_pad, K);
        float64x2_t ll_acc = vzero;
        for (int i = 0; i < N_pad; i += 2) {
            float64x2_t e = vld1q_f64(eta + i);
            float64x2_t yi = vld1q_f64(y + i);
            float64x2_t wi = vld1q_f64(wt + i);
            float64x2_t ae = vabsq_f64(e);
            float64x2_t em = neon_exp_2d(vnegq_f64(ae));
            float64x2_t l1p = neon_log_2d(vaddq_f64(vone, em));
            uint64x2_t neg = vcleq_f64(e, vzero);
            /* p = neg ? em/(1+em) : 1/(1+em) */
            float64x2_t inv1p = vdivq_f64(vone, vaddq_f64(vone, em));
            float64x2_t p = vbslq_f64(neg, vmulq_f64(em, inv1p), inv1p);
            float64x2_t lli = vbslq_f64(neg, vsubq_f64(vmulq_f64(yi, e), l1p),
                                             vsubq_f64(vmulq_f64(vsubq_f64(yi, vone), e), l1p));
            ll_acc = vfmaq_f64(ll_acc, wi, lli);
            vst1q_f64(r_vec + i, vmulq_f64(wi, vsubq_f64(yi, p)));
            vst1q_f64(h_vec + i, vmulq_f64(wi, vmulq_f64(p, vsubq_f64(vone, p))));
        }
        ll = hsum_2d(ll_acc);
        neon_accum_gH(X, r_vec, h_vec, N_pad, K, g, H, K);
        memcpy(Hwork, H, (size_t)(K * K) * sizeof(double));
        memcpy(step, g, (size_t)K * sizeof(double));
        if (lin_solve(Hwork, step, K, 1) != 0) return 9;

        double alpha = 1.0;
        int ok_ls = 0;
        for (int ls = 0; ls < 25; ++ls) {
            for (int j = 0; j < K; ++j) b_try[j] = beta[j] + alpha * step[j];
            neon_matvec(X, b_try, eta, N_pad, K);
            float64x2_t tacc = vzero;
            for (int i = 0; i < N_pad; i += 2) {
                float64x2_t e = vld1q_f64(eta + i);
                float64x2_t yi = vld1q_f64(y + i);
                float64x2_t wi = vld1q_f64(wt + i);
                float64x2_t em = neon_exp_2d(vnegq_f64(vabsq_f64(e)));
                float64x2_t l1p = neon_log_2d(vaddq_f64(vone, em));
                uint64x2_t neg = vcleq_f64(e, vzero);
                float64x2_t lli = vbslq_f64(neg, vsubq_f64(vmulq_f64(yi, e), l1p),
                                                 vsubq_f64(vmulq_f64(vsubq_f64(yi, vone), e), l1p));
                tacc = vfmaq_f64(tacc, wi, lli);
            }
            double ll_try = hsum_2d(tacc);
            double ll_tol = fmax(1e-12, 1e-13 * fabs(ll));
            if (isfinite(ll_try) && ll_try >= ll - ll_tol) { ok_ls = 1; break; }
            alpha *= 0.5;
        }
        if (!ok_ls) return 9;

        double max_step = 0.0, max_b = 0.0, max_g = 0.0;
        for (int j = 0; j < K; ++j) {
            double ds = fabs(alpha * step[j]);
            beta[j] += alpha * step[j];
            max_step = fmax(max_step, ds);
            max_b = fmax(max_b, fabs(beta[j]));
            max_g = fmax(max_g, fabs(g[j]));
        }
        if (!isfinite(max_b) || max_b > 1e4) return 9;
        if (max_step < 1e-12 && max_g < 1e-8) break;
        if (it == max_iter) return 10;
    }

    neon_matvec(X, beta, eta, N_pad, K);
    float64x2_t ll_acc = vzero, dp_acc = vzero, w_acc = vzero;
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t e = vld1q_f64(eta + i);
        float64x2_t yi = vld1q_f64(y + i);
        float64x2_t wi = vld1q_f64(wt + i);
        float64x2_t em = neon_exp_2d(vnegq_f64(vabsq_f64(e)));
        float64x2_t l1p = neon_log_2d(vaddq_f64(vone, em));
        uint64x2_t neg = vcleq_f64(e, vzero);
        float64x2_t inv1p = vdivq_f64(vone, vaddq_f64(vone, em));
        float64x2_t p = vbslq_f64(neg, vmulq_f64(em, inv1p), inv1p);
        float64x2_t lli = vbslq_f64(neg, vsubq_f64(vmulq_f64(yi, e), l1p),
                                         vsubq_f64(vmulq_f64(vsubq_f64(yi, vone), e), l1p));
        ll_acc = vfmaq_f64(ll_acc, wi, lli);
        float64x2_t dp = vmulq_f64(p, vsubq_f64(vone, p));
        dp_acc = vfmaq_f64(dp_acc, wi, dp);
        w_acc = vaddq_f64(w_acc, wi);
        vst1q_f64(h_vec + i, vmulq_f64(wi, dp));
    }
    if (V_out) {
        neon_accum_gH(X, NULL, h_vec, N_pad, K, NULL, H, K);
        memset(V_out, 0, (size_t)(K * K) * sizeof(double));
        for (int j = 0; j < K; ++j) V_out[j * K + j] = 1.0;
        if (lin_solve(H, V_out, K, K) != 0) return 9;
    }
    if (ame_out) {
        double m = hsum_2d(dp_acc) / hsum_2d(w_acc);
        for (int j = 0; j < K; ++j) ame_out[j] = m * beta[j];
    }
    if (ll_out) *ll_out = hsum_2d(ll_acc);
    if (iters_out) *iters_out = it;
    return 0;
}

/* ---------- Mode 1: NEON Probit MLE ---------- */
static int fit_probit_simd(
    const double * restrict y, const double * restrict X, const double * restrict wt, int N_pad, int K, int max_iter,
    double * restrict beta, double * restrict V_out, double * restrict ame_out, double * restrict ll_out, int * restrict iters_out,
    double * restrict eta, double * restrict r_vec, double * restrict h_vec
) {
    double H[MAX_K * MAX_K], Hwork[MAX_K * MAX_K], g[MAX_K], step[MAX_K], b_try[MAX_K];
    memset(beta, 0, (size_t)K * sizeof(double));
    int it = 0;
    double ll = -1e300;
    float64x2_t vzero = vdupq_n_f64(0.0), vtwo = vdupq_n_f64(2.0), vone = vdupq_n_f64(1.0);
    for (it = 1; it <= max_iter; ++it) {
        neon_matvec(X, beta, eta, N_pad, K);
        float64x2_t ll_acc = vzero;
        for (int i = 0; i < N_pad; i += 2) {
            float64x2_t e = vld1q_f64(eta + i);
            float64x2_t yi = vld1q_f64(y + i);
            float64x2_t wi = vld1q_f64(wt + i);
            float64x2_t q = vsubq_f64(vmulq_f64(vtwo, yi), vone);
            float64x2_t z = vmulq_f64(q, e);
            float64x2_t lp, lam;
            neon_norm_stats_2d(z, NULL, NULL, &lp, &lam);
            ll_acc = vfmaq_f64(ll_acc, wi, lp);
            vst1q_f64(r_vec + i, vmulq_f64(wi, vmulq_f64(q, lam)));
            vst1q_f64(h_vec + i, vmulq_f64(wi, vmulq_f64(lam, vaddq_f64(lam, z))));
        }
        ll = hsum_2d(ll_acc);
        neon_accum_gH(X, r_vec, h_vec, N_pad, K, g, H, K);
        memcpy(Hwork, H, (size_t)(K * K) * sizeof(double));
        memcpy(step, g, (size_t)K * sizeof(double));
        if (lin_solve(Hwork, step, K, 1) != 0) return 9;

        double alpha = 1.0;
        int ok_ls = 0;
        for (int ls = 0; ls < 25; ++ls) {
            for (int j = 0; j < K; ++j) b_try[j] = beta[j] + alpha * step[j];
            neon_matvec(X, b_try, eta, N_pad, K);
            float64x2_t tacc = vzero;
            for (int i = 0; i < N_pad; i += 2) {
                float64x2_t q = vsubq_f64(vmulq_f64(vtwo, vld1q_f64(y + i)), vone);
                float64x2_t lp;
                neon_norm_stats_2d(vmulq_f64(q, vld1q_f64(eta + i)), NULL, NULL, &lp, NULL);
                tacc = vfmaq_f64(tacc, vld1q_f64(wt + i), lp);
            }
            double ll_try = hsum_2d(tacc);
            double ll_tol = fmax(1e-12, 1e-13 * fabs(ll));
            if (isfinite(ll_try) && ll_try >= ll - ll_tol) { ok_ls = 1; break; }
            alpha *= 0.5;
        }
        if (!ok_ls) return 9;

        double max_step = 0.0, max_b = 0.0, max_g = 0.0;
        for (int j = 0; j < K; ++j) {
            double ds = fabs(alpha * step[j]);
            beta[j] += alpha * step[j];
            max_step = fmax(max_step, ds);
            max_b = fmax(max_b, fabs(beta[j]));
            max_g = fmax(max_g, fabs(g[j]));
        }
        if (!isfinite(max_b) || max_b > 1e4) return 9;
        if (max_step < 1e-12 && max_g < 1e-8) break;
        if (it == max_iter) return 10;
    }

    neon_matvec(X, beta, eta, N_pad, K);
    float64x2_t ll_acc = vzero, phi_acc = vzero, w_acc = vzero;
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t e = vld1q_f64(eta + i);
        float64x2_t yi = vld1q_f64(y + i);
        float64x2_t wi = vld1q_f64(wt + i);
        float64x2_t q = vsubq_f64(vmulq_f64(vtwo, yi), vone);
        float64x2_t z = vmulq_f64(q, e);
        float64x2_t phi, lp, lam;
        neon_norm_stats_2d(z, &phi, NULL, &lp, &lam);
        ll_acc = vfmaq_f64(ll_acc, wi, lp);
        phi_acc = vfmaq_f64(phi_acc, wi, phi);
        w_acc = vaddq_f64(w_acc, wi);
        vst1q_f64(h_vec + i, vmulq_f64(wi, vmulq_f64(lam, vaddq_f64(lam, z))));
    }
    if (V_out) {
        neon_accum_gH(X, NULL, h_vec, N_pad, K, NULL, H, K);
        memset(V_out, 0, (size_t)(K * K) * sizeof(double));
        for (int j = 0; j < K; ++j) V_out[j * K + j] = 1.0;
        if (lin_solve(H, V_out, K, K) != 0) return 9;
    }
    if (ame_out) {
        double m = hsum_2d(phi_acc) / hsum_2d(w_acc);
        for (int j = 0; j < K; ++j) ame_out[j] = m * beta[j];
    }
    if (ll_out) *ll_out = hsum_2d(ll_acc);
    if (iters_out) *iters_out = it;
    return 0;
}

/* ---------- Mode 2: NEON Tobit MLE (Olsen parameterization) ---------- */
static int fit_tobit_simd(
    const double * restrict y, const double * restrict X, const double * restrict wt, int N_pad, int K, int max_iter,
    double * restrict beta_out, double * restrict sigma_out, double * restrict se_beta_out, double * restrict se_sigma_out,
    double * restrict se_var_out, double * restrict ame_out, double * restrict ll_out, int * restrict iters_out,
    double * restrict eta, double * restrict r_vec, double * restrict h_vec
) {
    int P = K + 1;
    double XtX[MAX_K * MAX_K], Xty[MAX_K];
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t wsum_v = vzero;
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t wi = vld1q_f64(wt + i);
        wsum_v = vaddq_f64(wsum_v, wi);
        vst1q_f64(r_vec + i, vmulq_f64(wi, vld1q_f64(y + i)));
    }
    double sum_w = hsum_2d(wsum_v);
    neon_accum_gH(X, r_vec, wt, N_pad, K, Xty, XtX, K);
    if (lin_solve(XtX, Xty, K, 1) != 0) return 9;

    neon_matvec(X, Xty, eta, N_pad, K);
    float64x2_t rss_v = vzero;
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t e = vsubq_f64(vld1q_f64(y + i), vld1q_f64(eta + i));
        rss_v = vfmaq_f64(rss_v, vld1q_f64(wt + i), vmulq_f64(e, e));
    }
    double s0 = sqrt(fmax(hsum_2d(rss_v) / sum_w, 1e-8));
    double theta[MAX_K];
    for (int j = 0; j < K; ++j) theta[j] = Xty[j] / s0;
    double h = 1.0 / s0;

    double H[(MAX_K + 1) * (MAX_K + 1)], Hwork[(MAX_K + 1) * (MAX_K + 1)];
    double g[MAX_K + 1], step[MAX_K + 1], t_try[MAX_K];
    int it = 0;
    double ll = -1e300;
    for (it = 1; it <= max_iter; ++it) {
        neon_matvec(X, theta, eta, N_pad, K);
        float64x2_t ll_acc = vzero, gh_acc = vzero, hhh_acc = vzero;
        float64x2_t vh = vdupq_n_f64(h), v_invh = vdupq_n_f64(1.0 / h);
        float64x2_t v_invh2 = vdupq_n_f64(1.0 / (h * h));
        float64x2_t v_c0 = vdupq_n_f64(-HALF_LOG_2PI + log(h));
        float64x2_t v_nhalf = vdupq_n_f64(-0.5), vone = vdupq_n_f64(1.0);
        for (int i = 0; i < N_pad; i += 2) {
            float64x2_t yi = vld1q_f64(y + i);
            float64x2_t wi = vld1q_f64(wt + i);
            float64x2_t e_eta = vld1q_f64(eta + i);
            uint64x2_t is_pos = vcgtq_f64(yi, vzero);
            /* Censored terms */
            float64x2_t lp_c, r_c;
            neon_norm_stats_2d(vnegq_f64(e_eta), NULL, NULL, &lp_c, &r_c);
            float64x2_t d_c = vmulq_f64(r_c, vsubq_f64(r_c, e_eta));
            /* Uncensored terms */
            float64x2_t res = vsubq_f64(vmulq_f64(vh, yi), e_eta);
            float64x2_t lp_u = vfmaq_f64(v_c0, v_nhalf, vmulq_f64(res, res));

            float64x2_t lli = vbslq_f64(is_pos, lp_u, lp_c);
            ll_acc = vfmaq_f64(ll_acc, wi, lli);

            float64x2_t r_th = vbslq_f64(is_pos, res, vnegq_f64(r_c));
            float64x2_t h_th = vbslq_f64(is_pos, vone, d_c);
            vst1q_f64(r_vec + i, vmulq_f64(wi, r_th));
            vst1q_f64(h_vec + i, vmulq_f64(wi, h_th));

            float64x2_t gh_i = vbslq_f64(is_pos, vsubq_f64(v_invh, vmulq_f64(res, yi)), vzero);
            float64x2_t hh_i = vbslq_f64(is_pos, vfmaq_f64(v_invh2, yi, yi), vzero);
            gh_acc = vfmaq_f64(gh_acc, wi, gh_i);
            hhh_acc = vfmaq_f64(hhh_acc, wi, hh_i);
        }
        ll = hsum_2d(ll_acc);
        neon_accum_gH(X, r_vec, h_vec, N_pad, K, g, H, P);
        g[K] = hsum_2d(gh_acc);
        H[K * P + K] = hsum_2d(hhh_acc);
        /* H[j, K] = -sum_{y>0} w_i y_i X[j,i] */
        for (int j = 0; j < K; ++j) {
            double v = -neon_dot3_4acc(wt, y, X + (size_t)j * N_pad, N_pad);
            H[j * P + K] = v;
            H[K * P + j] = v;
        }

        memcpy(Hwork, H, (size_t)(P * P) * sizeof(double));
        memcpy(step, g, (size_t)P * sizeof(double));
        if (lin_solve(Hwork, step, P, 1) != 0) return 9;

        double alpha = 1.0;
        while (h + alpha * step[K] <= 0.0 && alpha > 1e-12) alpha *= 0.5;
        int ok_ls = 0;
        for (int ls = 0; ls < 25; ++ls) {
            double h_try = h + alpha * step[K];
            if (h_try <= 0.0) { alpha *= 0.5; continue; }
            for (int j = 0; j < K; ++j) t_try[j] = theta[j] + alpha * step[j];
            neon_matvec(X, t_try, eta, N_pad, K);
            float64x2_t tacc = vzero;
            float64x2_t vht = vdupq_n_f64(h_try);
            float64x2_t vc0t = vdupq_n_f64(-HALF_LOG_2PI + log(h_try));
            for (int i = 0; i < N_pad; i += 2) {
                float64x2_t yi = vld1q_f64(y + i);
                float64x2_t wi = vld1q_f64(wt + i);
                float64x2_t ee = vld1q_f64(eta + i);
                uint64x2_t is_pos = vcgtq_f64(yi, vzero);
                float64x2_t lp_c;
                neon_norm_stats_2d(vnegq_f64(ee), NULL, NULL, &lp_c, NULL);
                float64x2_t res = vsubq_f64(vmulq_f64(vht, yi), ee);
                float64x2_t lp_u = vfmaq_f64(vc0t, v_nhalf, vmulq_f64(res, res));
                tacc = vfmaq_f64(tacc, wi, vbslq_f64(is_pos, lp_u, lp_c));
            }
            double ll_try = hsum_2d(tacc);
            if (isfinite(ll_try) && ll_try >= ll - 1e-11) { ok_ls = 1; break; }
            alpha *= 0.5;
        }
        if (!ok_ls) return 9;

        double max_rel = 0.0, max_th = 0.0;
        for (int j = 0; j < K; ++j) {
            double ds = fabs(alpha * step[j]);
            theta[j] += alpha * step[j];
            max_rel = fmax(max_rel, ds / fmax(fabs(theta[j]), 1e-6));
            max_th = fmax(max_th, fabs(theta[j]));
        }
        double dh = fabs(alpha * step[K]);
        h += alpha * step[K];
        max_rel = fmax(max_rel, dh / fmax(h, 1e-12));
        if (!isfinite(max_th) || !isfinite(h) || h <= 0.0 || max_th > 1e5) return 9;
        if (max_rel < 1e-13) break;
        if (it == max_iter) return 10;
    }

    /* Final LL, H, AME */
    neon_matvec(X, theta, eta, N_pad, K);
    float64x2_t ll_acc = vzero, phi_acc = vzero, hhh_acc = vzero;
    float64x2_t vh = vdupq_n_f64(h), v_invh2 = vdupq_n_f64(1.0 / (h * h));
    float64x2_t vc0 = vdupq_n_f64(-HALF_LOG_2PI + log(h)), v_nhalf = vdupq_n_f64(-0.5), vone = vdupq_n_f64(1.0);
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t yi = vld1q_f64(y + i);
        float64x2_t wi = vld1q_f64(wt + i);
        float64x2_t ee = vld1q_f64(eta + i);
        uint64x2_t is_pos = vcgtq_f64(yi, vzero);
        float64x2_t Phi_neg, lp_c, r_c;
        neon_norm_stats_2d(vnegq_f64(ee), NULL, &Phi_neg, &lp_c, &r_c);
        float64x2_t Phi_e = vsubq_f64(vone, Phi_neg);
        phi_acc = vfmaq_f64(phi_acc, wi, Phi_e);
        float64x2_t d_c = vmulq_f64(r_c, vsubq_f64(r_c, ee));
        float64x2_t res = vsubq_f64(vmulq_f64(vh, yi), ee);
        float64x2_t lp_u = vfmaq_f64(vc0, v_nhalf, vmulq_f64(res, res));
        ll_acc = vfmaq_f64(ll_acc, wi, vbslq_f64(is_pos, lp_u, lp_c));
        vst1q_f64(h_vec + i, vmulq_f64(wi, vbslq_f64(is_pos, vone, d_c)));
        hhh_acc = vfmaq_f64(hhh_acc, wi, vbslq_f64(is_pos, vfmaq_f64(v_invh2, yi, yi), vzero));
    }
    double sig = 1.0 / h;
    for (int j = 0; j < K; ++j) beta_out[j] = theta[j] * sig;
    *sigma_out = sig;
    if (ame_out) {
        double m = hsum_2d(phi_acc) / sum_w;
        for (int j = 0; j < K; ++j) ame_out[j] = m * beta_out[j];
    }
    if (se_beta_out) {
        neon_accum_gH(X, NULL, h_vec, N_pad, K, NULL, H, P);
        H[K * P + K] = hsum_2d(hhh_acc);
        for (int j = 0; j < K; ++j) {
            double v = -neon_dot3_4acc(wt, y, X + (size_t)j * N_pad, N_pad);
            H[j * P + K] = v;
            H[K * P + j] = v;
        }
        double Vth[(MAX_K + 1) * (MAX_K + 1)];
        memset(Vth, 0, (size_t)(P * P) * sizeof(double));
        for (int j = 0; j < P; ++j) Vth[j * P + j] = 1.0;
        if (lin_solve(H, Vth, P, P) != 0) return 9;
        double v_hh = Vth[K * P + K];
        if (!isfinite(v_hh) || v_hh <= 0.0) return 9;
        for (int j = 0; j < K; ++j) {
            double bj = beta_out[j];
            double vj = sig * sig * (Vth[j * P + j] - 2.0 * bj * Vth[j * P + K] + bj * bj * v_hh);
            if (!isfinite(vj) || vj <= 0.0) return 9;
            se_beta_out[j] = sqrt(vj);
        }
        double se_s = sig * sig * sqrt(v_hh);
        if (se_sigma_out) *se_sigma_out = se_s;
        if (se_var_out) *se_var_out = 2.0 * sig * se_s;
    }
    if (ll_out) *ll_out = hsum_2d(ll_acc);
    if (iters_out) *iters_out = it;
    return 0;
}

/* ---------- Mode 3: NEON Heckman 2-Step ---------- */
static int fit_heckman_2step_simd(
    const double * restrict s, const double * restrict y, const double * restrict X, const double * restrict Z, const double * restrict wt,
    int N_pad, int K1, int K2, int max_iter,
    double * restrict th2_out, double * restrict se_th2_out, double * restrict gamma_out, double * restrict se_gamma_out,
    double * restrict rho_out, double * restrict sigma_out, int * restrict iters_out,
    double * restrict eta, double * restrict r_vec, double * restrict h_vec, double * restrict lam_buf, double * restrict del_buf, double * restrict W_mat
) {
    double Vg[MAX_K * MAX_K];
    int rc = fit_probit_simd(s, Z, wt, N_pad, K2, max_iter, gamma_out, se_th2_out ? Vg : NULL, NULL, NULL, iters_out, eta, r_vec, h_vec);
    if (rc != 0) return rc;
    if (se_gamma_out) {
        for (int j = 0; j < K2; ++j) {
            double vg = Vg[j * K2 + j];
            if (!isfinite(vg) || vg <= 0.0) return 9;
            se_gamma_out[j] = sqrt(vg);
        }
    }

    int M2 = K1 + 1;
    memcpy(W_mat, X, (size_t)K1 * (size_t)N_pad * sizeof(double));
    double *lam_col = W_mat + (size_t)K1 * (size_t)N_pad;
    float64x2_t vzero = vdupq_n_f64(0.0), vhalf = vdupq_n_f64(0.5);
    float64x2_t n1_acc = vzero, del_acc = vzero;
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t si = vld1q_f64(s + i);
        float64x2_t wi = vld1q_f64(wt + i);
        float64x2_t zg = vld1q_f64(eta + i);
        uint64x2_t sel = vcgtq_f64(si, vhalf);
        float64x2_t ws = vbslq_f64(sel, wi, vzero);
        float64x2_t lam;
        neon_norm_stats_2d(zg, NULL, NULL, NULL, &lam);
        float64x2_t del = vmulq_f64(lam, vaddq_f64(lam, zg));
        lam = vbslq_f64(sel, lam, vzero);
        del = vbslq_f64(sel, del, vzero);
        vst1q_f64(lam_col + i, lam);
        vst1q_f64(lam_buf + i, lam);
        vst1q_f64(del_buf + i, del);
        vst1q_f64(h_vec + i, ws);
        vst1q_f64(r_vec + i, vmulq_f64(ws, vld1q_f64(y + i)));
        n1_acc = vaddq_f64(n1_acc, ws);
        del_acc = vfmaq_f64(del_acc, ws, del);
    }
    double n1_w = hsum_2d(n1_acc);
    if (n1_w <= (double)M2) return 9;
    double WtW[(MAX_K + 1) * (MAX_K + 1)], Wty[MAX_K + 1];
    neon_accum_gH(W_mat, r_vec, h_vec, N_pad, M2, Wty, WtW, M2);
    double A[(MAX_K + 1) * (MAX_K + 1)];
    memset(A, 0, (size_t)(M2 * M2) * sizeof(double));
    for (int j = 0; j < M2; ++j) A[j * M2 + j] = 1.0;
    if (lin_solve(WtW, A, M2, M2) != 0) return 9;
    for (int j = 0; j < M2; ++j) {
        double acc = 0.0;
        for (int l = 0; l < M2; ++l) acc += A[j * M2 + l] * Wty[l];
        th2_out[j] = acc;
    }

    neon_matvec(W_mat, th2_out, eta, N_pad, M2);
    float64x2_t rss_v = vzero;
    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t e = vsubq_f64(vld1q_f64(y + i), vld1q_f64(eta + i));
        rss_v = vfmaq_f64(rss_v, vld1q_f64(h_vec + i), vmulq_f64(e, e));
    }
    double blam = th2_out[K1];
    double sig2 = hsum_2d(rss_v) / n1_w + (hsum_2d(del_acc) / n1_w) * blam * blam;
    double sig = sqrt(fmax(sig2, 1e-18));
    double rho = blam / sig;
    if (rho_out) *rho_out = rho;
    if (sigma_out) *sigma_out = sig;

    if (se_th2_out) {
        double rho_c = fmax(-1.0, fmin(1.0, rho));
        double rho2 = rho_c * rho_c;
        float64x2_t vrho2 = vdupq_n_f64(rho2), vone = vdupq_n_f64(1.0);
        for (int i = 0; i < N_pad; i += 2) {
            float64x2_t ws = vld1q_f64(h_vec + i);
            float64x2_t del = vld1q_f64(del_buf + i);
            vst1q_f64(r_vec + i, vmulq_f64(ws, vfmsq_f64(vone, vrho2, del)));
            vst1q_f64(del_buf + i, vmulq_f64(ws, del));
        }
        double C[(MAX_K + 1) * (MAX_K + 1)], M[(MAX_K + 1) * MAX_K];
        neon_accum_gH(W_mat, NULL, r_vec, N_pad, M2, NULL, C, M2);
        for (int j = 0; j < M2; ++j) {
            const double * restrict wj = W_mat + (size_t)j * N_pad;
            for (int k = 0; k < K2; ++k)
                M[j * K2 + k] = neon_dot3_4acc(del_buf, wj, Z + (size_t)k * N_pad, N_pad);
        }
        double MV[(MAX_K + 1) * MAX_K];
        for (int j = 0; j < M2; ++j)
            for (int k = 0; k < K2; ++k) {
                double acc = 0.0;
                for (int r = 0; r < K2; ++r) acc += M[j * K2 + r] * Vg[r * K2 + k];
                MV[j * K2 + k] = acc;
            }
        for (int j = 0; j < M2; ++j)
            for (int l = 0; l < M2; ++l) {
                double q = 0.0;
                for (int k = 0; k < K2; ++k) q += MV[j * K2 + k] * M[l * K2 + k];
                C[j * M2 + l] += rho2 * q;
            }
        double AC[(MAX_K + 1) * (MAX_K + 1)];
        for (int j = 0; j < M2; ++j)
            for (int l = 0; l < M2; ++l) {
                double acc = 0.0;
                for (int r = 0; r < M2; ++r) acc += A[j * M2 + r] * C[r * M2 + l];
                AC[j * M2 + l] = acc;
            }
        for (int j = 0; j < M2; ++j) {
            double vjj = 0.0;
            for (int r = 0; r < M2; ++r) vjj += AC[j * M2 + r] * A[r * M2 + j];
            double v = sig2 * vjj;
            if (!isfinite(v) || v <= 0.0) return 9;
            se_th2_out[j] = sqrt(v);
        }
    }
    return 0;
}

/* ---------- Mode 4: NEON Heckman Full MLE ---------- */
static void heckman_mle_eval_simd(
    const double * restrict s, const double * restrict y, const double * restrict X, const double * restrict Z, const double * restrict wt,
    int N_pad, int K1, int K2, const double * restrict psi,
    double * restrict ll_out, double * restrict grad, double * restrict negH,
    double * restrict zg_buf, double * restrict xb_buf
) {
    int P = K1 + K2 + 2;
    int idx_a = K1 + K2, idx_t = K1 + K2 + 1;
    double alpha = psi[idx_a], tau = psi[idx_t];
    double ea = exp(alpha), ema = exp(-alpha);
    double a = 0.5 * (ea - ema), c = 0.5 * (ea + ema), h = exp(-tau);

    neon_matvec(Z, psi + K1, zg_buf, N_pad, K2);
    neon_matvec(X, psi, xb_buf, N_pad, K1);

    if (grad) memset(grad, 0, (size_t)P * sizeof(double));
    if (negH) memset(negH, 0, (size_t)(P * P) * sizeof(double));

    float64x2_t vzero = vdupq_n_f64(0.0), vhalf = vdupq_n_f64(0.5);
    float64x2_t va = vdupq_n_f64(a), vc = vdupq_n_f64(c), vh = vdupq_n_f64(h);
    float64x2_t vc0 = vdupq_n_f64(-HALF_LOG_2PI - tau), vnhalf = vdupq_n_f64(-0.5);
    float64x2_t ll_acc = vzero;

    for (int i = 0; i < N_pad; i += 2) {
        float64x2_t si = vld1q_f64(s + i);
        float64x2_t wi = vld1q_f64(wt + i);
        float64x2_t zg = vld1q_f64(zg_buf + i);
        float64x2_t yi = vld1q_f64(y + i);
        float64x2_t xb = vld1q_f64(xb_buf + i);
        uint64x2_t sel = vcgtq_f64(si, vhalf);

        float64x2_t u = vmulq_f64(vh, vsubq_f64(yi, xb));
        float64x2_t w = vfmaq_f64(vmulq_f64(vc, zg), va, u);
        float64x2_t arg = vbslq_f64(sel, w, vnegq_f64(zg));
        float64x2_t lp, r;
        neon_norm_stats_2d(arg, NULL, NULL, &lp, &r);
        float64x2_t ll1 = vaddq_f64(vfmaq_f64(vc0, vnhalf, vmulq_f64(u, u)), lp);
        ll_acc = vfmaq_f64(ll_acc, wi, vbslq_f64(sel, ll1, lp));

        if (!grad && !negH) continue;
        double s_arr[2], w_arr[2], zg_arr[2], u_arr[2], ww_arr[2], r_arr[2];
        vst1q_f64(s_arr, si); vst1q_f64(w_arr, wi); vst1q_f64(zg_arr, zg);
        vst1q_f64(u_arr, u); vst1q_f64(ww_arr, w); vst1q_f64(r_arr, r);
        for (int lane = 0; lane < 2; ++lane) {
            if (w_arr[lane] == 0.0) continue;
            int idx = i + lane;
            if (s_arr[lane] <= 0.5) {
                double r0 = r_arr[lane];
                if (grad) for (int k = 0; k < K2; ++k) grad[K1 + k] -= r0 * Z[(size_t)k * N_pad + idx];
                if (negH) {
                    double d0 = r0 * (r0 - zg_arr[lane]);
                    for (int k = 0; k < K2; ++k) {
                        double dz = d0 * Z[(size_t)k * N_pad + idx];
                        for (int m = k; m < K2; ++m)
                            negH[(K1 + k) * P + (K1 + m)] += dz * Z[(size_t)m * N_pad + idx];
                    }
                }
            } else {
                double ul = u_arr[lane], wl = ww_arr[lane], r1 = r_arr[lane], zgl = zg_arr[lane];
                double dw_da = a * zgl + c * ul;
                double hu_ar = h * (ul - a * r1);
                if (grad) {
                    for (int j = 0; j < K1; ++j) grad[j] += hu_ar * X[(size_t)j * N_pad + idx];
                    for (int k = 0; k < K2; ++k) grad[K1 + k] += (c * r1) * Z[(size_t)k * N_pad + idx];
                    grad[idx_a] += r1 * dw_da;
                    grad[idx_t] += -1.0 + ul * ul - a * r1 * ul;
                }
                if (negH) {
                    double d1 = r1 * (r1 + wl);
                    double jw_b = -a * h, jw_g = c, jw_a = dw_da, jw_t = -a * ul;
                    double bb_c = h * h + d1 * jw_b * jw_b;
                    double bg_c = d1 * jw_b * jw_g;
                    double ba_c = d1 * jw_b * jw_a + c * h * r1;
                    double bt_c = h * ul + d1 * jw_b * jw_t + hu_ar;
                    double gg_c = d1 * jw_g * jw_g;
                    double ga_c = d1 * jw_g * jw_a - a * r1;
                    double gt_c = d1 * jw_g * jw_t;
                    for (int j = 0; j < K1; ++j) {
                        double xj = X[(size_t)j * N_pad + idx];
                        for (int l = j; l < K1; ++l)
                            negH[j * P + l] += bb_c * xj * X[(size_t)l * N_pad + idx];
                        for (int k = 0; k < K2; ++k)
                            negH[j * P + (K1 + k)] += bg_c * xj * Z[(size_t)k * N_pad + idx];
                        negH[j * P + idx_a] += ba_c * xj;
                        negH[j * P + idx_t] += bt_c * xj;
                    }
                    for (int k = 0; k < K2; ++k) {
                        double zk = Z[(size_t)k * N_pad + idx];
                        for (int m = k; m < K2; ++m)
                            negH[(K1 + k) * P + (K1 + m)] += gg_c * zk * Z[(size_t)m * N_pad + idx];
                        negH[(K1 + k) * P + idx_a] += ga_c * zk;
                        negH[(K1 + k) * P + idx_t] += gt_c * zk;
                    }
                    negH[idx_a * P + idx_a] += d1 * jw_a * jw_a - r1 * wl;
                    negH[idx_a * P + idx_t] += d1 * jw_a * jw_t + c * r1 * ul;
                    negH[idx_t * P + idx_t] += ul * ul + d1 * jw_t * jw_t + (ul * ul - a * r1 * ul);
                }
            }
        }
    }
    if (negH) {
        for (int j = 0; j < P; ++j)
            for (int l = j + 1; l < P; ++l)
                negH[l * P + j] = negH[j * P + l];
    }
    *ll_out = hsum_2d(ll_acc);
}

static int is_spd(const double *A, int n) {
    double L[MAX_P * MAX_P];
    memcpy(L, A, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = L[i * n + j];
            for (int k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (!isfinite(sum) || sum <= 0.0) return 0;
                L[i * n + i] = sqrt(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    return 1;
}

static int fit_heckman_mle_simd(
    const double * restrict s, const double * restrict y, const double * restrict X, const double * restrict Z, const double * restrict wt,
    int N_pad, int K1, int K2, int max_iter,
    double * restrict psi_out, double * restrict se_out, double * restrict ll_out, int * restrict iters_out,
    double * restrict eta, double * restrict r_vec, double * restrict h_vec, double * restrict lam_buf, double * restrict del_buf, double * restrict W_mat
) {
    int P = K1 + K2 + 2;
    double th2[MAX_K + 1], gamma1[MAX_K], rho2s = 0.0, sig2s = 1.0;
    int rc = fit_heckman_2step_simd(s, y, X, Z, wt, N_pad, K1, K2, max_iter, th2, NULL, gamma1, NULL, &rho2s, &sig2s, NULL, eta, r_vec, h_vec, lam_buf, del_buf, W_mat);
    if (rc != 0) return rc;

    for (int j = 0; j < K1; ++j) psi_out[j] = th2[j];
    for (int k = 0; k < K2; ++k) psi_out[K1 + k] = gamma1[k];
    double rc_clip = fmax(-0.95, fmin(0.95, rho2s));
    psi_out[K1 + K2] = 0.5 * log((1.0 + rc_clip) / (1.0 - rc_clip));
    psi_out[K1 + K2 + 1] = log(fmax(sig2s, 1e-6));

    double grad[MAX_P], negH[MAX_P * MAX_P], Hwork[MAX_P * MAX_P], step[MAX_P], p_try[MAX_P];
    double ll = -1e300;
    int it = 0;
    for (it = 1; it <= max_iter; ++it) {
        heckman_mle_eval_simd(s, y, X, Z, wt, N_pad, K1, K2, psi_out, &ll, grad, negH, eta, r_vec);
        memcpy(Hwork, negH, (size_t)(P * P) * sizeof(double));
        memcpy(step, grad, (size_t)P * sizeof(double));
        int need_lm = (lin_solve(Hwork, step, P, 1) != 0);
        double dir = 0.0;
        if (!need_lm) {
            for (int j = 0; j < P; ++j) dir += grad[j] * step[j];
            if (!isfinite(dir) || dir < 0.0) need_lm = 1;
        }
        if (need_lm) {
            double lam_lm = 1e-3;
            int solved = 0;
            for (int tries = 0; tries < 10; ++tries) {
                memcpy(Hwork, negH, (size_t)(P * P) * sizeof(double));
                for (int j = 0; j < P; ++j) Hwork[j * P + j] += lam_lm;
                memcpy(step, grad, (size_t)P * sizeof(double));
                if (lin_solve(Hwork, step, P, 1) == 0) {
                    dir = 0.0;
                    for (int j = 0; j < P; ++j) dir += grad[j] * step[j];
                    if (isfinite(dir) && dir >= 0.0) { solved = 1; break; }
                }
                lam_lm *= 10.0;
            }
            if (!solved) return 9;
        }

        double alpha = 1.0;
        int ok_ls = 0;
        for (int ls = 0; ls < 30; ++ls) {
            for (int j = 0; j < P; ++j) p_try[j] = psi_out[j] + alpha * step[j];
            if (fabs(p_try[K1 + K2]) > 8.0 || fabs(p_try[K1 + K2 + 1]) > 20.0) { alpha *= 0.5; continue; }
            double ll_try = -1e300;
            heckman_mle_eval_simd(s, y, X, Z, wt, N_pad, K1, K2, p_try, &ll_try, NULL, NULL, eta, r_vec);
            if (isfinite(ll_try) && ll_try >= ll - 1e-12) { ok_ls = 1; break; }
            alpha *= 0.5;
        }
        if (!ok_ls) return 9;

        double max_step = 0.0, max_g = 0.0, max_p = 0.0;
        for (int j = 0; j < P; ++j) {
            double ds = fabs(alpha * step[j]);
            psi_out[j] += alpha * step[j];
            max_step = fmax(max_step, ds);
            max_g = fmax(max_g, fabs(grad[j]));
            max_p = fmax(max_p, fabs(psi_out[j]));
        }
        if (!isfinite(max_p) || max_p > 1e4) return 9;
        if (max_step < 1e-12 && max_g < 1e-9) break;
        if (it == max_iter) return 10;
    }

    heckman_mle_eval_simd(s, y, X, Z, wt, N_pad, K1, K2, psi_out, &ll, grad, negH, eta, r_vec);
    if (!is_spd(negH, P)) return 9;
    double V[MAX_P * MAX_P];
    memset(V, 0, (size_t)(P * P) * sizeof(double));
    for (int j = 0; j < P; ++j) V[j * P + j] = 1.0;
    if (lin_solve(negH, V, P, P) != 0) return 9;
    for (int j = 0; j < P; ++j) {
        double v = V[j * P + j];
        if (!isfinite(v) || v <= 0.0) return 9;
        se_out[j] = sqrt(v);
    }
    *ll_out = ll;
    *iters_out = it;
    return 0;
}

static int write_all(const char *path, const void *buf, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return 4;
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        if (w <= 0) { close(fd); return 5; }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    close(fd);
    return 0;
}

static double *alloc_pad_cols(const double *src, uint64_t N, uint64_t N_pad, uint64_t ncols) {
    double *dst = (double *)calloc((size_t)(N_pad * ncols), sizeof(double));
    if (!dst) return NULL;
    for (uint64_t j = 0; j < ncols; ++j)
        memcpy(dst + j * N_pad, src + j * N, (size_t)N * sizeof(double));
    return dst;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return 2; }
    size_t file_size = (size_t)st.st_size;
    void *in_map = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)in_map;
    if (hdr[0] != MAGIC_IN) return 3;
    uint64_t mode = hdr[1], N = hdr[2], K1 = hdr[3], K2 = hdr[4], flags = hdr[5], n_reps = hdr[6], seed = hdr[7];

    if (mode > 7 || N < 1 || N > MAX_N) return 3;
    if (mode == 7) {
        if (K1 != 0 || K2 != 0) return 3;
    } else {
        if (K1 < 1 || K1 > MAX_K) return 3;
        if (mode == 3 || mode == 4 || (mode == 5 && flags == 3)) {
            if (K2 < 1 || K2 > MAX_K) return 3;
        } else {
            if (K2 != 0) return 3;
        }
    }
    if (mode <= 4 && n_reps > 500ULL) return 3;
    if (mode == 5 && (flags > 3 || n_reps < 1 || n_reps > MAX_BOOT)) return 3;
    if (mode == 6 && (flags > 2 || n_reps < 1 || n_reps > MAX_SPECS)) return 3;

    uint64_t expected = 64;
    if (mode == 0 || mode == 1 || mode == 2 || (mode == 5 && flags <= 2)) expected += 8ULL * N * (1ULL + K1);
    else if (mode == 3 || mode == 4 || (mode == 5 && flags == 3)) expected += 8ULL * N * (2ULL + K1 + K2);
    else if (mode == 6) expected += 8ULL * N * (1ULL + K1) + 8ULL * n_reps;
    else expected += 8ULL * N;
    if (file_size < expected) return 3;

    const double *payload = (const double *)((const uint8_t *)in_map + 64);
    if (mode == 0 || mode == 1 || mode == 2 || (mode == 5 && flags <= 2) || mode == 6) {
        uint64_t nf = N * (1ULL + K1);
        for (uint64_t i = 0; i < nf; ++i) if (!isfinite(payload[i])) return 8;
        uint64_t sub = (mode == 5 || mode == 6) ? flags : mode;
        if (sub <= 1) {
            for (uint64_t i = 0; i < N; ++i) if (payload[i] != 0.0 && payload[i] != 1.0) return 8;
        } else if (sub == 2) {
            for (uint64_t i = 0; i < N; ++i) if (payload[i] < 0.0) return 8;
        }
    } else if (mode == 3 || mode == 4 || (mode == 5 && flags == 3)) {
        uint64_t nf = N * (2ULL + K1 + K2);
        for (uint64_t i = 0; i < nf; ++i) if (!isfinite(payload[i])) return 8;
        for (uint64_t i = 0; i < N; ++i) if (payload[i] != 0.0 && payload[i] != 1.0) return 8;
    } else {
        for (uint64_t i = 0; i < N; ++i) if (!isfinite(payload[i])) return 8;
    }

    if (mode == 6) {
        const uint64_t *masks = (const uint64_t *)(payload + N * (1ULL + K1));
        for (uint64_t sp = 0; sp < n_reps; ++sp) {
            uint64_t m = masks[sp];
            if (m == 0ULL || (m >> K1) != 0ULL) return 3;
        }
    }

    int max_iter = (mode <= 4) ? (int)(n_reps ? n_reps : 100ULL) : 100;

    /* Pre-pad all vectors/matrices to even N_pad BEFORE compute timer (overflow-checked) */
    uint64_t N_pad = (N + 1ULL) & ~1ULL;
    if ((10ULL + 2ULL * K1 + K2) * N_pad * sizeof(double) > 0x80000000ULL) return 3;
    double *s_pad = NULL, *y_pad = NULL, *X_pad = NULL, *Z_pad = NULL, *z_pad = NULL;
    double *wt_unit = (double *)calloc((size_t)N_pad, sizeof(double));
    double *wt_buf  = (double *)calloc((size_t)N_pad, sizeof(double));
    double *eta     = (double *)calloc((size_t)N_pad, sizeof(double));
    double *r_vec   = (double *)calloc((size_t)N_pad, sizeof(double));
    double *h_vec   = (double *)calloc((size_t)N_pad, sizeof(double));
    double *lam_buf = (double *)calloc((size_t)N_pad, sizeof(double));
    double *del_buf = (double *)calloc((size_t)N_pad, sizeof(double));
    double *W_mat   = (double *)calloc((size_t)(N_pad * (K1 + 1ULL)), sizeof(double));
    if (!wt_unit || !wt_buf || !eta || !r_vec || !h_vec || !lam_buf || !del_buf || !W_mat) return 6;
    for (uint64_t i = 0; i < N; ++i) wt_unit[i] = 1.0;

    if (mode == 0 || mode == 1 || mode == 2 || (mode == 5 && flags <= 2) || mode == 6) {
        y_pad = alloc_pad_cols(payload, N, N_pad, 1);
        X_pad = alloc_pad_cols(payload + N, N, N_pad, K1);
        if (!y_pad || !X_pad) return 6;
    } else if (mode == 3 || mode == 4 || (mode == 5 && flags == 3)) {
        s_pad = alloc_pad_cols(payload, N, N_pad, 1);
        y_pad = alloc_pad_cols(payload + N, N, N_pad, 1);
        X_pad = alloc_pad_cols(payload + 2 * N, N, N_pad, K1);
        Z_pad = alloc_pad_cols(payload + (2 + K1) * N, N, N_pad, K2);
        if (!s_pad || !y_pad || !X_pad || !Z_pad) return 6;
    } else {
        z_pad = alloc_pad_cols(payload, N, N_pad, 1);
        if (!z_pad) return 6;
    }

    uint64_t n_out_f64 = 0;
    if (mode <= 1) n_out_f64 = 3 * K1;
    else if (mode == 2) n_out_f64 = 3 * K1 + 4;
    else if (mode == 3) n_out_f64 = 2 * (K1 + 1) + 2 * K2 + 3;
    else if (mode == 4) n_out_f64 = 2 * (K1 + K2 + 2) + 3;
    else if (mode == 5) { uint64_t pout = (flags <= 1) ? K1 : (K1 + 1); n_out_f64 = 2 * pout + n_reps * pout; }
    else if (mode == 6) n_out_f64 = 4 * n_reps;
    else n_out_f64 = 6 * N;

    size_t out_bytes = 64 + (size_t)n_out_f64 * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) return 6;
    double *out_f = (double *)(out_buf + 64);

    int rc = 0, iters = 0;
    double ll = 0.0;

    uint64_t t0 = read_cntvct();
    if (mode == 0) {
        double V[MAX_K * MAX_K];
        rc = fit_logit_simd(y_pad, X_pad, wt_unit, (int)N_pad, (int)K1, max_iter, out_f, V, out_f + 2 * K1, &ll, &iters, eta, r_vec, h_vec);
        if (rc == 0) {
            for (uint64_t j = 0; j < K1; ++j) {
                double v = V[j * K1 + j];
                if (!isfinite(v) || v <= 0.0) { rc = 9; break; }
                out_f[K1 + j] = sqrt(v);
            }
        }
    } else if (mode == 1) {
        double V[MAX_K * MAX_K];
        rc = fit_probit_simd(y_pad, X_pad, wt_unit, (int)N_pad, (int)K1, max_iter, out_f, V, out_f + 2 * K1, &ll, &iters, eta, r_vec, h_vec);
        if (rc == 0) {
            for (uint64_t j = 0; j < K1; ++j) {
                double v = V[j * K1 + j];
                if (!isfinite(v) || v <= 0.0) { rc = 9; break; }
                out_f[K1 + j] = sqrt(v);
            }
        }
    } else if (mode == 2) {
        double sig = 0.0, se_s = 0.0, se_v = 0.0;
        rc = fit_tobit_simd(y_pad, X_pad, wt_unit, (int)N_pad, (int)K1, max_iter, out_f, &sig, out_f + K1, &se_s, &se_v, out_f + 2 * K1, &ll, &iters, eta, r_vec, h_vec);
        out_f[3 * K1 + 0] = sig; out_f[3 * K1 + 1] = se_s;
        out_f[3 * K1 + 2] = sig * sig; out_f[3 * K1 + 3] = se_v;
    } else if (mode == 3) {
        double rho = 0.0, sig = 0.0;
        uint64_t M2 = K1 + 1;
        rc = fit_heckman_2step_simd(s_pad, y_pad, X_pad, Z_pad, wt_unit, (int)N_pad, (int)K1, (int)K2, max_iter,
                                    out_f, out_f + M2, out_f + 2 * M2, out_f + 2 * M2 + K2,
                                    &rho, &sig, &iters, eta, r_vec, h_vec, lam_buf, del_buf, W_mat);
        out_f[2 * M2 + 2 * K2 + 0] = rho; out_f[2 * M2 + 2 * K2 + 1] = sig; out_f[2 * M2 + 2 * K2 + 2] = out_f[K1];
    } else if (mode == 4) {
        uint64_t P = K1 + K2 + 2;
        rc = fit_heckman_mle_simd(s_pad, y_pad, X_pad, Z_pad, wt_unit, (int)N_pad, (int)K1, (int)K2, max_iter,
                                  out_f, out_f + P, &ll, &iters, eta, r_vec, h_vec, lam_buf, del_buf, W_mat);
        if (rc == 0) {
            double rho = tanh(out_f[K1 + K2]), sig = exp(out_f[K1 + K2 + 1]);
            out_f[2 * P + 0] = rho; out_f[2 * P + 1] = sig; out_f[2 * P + 2] = rho * sig;
        }
    } else if (mode == 5) {
        uint64_t rng = seed ? seed : 20261224ULL;
        uint64_t pout = (flags <= 1) ? K1 : (K1 + 1);
        double *draws = out_f + 2 * pout;
        double sum[MAX_K + 1], sum2[MAX_K + 1];
        memset(sum, 0, sizeof(sum)); memset(sum2, 0, sizeof(sum2));
        int ok = 0;
        for (uint64_t b = 0; b < n_reps; ++b) {
            memset(wt_buf, 0, (size_t)N_pad * sizeof(double));
            for (uint64_t i = 0; i < N; ++i) wt_buf[splitmix64(&rng) % N] += 1.0;
            double est[MAX_K + 1];
            int brc = 0;
            if (flags == 0) brc = fit_logit_simd(y_pad, X_pad, wt_buf, (int)N_pad, (int)K1, 60, est, NULL, NULL, NULL, NULL, eta, r_vec, h_vec);
            else if (flags == 1) brc = fit_probit_simd(y_pad, X_pad, wt_buf, (int)N_pad, (int)K1, 60, est, NULL, NULL, NULL, NULL, eta, r_vec, h_vec);
            else if (flags == 2) {
                double sig = 0.0;
                brc = fit_tobit_simd(y_pad, X_pad, wt_buf, (int)N_pad, (int)K1, 60, est, &sig, NULL, NULL, NULL, NULL, NULL, NULL, eta, r_vec, h_vec);
                est[K1] = sig;
            } else {
                double gamma1[MAX_K];
                brc = fit_heckman_2step_simd(s_pad, y_pad, X_pad, Z_pad, wt_buf, (int)N_pad, (int)K1, (int)K2, 60,
                                             est, NULL, gamma1, NULL, NULL, NULL, NULL, eta, r_vec, h_vec, lam_buf, del_buf, W_mat);
            }
            if (brc == 0) {
                for (uint64_t j = 0; j < pout; ++j) {
                    draws[b * pout + j] = est[j]; sum[j] += est[j]; sum2[j] += est[j] * est[j];
                }
                ++ok;
            } else {
                for (uint64_t j = 0; j < pout; ++j) draws[b * pout + j] = NAN;
            }
        }
        iters = ok;
        if (ok < 2) rc = 9;
        else {
            double fn = (double)ok;
            for (uint64_t j = 0; j < pout; ++j) {
                double m = sum[j] / fn;
                double v = (sum2[j] - fn * m * m) / (fn - 1.0);
                out_f[j] = m; out_f[pout + j] = sqrt(fmax(v, 0.0));
            }
        }
    } else if (mode == 6) {
        const uint64_t *masks = (const uint64_t *)(payload + N * (1ULL + K1));
        double lnN = log((double)N);
        int ok = 0;
        for (uint64_t sp = 0; sp < n_reps; ++sp) {
            uint64_t mask = masks[sp];
            int ks = 0;
            for (uint64_t j = 0; j < K1; ++j) {
                if (mask & (1ULL << j)) {
                    memcpy(W_mat + (size_t)ks * N_pad, X_pad + (size_t)j * N_pad, (size_t)N_pad * sizeof(double));
                    ++ks;
                }
            }
            if (ks == 0) { rc = 3; break; }
            double est[MAX_K], sig = 0.0, sll = 0.0;
            int src = 0;
            if (flags == 0) src = fit_logit_simd(y_pad, W_mat, wt_unit, (int)N_pad, ks, 100, est, NULL, NULL, &sll, NULL, eta, r_vec, h_vec);
            else if (flags == 1) src = fit_probit_simd(y_pad, W_mat, wt_unit, (int)N_pad, ks, 100, est, NULL, NULL, &sll, NULL, eta, r_vec, h_vec);
            else src = fit_tobit_simd(y_pad, W_mat, wt_unit, (int)N_pad, ks, 100, est, &sig, NULL, NULL, NULL, NULL, &sll, NULL, eta, r_vec, h_vec);
            if (src != 0) { rc = src; break; }
            double kpar = (flags == 2) ? (double)(ks + 1) : (double)ks;
            out_f[sp * 4 + 0] = sll;
            out_f[sp * 4 + 1] = -2.0 * sll + 2.0 * kpar;
            out_f[sp * 4 + 2] = -2.0 * sll + lnN * kpar;
            out_f[sp * 4 + 3] = (double)ks;
            ++ok;
        }
        iters = ok;
    } else {
        for (uint64_t i = 0; i < N_pad; i += 2) {
            float64x2_t zv = vld1q_f64(z_pad + i);
            float64x2_t ev = neon_exp_2d(zv);
            float64x2_t lv = neon_log_2d(vaddq_f64(vabsq_f64(zv), vdupq_n_f64(1e-6)));
            float64x2_t phi, Phi, lp, imr;
            neon_norm_stats_2d(zv, &phi, &Phi, &lp, &imr);
            double a_e[2], a_l[2], a_p[2], a_P[2], a_lp[2], a_imr[2];
            vst1q_f64(a_e, ev); vst1q_f64(a_l, lv); vst1q_f64(a_p, phi);
            vst1q_f64(a_P, Phi); vst1q_f64(a_lp, lp); vst1q_f64(a_imr, imr);
            for (int lane = 0; lane < 2; ++lane) {
                uint64_t idx = i + (uint64_t)lane;
                if (idx >= N) break;
                out_f[idx * 6 + 0] = a_e[lane];
                out_f[idx * 6 + 1] = a_l[lane];
                out_f[idx * 6 + 2] = a_p[lane];
                out_f[idx * 6 + 3] = a_P[lane];
                out_f[idx * 6 + 4] = a_lp[lane];
                out_f[idx * 6 + 5] = a_imr[lane];
            }
        }
    }
    uint64_t t1 = read_cntvct();
    if (rc != 0) return rc;

    uint64_t *oh = (uint64_t *)out_buf;
    oh[0] = MAGIC_OUT; oh[1] = mode; oh[2] = 0; oh[3] = (uint64_t)iters;
    oh[4] = t1 - t0; oh[5] = read_cntfrq();
    memcpy(oh + 6, &ll, sizeof(double)); oh[7] = n_out_f64;

    int wrc = write_all(argv[2], out_buf, out_bytes);
    free(out_buf); free(s_pad); free(y_pad); free(X_pad); free(Z_pad); free(z_pad);
    free(wt_unit); free(wt_buf); free(eta); free(r_vec); free(h_vec); free(lam_buf); free(del_buf); free(W_mat);
    munmap(in_map, file_size);
    return wrc;
}
