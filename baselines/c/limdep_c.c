/*
 * limdep_c.c — Matched Scalar C + libm baseline for limdep-silicon
 *
 * Implements:
 *   Mode 0: Logit MLE + OIM SEs + AMEs
 *   Mode 1: Probit MLE + OIM SEs + AMEs
 *   Mode 2: Left-censored Tobit MLE (Olsen globally concave parameterization) + OIM SEs + AMEs
 *   Mode 3: Heckman 2-Step + exact Heckman (1979) / Greene (1981) asymptotic SEs
 *   Mode 4: Heckman Full MLE (analytical gradient + exact analytical Hessian) + OIM SEs
 *   Mode 5: Deterministic pairs bootstrap (splitmix64 integer multiplicity weights)
 *   Mode 6: Multi-specification covariate-mask sweep
 *   Mode 7: Transcendental & deep-tail accuracy probe
 *
 * Timing uses hardware CNTVCT_EL0 around compute ONLY (after mmap/copy/validation).
 */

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

/* Cody (1969) Table I & II + Laplace continued fraction for erfcx(x), x >= 0 */
static double scalar_erfcx(double x) {
    static const double A[5] = {
        3.16112374387056560e00, 1.13864154151050156e02,
        3.77485237685302021e02, 3.20937758913846947e03,
        1.85777706184603153e-1
    };
    static const double B[4] = {
        2.36012909523441209e01, 2.44024637934444173e02,
        1.28261652607737228e03, 2.84423683343917062e03
    };
    static const double C[9] = {
        5.64188496988670089e-1, 8.88314979438837594e00,
        6.61191906371416295e01, 2.98635138197400131e02,
        8.81952221241769090e02, 1.71204761263407058e03,
        2.05107837782607147e03, 1.23033935479799725e03,
        2.15311535474403846e-8
    };
    static const double D[8] = {
        1.57449261107098347e01, 1.17693950891312499e02,
        5.37181101862009858e02, 1.62138957456669019e03,
        3.29079923573345963e03, 4.36261909014324716e03,
        3.43936767414372164e03, 1.23033935480374942e03
    };
    if (x <= 0.46875) {
        double x2 = x * x;
        double p = A[4], q = 1.0;
        for (int i = 0; i < 4; ++i) {
            p = p * x2 + A[i];
            q = q * x2 + B[i];
        }
        return exp(x2) * (1.0 - x * (p / q));
    } else if (x <= 4.0) {
        double p = C[8], q = 1.0;
        for (int i = 0; i < 8; ++i) {
            p = p * x + C[i];
            q = q * x + D[i];
        }
        return p / q;
    } else {
        double cf = 0.0;
        for (int k = 36; k >= 1; --k) {
            cf = (0.5 * (double)k) / (x + cf);
        }
        return INV_SQRT_PI / (x + cf);
    }
}

static inline void norm_stats(double z, double *phi_o, double *Phi_o, double *logPhi_o, double *imr_o) {
    double az = fabs(z);
    double x = az * INV_SQRT_2;
    double ex = scalar_erfcx(x);
    double half_z2 = 0.5 * z * z;
    double ez = (half_z2 > 708.0) ? 0.0 : exp(-half_z2);
    double phi = INV_SQRT_2PI * ez;
    double Phi, logPhi, imr;
    if (z <= 0.0) {
        Phi = 0.5 * ez * ex;
        logPhi = -half_z2 - LN2_VAL + log(ex);
        imr = SQRT_2_OVER_PI / ex;
    } else {
        double q = 0.5 * ez * ex;
        Phi = 1.0 - q;
        if (q < 1e-3) {
            logPhi = -q * (1.0 + q * (0.5 + q * (1.0 / 3.0 + q * (0.25 + q * 0.2))));
        } else {
            logPhi = log(Phi);
        }
        imr = phi / Phi;
    }
    if (phi_o) *phi_o = phi;
    if (Phi_o) *Phi_o = Phi;
    if (logPhi_o) *logPhi_o = logPhi;
    if (imr_o) *imr_o = imr;
}

/* Gauss-Jordan linear solver / inverter with partial pivoting.
 * Solves A * X = B where A is n x n (destroyed) and B is n x nrhs (overwritten with X).
 * Returns 0 on success, 9 on singular/non-finite matrix. */
static int lin_solve(double *A, double *B, int n, int nrhs) {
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
            if (v > piv_abs) {
                piv_abs = v;
                piv_row = r;
            }
        }
        if (!isfinite(piv_abs) || piv_abs < piv_tol) return 9;
        if (piv_row != col) {
            for (int c = col; c < n; ++c) {
                double t = A[col * n + c];
                A[col * n + c] = A[piv_row * n + c];
                A[piv_row * n + c] = t;
            }
            for (int c = 0; c < nrhs; ++c) {
                double t = B[col * nrhs + c];
                B[col * nrhs + c] = B[piv_row * nrhs + c];
                B[piv_row * nrhs + c] = t;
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

/* ---------- Mode 0: Logit MLE ---------- */
static int fit_logit(
    const double *y, const double *X, const double *wt, int N, int K, int max_iter,
    double *beta, double *V_out, double *ame_out, double *ll_out, int *iters_out, double *eta_buf
) {
    double H[MAX_K * MAX_K], Hwork[MAX_K * MAX_K], g[MAX_K], b_try[MAX_K];
    memset(beta, 0, (size_t)K * sizeof(double));
    int it = 0;
    double ll = -1e300;
    for (it = 1; it <= max_iter; ++it) {
        memset(eta_buf, 0, (size_t)N * sizeof(double));
        for (int j = 0; j < K; ++j) {
            double bj = beta[j];
            const double *xj = X + (size_t)j * N;
            for (int i = 0; i < N; ++i) eta_buf[i] += bj * xj[i];
        }
        ll = 0.0;
        memset(g, 0, (size_t)K * sizeof(double));
        memset(H, 0, (size_t)(K * K) * sizeof(double));
        for (int i = 0; i < N; ++i) {
            double wi = wt ? wt[i] : 1.0;
            if (wi == 0.0) continue;
            double e = eta_buf[i];
            double p, lli;
            if (e <= 0.0) {
                double ee = exp(e);
                p = ee / (1.0 + ee);
                lli = y[i] * e - log(1.0 + ee);
            } else {
                double em = exp(-e);
                p = 1.0 / (1.0 + em);
                lli = (y[i] - 1.0) * e - log(1.0 + em);
            }
            ll += wi * lli;
            double r = wi * (y[i] - p);
            double h = wi * p * (1.0 - p);
            for (int j = 0; j < K; ++j) {
                double xji = X[(size_t)j * N + i];
                g[j] += r * xji;
                double hx = h * xji;
                for (int l = j; l < K; ++l) {
                    H[j * K + l] += hx * X[(size_t)l * N + i];
                }
            }
        }
        for (int j = 0; j < K; ++j)
            for (int l = j + 1; l < K; ++l)
                H[l * K + j] = H[j * K + l];

        memcpy(Hwork, H, (size_t)(K * K) * sizeof(double));
        double step[MAX_K];
        memcpy(step, g, (size_t)K * sizeof(double));
        if (lin_solve(Hwork, step, K, 1) != 0) return 9;

        double alpha = 1.0;
        int ok_ls = 0;
        for (int ls = 0; ls < 25; ++ls) {
            for (int j = 0; j < K; ++j) b_try[j] = beta[j] + alpha * step[j];
            double ll_try = 0.0;
            for (int i = 0; i < N; ++i) {
                double wi = wt ? wt[i] : 1.0;
                if (wi == 0.0) continue;
                double e = 0.0;
                for (int j = 0; j < K; ++j) e += b_try[j] * X[(size_t)j * N + i];
                double lli = (e <= 0.0) ? (y[i] * e - log(1.0 + exp(e)))
                                        : ((y[i] - 1.0) * e - log(1.0 + exp(-e)));
                ll_try += wi * lli;
            }
            if (isfinite(ll_try) && ll_try >= ll - 1e-12) {
                ok_ls = 1;
                break;
            }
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

    /* Final LL, H, AME */
    memset(eta_buf, 0, (size_t)N * sizeof(double));
    for (int j = 0; j < K; ++j) {
        double bj = beta[j];
        const double *xj = X + (size_t)j * N;
        for (int i = 0; i < N; ++i) eta_buf[i] += bj * xj[i];
    }
    ll = 0.0;
    double sum_w = 0.0, sum_dp = 0.0;
    memset(H, 0, (size_t)(K * K) * sizeof(double));
    for (int i = 0; i < N; ++i) {
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) continue;
        sum_w += wi;
        double e = eta_buf[i];
        double p, lli;
        if (e <= 0.0) {
            double ee = exp(e);
            p = ee / (1.0 + ee);
            lli = y[i] * e - log(1.0 + ee);
        } else {
            double em = exp(-e);
            p = 1.0 / (1.0 + em);
            lli = (y[i] - 1.0) * e - log(1.0 + em);
        }
        ll += wi * lli;
        double dp = p * (1.0 - p);
        sum_dp += wi * dp;
        if (V_out) {
            double h = wi * dp;
            for (int j = 0; j < K; ++j) {
                double hx = h * X[(size_t)j * N + i];
                for (int l = j; l < K; ++l)
                    H[j * K + l] += hx * X[(size_t)l * N + i];
            }
        }
    }
    if (V_out) {
        for (int j = 0; j < K; ++j)
            for (int l = j + 1; l < K; ++l)
                H[l * K + j] = H[j * K + l];
        memset(V_out, 0, (size_t)(K * K) * sizeof(double));
        for (int j = 0; j < K; ++j) V_out[j * K + j] = 1.0;
        if (lin_solve(H, V_out, K, K) != 0) return 9;
    }
    if (ame_out) {
        double m = sum_dp / sum_w;
        for (int j = 0; j < K; ++j) ame_out[j] = m * beta[j];
    }
    if (ll_out) *ll_out = ll;
    if (iters_out) *iters_out = it;
    return 0;
}

/* ---------- Mode 1: Probit MLE ---------- */
static int fit_probit(
    const double *y, const double *X, const double *wt, int N, int K, int max_iter,
    double *beta, double *V_out, double *ame_out, double *ll_out, int *iters_out, double *eta_buf
) {
    double H[MAX_K * MAX_K], Hwork[MAX_K * MAX_K], g[MAX_K], b_try[MAX_K];
    memset(beta, 0, (size_t)K * sizeof(double));
    int it = 0;
    double ll = -1e300;
    for (it = 1; it <= max_iter; ++it) {
        memset(eta_buf, 0, (size_t)N * sizeof(double));
        for (int j = 0; j < K; ++j) {
            double bj = beta[j];
            const double *xj = X + (size_t)j * N;
            for (int i = 0; i < N; ++i) eta_buf[i] += bj * xj[i];
        }
        ll = 0.0;
        memset(g, 0, (size_t)K * sizeof(double));
        memset(H, 0, (size_t)(K * K) * sizeof(double));
        for (int i = 0; i < N; ++i) {
            double wi = wt ? wt[i] : 1.0;
            if (wi == 0.0) continue;
            double q = 2.0 * y[i] - 1.0;
            double z = q * eta_buf[i];
            double lp, lam;
            norm_stats(z, NULL, NULL, &lp, &lam);
            ll += wi * lp;
            double r = wi * q * lam;
            double h = wi * lam * (lam + z);
            for (int j = 0; j < K; ++j) {
                double xji = X[(size_t)j * N + i];
                g[j] += r * xji;
                double hx = h * xji;
                for (int l = j; l < K; ++l)
                    H[j * K + l] += hx * X[(size_t)l * N + i];
            }
        }
        for (int j = 0; j < K; ++j)
            for (int l = j + 1; l < K; ++l)
                H[l * K + j] = H[j * K + l];

        memcpy(Hwork, H, (size_t)(K * K) * sizeof(double));
        double step[MAX_K];
        memcpy(step, g, (size_t)K * sizeof(double));
        if (lin_solve(Hwork, step, K, 1) != 0) return 9;

        double alpha = 1.0;
        int ok_ls = 0;
        for (int ls = 0; ls < 25; ++ls) {
            for (int j = 0; j < K; ++j) b_try[j] = beta[j] + alpha * step[j];
            double ll_try = 0.0;
            for (int i = 0; i < N; ++i) {
                double wi = wt ? wt[i] : 1.0;
                if (wi == 0.0) continue;
                double e = 0.0;
                for (int j = 0; j < K; ++j) e += b_try[j] * X[(size_t)j * N + i];
                double q = 2.0 * y[i] - 1.0;
                double lp;
                norm_stats(q * e, NULL, NULL, &lp, NULL);
                ll_try += wi * lp;
            }
            if (isfinite(ll_try) && ll_try >= ll - 1e-12) {
                ok_ls = 1;
                break;
            }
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

    memset(eta_buf, 0, (size_t)N * sizeof(double));
    for (int j = 0; j < K; ++j) {
        double bj = beta[j];
        const double *xj = X + (size_t)j * N;
        for (int i = 0; i < N; ++i) eta_buf[i] += bj * xj[i];
    }
    ll = 0.0;
    double sum_w = 0.0, sum_phi = 0.0;
    memset(H, 0, (size_t)(K * K) * sizeof(double));
    for (int i = 0; i < N; ++i) {
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) continue;
        sum_w += wi;
        double e = eta_buf[i];
        double q = 2.0 * y[i] - 1.0;
        double z = q * e;
        double phi, lp, lam;
        norm_stats(z, &phi, NULL, &lp, &lam);
        ll += wi * lp;
        sum_phi += wi * phi;
        if (V_out) {
            double h = wi * lam * (lam + z);
            for (int j = 0; j < K; ++j) {
                double hx = h * X[(size_t)j * N + i];
                for (int l = j; l < K; ++l)
                    H[j * K + l] += hx * X[(size_t)l * N + i];
            }
        }
    }
    if (V_out) {
        for (int j = 0; j < K; ++j)
            for (int l = j + 1; l < K; ++l)
                H[l * K + j] = H[j * K + l];
        memset(V_out, 0, (size_t)(K * K) * sizeof(double));
        for (int j = 0; j < K; ++j) V_out[j * K + j] = 1.0;
        if (lin_solve(H, V_out, K, K) != 0) return 9;
    }
    if (ame_out) {
        double m = sum_phi / sum_w;
        for (int j = 0; j < K; ++j) ame_out[j] = m * beta[j];
    }
    if (ll_out) *ll_out = ll;
    if (iters_out) *iters_out = it;
    return 0;
}

/* ---------- Mode 2: Tobit MLE (Olsen parameterization, ll=0) ---------- */
static int fit_tobit(
    const double *y, const double *X, const double *wt, int N, int K, int max_iter,
    double *beta_out, double *sigma_out, double *se_beta_out, double *se_sigma_out,
    double *se_var_out, double *ame_out, double *ll_out, int *iters_out, double *eta_buf
) {
    int P = K + 1;
    double XtX[MAX_K * MAX_K], Xty[MAX_K];
    memset(XtX, 0, (size_t)(K * K) * sizeof(double));
    memset(Xty, 0, (size_t)K * sizeof(double));
    double sum_w = 0.0;
    for (int i = 0; i < N; ++i) {
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) continue;
        sum_w += wi;
        for (int j = 0; j < K; ++j) {
            double wx = wi * X[(size_t)j * N + i];
            Xty[j] += wx * y[i];
            for (int l = j; l < K; ++l)
                XtX[j * K + l] += wx * X[(size_t)l * N + i];
        }
    }
    for (int j = 0; j < K; ++j)
        for (int l = j + 1; l < K; ++l)
            XtX[l * K + j] = XtX[j * K + l];
    if (lin_solve(XtX, Xty, K, 1) != 0) return 9;

    double rss = 0.0;
    for (int i = 0; i < N; ++i) {
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) continue;
        double e = y[i];
        for (int j = 0; j < K; ++j) e -= Xty[j] * X[(size_t)j * N + i];
        rss += wi * e * e;
    }
    double s0 = sqrt(fmax(rss / sum_w, 1e-8));
    double theta[MAX_K];
    for (int j = 0; j < K; ++j) theta[j] = Xty[j] / s0;
    double h = 1.0 / s0;

    double H[(MAX_K + 1) * (MAX_K + 1)], Hwork[(MAX_K + 1) * (MAX_K + 1)];
    double g[MAX_K + 1], step[MAX_K + 1];
    int it = 0;
    double ll = -1e300;
    for (it = 1; it <= max_iter; ++it) {
        memset(eta_buf, 0, (size_t)N * sizeof(double));
        for (int j = 0; j < K; ++j) {
            double tj = theta[j];
            const double *xj = X + (size_t)j * N;
            for (int i = 0; i < N; ++i) eta_buf[i] += tj * xj[i];
        }
        ll = 0.0;
        memset(g, 0, (size_t)P * sizeof(double));
        memset(H, 0, (size_t)(P * P) * sizeof(double));
        double inv_h = 1.0 / h;
        double inv_h2 = inv_h * inv_h;
        double lnh = log(h);
        for (int i = 0; i < N; ++i) {
            double wi = wt ? wt[i] : 1.0;
            if (wi == 0.0) continue;
            double eta = eta_buf[i];
            if (y[i] <= 0.0) {
                double lp, r;
                norm_stats(-eta, NULL, NULL, &lp, &r);
                ll += wi * lp;
                double d = r * (r - eta);
                for (int j = 0; j < K; ++j) {
                    double xji = X[(size_t)j * N + i];
                    g[j] -= wi * r * xji;
                    double dx = wi * d * xji;
                    for (int l = j; l < K; ++l)
                        H[j * P + l] += dx * X[(size_t)l * N + i];
                }
            } else {
                double yi = y[i];
                double e = h * yi - eta;
                ll += wi * (-HALF_LOG_2PI + lnh - 0.5 * e * e);
                g[K] += wi * (inv_h - e * yi);
                H[K * P + K] += wi * (inv_h2 + yi * yi);
                for (int j = 0; j < K; ++j) {
                    double xji = X[(size_t)j * N + i];
                    g[j] += wi * e * xji;
                    H[j * P + K] -= wi * yi * xji;
                    double wx = wi * xji;
                    for (int l = j; l < K; ++l)
                        H[j * P + l] += wx * X[(size_t)l * N + i];
                }
            }
        }
        for (int j = 0; j < P; ++j)
            for (int l = j + 1; l < P; ++l)
                H[l * P + j] = H[j * P + l];

        memcpy(Hwork, H, (size_t)(P * P) * sizeof(double));
        memcpy(step, g, (size_t)P * sizeof(double));
        if (lin_solve(Hwork, step, P, 1) != 0) return 9;

        double alpha = 1.0;
        while (h + alpha * step[K] <= 0.0 && alpha > 1e-12) alpha *= 0.5;
        int ok_ls = 0;
        for (int ls = 0; ls < 25; ++ls) {
            double h_try = h + alpha * step[K];
            if (h_try <= 0.0) { alpha *= 0.5; continue; }
            double lnh_try = log(h_try);
            double ll_try = 0.0;
            for (int i = 0; i < N; ++i) {
                double wi = wt ? wt[i] : 1.0;
                if (wi == 0.0) continue;
                double eta = 0.0;
                for (int j = 0; j < K; ++j)
                    eta += (theta[j] + alpha * step[j]) * X[(size_t)j * N + i];
                if (y[i] <= 0.0) {
                    double lp;
                    norm_stats(-eta, NULL, NULL, &lp, NULL);
                    ll_try += wi * lp;
                } else {
                    double e = h_try * y[i] - eta;
                    ll_try += wi * (-HALF_LOG_2PI + lnh_try - 0.5 * e * e);
                }
            }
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

    /* Final LL, H, AME, and delta-method covariance in (beta, sigma^2) */
    memset(eta_buf, 0, (size_t)N * sizeof(double));
    for (int j = 0; j < K; ++j) {
        double tj = theta[j];
        const double *xj = X + (size_t)j * N;
        for (int i = 0; i < N; ++i) eta_buf[i] += tj * xj[i];
    }
    ll = 0.0;
    double sum_Phi = 0.0;
    double inv_h = 1.0 / h;
    double inv_h2 = inv_h * inv_h;
    double lnh = log(h);
    memset(H, 0, (size_t)(P * P) * sizeof(double));
    for (int i = 0; i < N; ++i) {
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) continue;
        double eta = eta_buf[i];
        if (y[i] <= 0.0) {
            double Phi_neg, lp, r;
            norm_stats(-eta, NULL, &Phi_neg, &lp, &r);
            sum_Phi += wi * (1.0 - Phi_neg);
            ll += wi * lp;
            if (se_beta_out) {
                double d = r * (r - eta);
                for (int j = 0; j < K; ++j) {
                    double dx = wi * d * X[(size_t)j * N + i];
                    for (int l = j; l < K; ++l)
                        H[j * P + l] += dx * X[(size_t)l * N + i];
                }
            }
        } else {
            double Phi_eta;
            norm_stats(eta, NULL, &Phi_eta, NULL, NULL);
            sum_Phi += wi * Phi_eta;
            double yi = y[i];
            double e = h * yi - eta;
            ll += wi * (-HALF_LOG_2PI + lnh - 0.5 * e * e);
            if (se_beta_out) {
                H[K * P + K] += wi * (inv_h2 + yi * yi);
                for (int j = 0; j < K; ++j) {
                    double wx = wi * X[(size_t)j * N + i];
                    H[j * P + K] -= wx * yi;
                    for (int l = j; l < K; ++l)
                        H[j * P + l] += wx * X[(size_t)l * N + i];
                }
            }
        }
    }
    double sig = inv_h;
    for (int j = 0; j < K; ++j) beta_out[j] = theta[j] * sig;
    *sigma_out = sig;
    if (ame_out) {
        double m = sum_Phi / sum_w;
        for (int j = 0; j < K; ++j) ame_out[j] = m * beta_out[j];
    }
    if (se_beta_out) {
        for (int j = 0; j < P; ++j)
            for (int l = j + 1; l < P; ++l)
                H[l * P + j] = H[j * P + l];
        double Vth[(MAX_K + 1) * (MAX_K + 1)];
        memset(Vth, 0, (size_t)(P * P) * sizeof(double));
        for (int j = 0; j < P; ++j) Vth[j * P + j] = 1.0;
        if (lin_solve(H, Vth, P, P) != 0) return 9;
        /* J = [[sig*I, -sig*beta], [0, -2*sig^3]] */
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
    if (ll_out) *ll_out = ll;
    if (iters_out) *iters_out = it;
    return 0;
}

/* ---------- Mode 3: Heckman 2-Step (exact Heckman-Greene SEs) ---------- */
static int fit_heckman_2step(
    const double *s, const double *y, const double *X, const double *Z, const double *wt,
    int N, int K1, int K2, int max_iter,
    double *th2_out, double *se_th2_out, double *gamma_out, double *se_gamma_out,
    double *rho_out, double *sigma_out, int *iters_out,
    double *eta_buf, double *lam_buf, double *del_buf
) {
    double Vg[MAX_K * MAX_K];
    int rc = fit_probit(s, Z, wt, N, K2, max_iter, gamma_out, se_th2_out ? Vg : NULL, NULL, NULL, iters_out, eta_buf);
    if (rc != 0) return rc;
    if (se_gamma_out) {
        for (int j = 0; j < K2; ++j) {
            double vg = Vg[j * K2 + j];
            if (!isfinite(vg) || vg <= 0.0) return 9;
            se_gamma_out[j] = sqrt(vg);
        }
    }

    int M2 = K1 + 1;
    double WtW[(MAX_K + 1) * (MAX_K + 1)], Wty[MAX_K + 1];
    memset(WtW, 0, (size_t)(M2 * M2) * sizeof(double));
    memset(Wty, 0, (size_t)M2 * sizeof(double));
    double n1_w = 0.0, sum_del = 0.0;
    for (int i = 0; i < N; ++i) {
        if (s[i] <= 0.5) { lam_buf[i] = 0.0; del_buf[i] = 0.0; continue; }
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) { lam_buf[i] = 0.0; del_buf[i] = 0.0; continue; }
        double zg = eta_buf[i];
        double lam;
        norm_stats(zg, NULL, NULL, NULL, &lam);
        double del = lam * (lam + zg);
        lam_buf[i] = lam;
        del_buf[i] = del;
        n1_w += wi;
        sum_del += wi * del;
        double wrow[MAX_K + 1];
        for (int j = 0; j < K1; ++j) wrow[j] = X[(size_t)j * N + i];
        wrow[K1] = lam;
        for (int j = 0; j < M2; ++j) {
            double wj = wi * wrow[j];
            Wty[j] += wj * y[i];
            for (int l = j; l < M2; ++l)
                WtW[j * M2 + l] += wj * wrow[l];
        }
    }
    if (n1_w <= (double)M2) return 9;
    for (int j = 0; j < M2; ++j)
        for (int l = j + 1; l < M2; ++l)
            WtW[l * M2 + j] = WtW[j * M2 + l];

    double A[(MAX_K + 1) * (MAX_K + 1)];
    memset(A, 0, (size_t)(M2 * M2) * sizeof(double));
    for (int j = 0; j < M2; ++j) A[j * M2 + j] = 1.0;
    if (lin_solve(WtW, A, M2, M2) != 0) return 9;

    for (int j = 0; j < M2; ++j) {
        double acc = 0.0;
        for (int l = 0; l < M2; ++l) acc += A[j * M2 + l] * Wty[l];
        th2_out[j] = acc;
    }

    double rss = 0.0;
    for (int i = 0; i < N; ++i) {
        if (s[i] <= 0.5) continue;
        double wi = wt ? wt[i] : 1.0;
        if (wi == 0.0) continue;
        double pred = th2_out[K1] * lam_buf[i];
        for (int j = 0; j < K1; ++j) pred += th2_out[j] * X[(size_t)j * N + i];
        double e = y[i] - pred;
        rss += wi * e * e;
    }
    double blam = th2_out[K1];
    double sig2 = rss / n1_w + (sum_del / n1_w) * blam * blam;
    double sig = sqrt(fmax(sig2, 1e-18));
    double rho = blam / sig;
    if (rho_out) *rho_out = rho;
    if (sigma_out) *sigma_out = sig;

    if (se_th2_out) {
        double rho_c = fmax(-1.0, fmin(1.0, rho));
        double rho2 = rho_c * rho_c;
        double C[(MAX_K + 1) * (MAX_K + 1)], M[(MAX_K + 1) * MAX_K];
        memset(C, 0, (size_t)(M2 * M2) * sizeof(double));
        memset(M, 0, (size_t)(M2 * K2) * sizeof(double));
        for (int i = 0; i < N; ++i) {
            if (s[i] <= 0.5) continue;
            double wi = wt ? wt[i] : 1.0;
            if (wi == 0.0) continue;
            double del = del_buf[i];
            double di = 1.0 - rho2 * del;
            double wrow[MAX_K + 1];
            for (int j = 0; j < K1; ++j) wrow[j] = X[(size_t)j * N + i];
            wrow[K1] = lam_buf[i];
            for (int j = 0; j < M2; ++j) {
                double wdi = wi * di * wrow[j];
                for (int l = j; l < M2; ++l)
                    C[j * M2 + l] += wdi * wrow[l];
                double wdel = wi * del * wrow[j];
                for (int k = 0; k < K2; ++k)
                    M[j * K2 + k] += wdel * Z[(size_t)k * N + i];
            }
        }
        for (int j = 0; j < M2; ++j)
            for (int l = j + 1; l < M2; ++l)
                C[l * M2 + j] = C[j * M2 + l];

        /* MV = M * Vg (M2 x K2), then C += rho2 * MV * M' */
        double MV[(MAX_K + 1) * MAX_K];
        for (int j = 0; j < M2; ++j) {
            for (int k = 0; k < K2; ++k) {
                double acc = 0.0;
                for (int r = 0; r < K2; ++r) acc += M[j * K2 + r] * Vg[r * K2 + k];
                MV[j * K2 + k] = acc;
            }
        }
        for (int j = 0; j < M2; ++j) {
            for (int l = 0; l < M2; ++l) {
                double q = 0.0;
                for (int k = 0; k < K2; ++k) q += MV[j * K2 + k] * M[l * K2 + k];
                C[j * M2 + l] += rho2 * q;
            }
        }
        /* V2s = sig2 * A * C * A */
        double AC[(MAX_K + 1) * (MAX_K + 1)];
        for (int j = 0; j < M2; ++j) {
            for (int l = 0; l < M2; ++l) {
                double acc = 0.0;
                for (int r = 0; r < M2; ++r) acc += A[j * M2 + r] * C[r * M2 + l];
                AC[j * M2 + l] = acc;
            }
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

/* ---------- Mode 4: Heckman Full MLE (Exact Analytical Gradient & Hessian) ---------- */
static void heckman_mle_eval(
    const double *s, const double *y, const double *X, const double *Z,
    int N, int K1, int K2, const double *psi,
    double *ll_out, double *grad, double *negH
) {
    int P = K1 + K2 + 2;
    int idx_a = K1 + K2;
    int idx_t = K1 + K2 + 1;
    const double *b = psi;
    const double *g = psi + K1;
    double alpha = psi[idx_a];
    double tau = psi[idx_t];
    double ea = exp(alpha), ema = exp(-alpha);
    double a = 0.5 * (ea - ema); /* sinh(alpha) */
    double c = 0.5 * (ea + ema); /* cosh(alpha) */
    double h = exp(-tau);        /* 1/sigma */

    double ll = 0.0;
    if (grad) memset(grad, 0, (size_t)P * sizeof(double));
    if (negH) memset(negH, 0, (size_t)(P * P) * sizeof(double));

    for (int i = 0; i < N; ++i) {
        double zg = 0.0;
        for (int k = 0; k < K2; ++k) zg += g[k] * Z[(size_t)k * N + i];
        if (s[i] <= 0.5) {
            double lp, r0;
            norm_stats(-zg, NULL, NULL, &lp, &r0);
            ll += lp;
            if (grad) {
                for (int k = 0; k < K2; ++k) grad[K1 + k] -= r0 * Z[(size_t)k * N + i];
            }
            if (negH) {
                double d0 = r0 * (r0 - zg);
                for (int k = 0; k < K2; ++k) {
                    double dz = d0 * Z[(size_t)k * N + i];
                    for (int m = k; m < K2; ++m)
                        negH[(K1 + k) * P + (K1 + m)] += dz * Z[(size_t)m * N + i];
                }
            }
        } else {
            double xb = 0.0;
            for (int j = 0; j < K1; ++j) xb += b[j] * X[(size_t)j * N + i];
            double u = h * (y[i] - xb);
            double w = c * zg + a * u;
            double lp, r1;
            norm_stats(w, NULL, NULL, &lp, &r1);
            ll += -HALF_LOG_2PI - tau - 0.5 * u * u + lp;
            if (!grad && !negH) continue;
            double dw_da = a * zg + c * u;
            double hu_ar = h * (u - a * r1);
            if (grad) {
                for (int j = 0; j < K1; ++j) grad[j] += hu_ar * X[(size_t)j * N + i];
                for (int k = 0; k < K2; ++k) grad[K1 + k] += (c * r1) * Z[(size_t)k * N + i];
                grad[idx_a] += r1 * dw_da;
                grad[idx_t] += -1.0 + u * u - a * r1 * u;
            }
            if (negH) {
                double d1 = r1 * (r1 + w);
                double ju_b = -h;
                double ju_t = -u;
                double jw_b = -a * h;
                double jw_g = c;
                double jw_a = dw_da;
                double jw_t = -a * u;

                double bb_c = ju_b * ju_b + d1 * jw_b * jw_b;
                double bg_c = d1 * jw_b * jw_g;
                double ba_c = d1 * jw_b * jw_a + c * h * r1;
                double bt_c = ju_b * ju_t + d1 * jw_b * jw_t + hu_ar;
                double gg_c = d1 * jw_g * jw_g;
                double ga_c = d1 * jw_g * jw_a - a * r1;
                double gt_c = d1 * jw_g * jw_t;

                for (int j = 0; j < K1; ++j) {
                    double xj = X[(size_t)j * N + i];
                    for (int l = j; l < K1; ++l)
                        negH[j * P + l] += bb_c * xj * X[(size_t)l * N + i];
                    for (int k = 0; k < K2; ++k)
                        negH[j * P + (K1 + k)] += bg_c * xj * Z[(size_t)k * N + i];
                    negH[j * P + idx_a] += ba_c * xj;
                    negH[j * P + idx_t] += bt_c * xj;
                }
                for (int k = 0; k < K2; ++k) {
                    double zk = Z[(size_t)k * N + i];
                    for (int m = k; m < K2; ++m)
                        negH[(K1 + k) * P + (K1 + m)] += gg_c * zk * Z[(size_t)m * N + i];
                    negH[(K1 + k) * P + idx_a] += ga_c * zk;
                    negH[(K1 + k) * P + idx_t] += gt_c * zk;
                }
                negH[idx_a * P + idx_a] += d1 * jw_a * jw_a - r1 * w;
                negH[idx_a * P + idx_t] += d1 * jw_a * jw_t + c * r1 * u;
                negH[idx_t * P + idx_t] += ju_t * ju_t + d1 * jw_t * jw_t + (u * u - a * r1 * u);
            }
        }
    }
    if (negH) {
        for (int j = 0; j < P; ++j)
            for (int l = j + 1; l < P; ++l)
                negH[l * P + j] = negH[j * P + l];
    }
    *ll_out = ll;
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

static int fit_heckman_mle(
    const double *s, const double *y, const double *X, const double *Z,
    int N, int K1, int K2, int max_iter,
    double *psi_out, double *se_out, double *ll_out, int *iters_out,
    double *eta_buf, double *lam_buf, double *del_buf
) {
    int P = K1 + K2 + 2;
    double th2[MAX_K + 1], gamma1[MAX_K], rho2s = 0.0, sig2s = 1.0;
    int rc = fit_heckman_2step(s, y, X, Z, NULL, N, K1, K2, max_iter, th2, NULL, gamma1, NULL, &rho2s, &sig2s, NULL, eta_buf, lam_buf, del_buf);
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
        heckman_mle_eval(s, y, X, Z, N, K1, K2, psi_out, &ll, grad, negH);
        memcpy(Hwork, negH, (size_t)(P * P) * sizeof(double));
        memcpy(step, grad, (size_t)P * sizeof(double));
        int need_lm = (lin_solve(Hwork, step, P, 1) != 0);
        double dir = 0.0;
        if (!need_lm) {
            for (int j = 0; j < P; ++j) dir += grad[j] * step[j];
            if (!isfinite(dir) || dir < 0.0) need_lm = 1;
        }
        if (need_lm) {
            /* Levenberg-Marquardt damping if singular or non-convex region */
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
            if (fabs(p_try[K1 + K2]) > 8.0 || fabs(p_try[K1 + K2 + 1]) > 20.0) {
                alpha *= 0.5;
                continue;
            }
            double ll_try = -1e300;
            heckman_mle_eval(s, y, X, Z, N, K1, K2, p_try, &ll_try, NULL, NULL);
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

    heckman_mle_eval(s, y, X, Z, N, K1, K2, psi_out, &ll, grad, negH);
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
    uint64_t mode   = hdr[1];
    uint64_t N      = hdr[2];
    uint64_t K1     = hdr[3];
    uint64_t K2     = hdr[4];
    uint64_t flags  = hdr[5];
    uint64_t n_reps = hdr[6];
    uint64_t seed   = hdr[7];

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
    if (mode == 0 || mode == 1 || mode == 2 || (mode == 5 && flags <= 2)) {
        expected += 8ULL * N * (1ULL + K1);
    } else if (mode == 3 || mode == 4 || (mode == 5 && flags == 3)) {
        expected += 8ULL * N * (2ULL + K1 + K2);
    } else if (mode == 6) {
        expected += 8ULL * N * (1ULL + K1) + 8ULL * n_reps;
    } else {
        expected += 8ULL * N;
    }
    if (file_size < expected) return 3;

    const double *payload = (const double *)((const uint8_t *)in_map + 64);
    /* Validate finite inputs (and domain constraints) before timing */
    if (mode == 0 || mode == 1 || mode == 2 || (mode == 5 && flags <= 2) || mode == 6) {
        uint64_t nf = N * (1ULL + K1);
        for (uint64_t i = 0; i < nf; ++i) if (!isfinite(payload[i])) return 8;
        uint64_t sub = (mode == 5 || mode == 6) ? flags : mode;
        if (sub == 0 || sub == 1) {
            for (uint64_t i = 0; i < N; ++i)
                if (payload[i] != 0.0 && payload[i] != 1.0) return 8;
        } else if (sub == 2) {
            for (uint64_t i = 0; i < N; ++i)
                if (payload[i] < 0.0) return 8;
        }
    } else if (mode == 3 || mode == 4 || (mode == 5 && flags == 3)) {
        uint64_t nf = N * (2ULL + K1 + K2);
        for (uint64_t i = 0; i < nf; ++i) if (!isfinite(payload[i])) return 8;
        for (uint64_t i = 0; i < N; ++i)
            if (payload[i] != 0.0 && payload[i] != 1.0) return 8;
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
    if ((10ULL + 2ULL * K1 + K2) * N * sizeof(double) > 0x80000000ULL) return 3;

    /* Pre-allocate scratch & output buffers BEFORE compute timer */
    double *eta_buf = (double *)malloc((size_t)N * sizeof(double));
    double *lam_buf = (double *)malloc((size_t)N * sizeof(double));
    double *del_buf = (double *)malloc((size_t)N * sizeof(double));
    double *wt_buf  = (double *)malloc((size_t)N * sizeof(double));
    double *Xsub    = (double *)malloc((size_t)(N * (K1 ? K1 : 1)) * sizeof(double));
    if (!eta_buf || !lam_buf || !del_buf || !wt_buf || !Xsub) return 6;

    uint64_t n_out_f64 = 0;
    if (mode == 0 || mode == 1) n_out_f64 = 3 * K1;
    else if (mode == 2) n_out_f64 = 3 * K1 + 4;
    else if (mode == 3) n_out_f64 = 2 * (K1 + 1) + 2 * K2 + 3;
    else if (mode == 4) n_out_f64 = 2 * (K1 + K2 + 2) + 3;
    else if (mode == 5) {
        uint64_t pout = (flags <= 1) ? K1 : (K1 + 1);
        n_out_f64 = 2 * pout + n_reps * pout;
    } else if (mode == 6) n_out_f64 = 4 * n_reps;
    else n_out_f64 = 6 * N;

    size_t out_bytes = 64 + (size_t)n_out_f64 * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) return 6;
    double *out_f = (double *)(out_buf + 64);

    int rc = 0, iters = 0;
    double ll = 0.0;

    uint64_t t0 = read_cntvct();
    if (mode == 0) {
        const double *y = payload, *X = payload + N;
        double V[MAX_K * MAX_K];
        rc = fit_logit(y, X, NULL, (int)N, (int)K1, max_iter, out_f, V, out_f + 2 * K1, &ll, &iters, eta_buf);
        if (rc == 0) {
            for (uint64_t j = 0; j < K1; ++j) {
                double v = V[j * K1 + j];
                if (!isfinite(v) || v <= 0.0) { rc = 9; break; }
                out_f[K1 + j] = sqrt(v);
            }
        }
    } else if (mode == 1) {
        const double *y = payload, *X = payload + N;
        double V[MAX_K * MAX_K];
        rc = fit_probit(y, X, NULL, (int)N, (int)K1, max_iter, out_f, V, out_f + 2 * K1, &ll, &iters, eta_buf);
        if (rc == 0) {
            for (uint64_t j = 0; j < K1; ++j) {
                double v = V[j * K1 + j];
                if (!isfinite(v) || v <= 0.0) { rc = 9; break; }
                out_f[K1 + j] = sqrt(v);
            }
        }
    } else if (mode == 2) {
        const double *y = payload, *X = payload + N;
        double sig = 0.0, se_s = 0.0, se_v = 0.0;
        rc = fit_tobit(y, X, NULL, (int)N, (int)K1, max_iter, out_f, &sig, out_f + K1, &se_s, &se_v, out_f + 2 * K1, &ll, &iters, eta_buf);
        out_f[3 * K1 + 0] = sig;
        out_f[3 * K1 + 1] = se_s;
        out_f[3 * K1 + 2] = sig * sig;
        out_f[3 * K1 + 3] = se_v;
    } else if (mode == 3) {
        const double *s = payload, *y = payload + N, *X = payload + 2 * N, *Z = payload + (2 + K1) * N;
        double rho = 0.0, sig = 0.0;
        uint64_t M2 = K1 + 1;
        rc = fit_heckman_2step(s, y, X, Z, NULL, (int)N, (int)K1, (int)K2, max_iter,
                               out_f, out_f + M2, out_f + 2 * M2, out_f + 2 * M2 + K2,
                               &rho, &sig, &iters, eta_buf, lam_buf, del_buf);
        out_f[2 * M2 + 2 * K2 + 0] = rho;
        out_f[2 * M2 + 2 * K2 + 1] = sig;
        out_f[2 * M2 + 2 * K2 + 2] = out_f[K1];
    } else if (mode == 4) {
        const double *s = payload, *y = payload + N, *X = payload + 2 * N, *Z = payload + (2 + K1) * N;
        uint64_t P = K1 + K2 + 2;
        rc = fit_heckman_mle(s, y, X, Z, (int)N, (int)K1, (int)K2, max_iter,
                             out_f, out_f + P, &ll, &iters, eta_buf, lam_buf, del_buf);
        if (rc == 0) {
            double rho = tanh(out_f[K1 + K2]);
            double sig = exp(out_f[K1 + K2 + 1]);
            out_f[2 * P + 0] = rho;
            out_f[2 * P + 1] = sig;
            out_f[2 * P + 2] = rho * sig;
        }
    } else if (mode == 5) {
        uint64_t rng = seed ? seed : 20261224ULL;
        uint64_t pout = (flags <= 1) ? K1 : (K1 + 1);
        double *draws = out_f + 2 * pout;
        double sum[MAX_K + 1], sum2[MAX_K + 1];
        memset(sum, 0, sizeof(sum));
        memset(sum2, 0, sizeof(sum2));
        int ok = 0;
        for (uint64_t b = 0; b < n_reps; ++b) {
            memset(wt_buf, 0, (size_t)N * sizeof(double));
            for (uint64_t i = 0; i < N; ++i) {
                uint64_t idx = splitmix64(&rng) % N;
                wt_buf[idx] += 1.0;
            }
            double est[MAX_K + 1];
            int brc = 0;
            if (flags == 0) {
                brc = fit_logit(payload, payload + N, wt_buf, (int)N, (int)K1, 60, est, NULL, NULL, NULL, NULL, eta_buf);
            } else if (flags == 1) {
                brc = fit_probit(payload, payload + N, wt_buf, (int)N, (int)K1, 60, est, NULL, NULL, NULL, NULL, eta_buf);
            } else if (flags == 2) {
                double sig = 0.0;
                brc = fit_tobit(payload, payload + N, wt_buf, (int)N, (int)K1, 60, est, &sig, NULL, NULL, NULL, NULL, NULL, NULL, eta_buf);
                est[K1] = sig;
            } else {
                const double *s = payload, *y = payload + N, *X = payload + 2 * N, *Z = payload + (2 + K1) * N;
                double gamma1[MAX_K];
                brc = fit_heckman_2step(s, y, X, Z, wt_buf, (int)N, (int)K1, (int)K2, 60,
                                        est, NULL, gamma1, NULL, NULL, NULL, NULL, eta_buf, lam_buf, del_buf);
            }
            if (brc == 0) {
                for (uint64_t j = 0; j < pout; ++j) {
                    draws[b * pout + j] = est[j];
                    sum[j] += est[j];
                    sum2[j] += est[j] * est[j];
                }
                ++ok;
            } else {
                for (uint64_t j = 0; j < pout; ++j) draws[b * pout + j] = NAN;
            }
        }
        iters = ok;
        if (ok < 2) { rc = 9; }
        else {
            double fn = (double)ok;
            for (uint64_t j = 0; j < pout; ++j) {
                double m = sum[j] / fn;
                double v = (sum2[j] - fn * m * m) / (fn - 1.0);
                out_f[j] = m;
                out_f[pout + j] = sqrt(fmax(v, 0.0));
            }
        }
    } else if (mode == 6) {
        const double *y = payload, *X = payload + N;
        const uint64_t *masks = (const uint64_t *)(payload + N * (1ULL + K1));
        double lnN = log((double)N);
        int ok = 0;
        for (uint64_t sp = 0; sp < n_reps; ++sp) {
            uint64_t mask = masks[sp];
            int ks = 0;
            for (uint64_t j = 0; j < K1; ++j) {
                if (mask & (1ULL << j)) {
                    memcpy(Xsub + (size_t)ks * N, X + (size_t)j * N, (size_t)N * sizeof(double));
                    ++ks;
                }
            }
            if (ks == 0) { rc = 3; break; }
            double est[MAX_K], sig = 0.0, sll = 0.0;
            int src = 0;
            if (flags == 0) src = fit_logit(y, Xsub, NULL, (int)N, ks, 100, est, NULL, NULL, &sll, NULL, eta_buf);
            else if (flags == 1) src = fit_probit(y, Xsub, NULL, (int)N, ks, 100, est, NULL, NULL, &sll, NULL, eta_buf);
            else src = fit_tobit(y, Xsub, NULL, (int)N, ks, 100, est, &sig, NULL, NULL, NULL, NULL, &sll, NULL, eta_buf);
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
        for (uint64_t i = 0; i < N; ++i) {
            double z = payload[i];
            double phi, Phi, lp, imr;
            norm_stats(z, &phi, &Phi, &lp, &imr);
            out_f[i * 6 + 0] = (z < -708.0) ? 0.0 : exp(fmin(z, 709.0));
            out_f[i * 6 + 1] = log(fabs(z) + 1e-6);
            out_f[i * 6 + 2] = phi;
            out_f[i * 6 + 3] = Phi;
            out_f[i * 6 + 4] = lp;
            out_f[i * 6 + 5] = imr;
        }
    }
    uint64_t t1 = read_cntvct();
    if (rc != 0) return rc;

    uint64_t *oh = (uint64_t *)out_buf;
    oh[0] = MAGIC_OUT;
    oh[1] = mode;
    oh[2] = 0;
    oh[3] = (uint64_t)iters;
    oh[4] = t1 - t0;
    oh[5] = read_cntfrq();
    memcpy(oh + 6, &ll, sizeof(double));
    oh[7] = n_out_f64;

    int wrc = write_all(argv[2], out_buf, out_bytes);
    free(out_buf);
    free(eta_buf);
    free(lam_buf);
    free(del_buf);
    free(wt_buf);
    free(Xsub);
    munmap(in_map, file_size);
    return wrc;
}
