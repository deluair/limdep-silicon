"""Interleaved 4-way benchmark & publication figure for limdep-silicon.

Compares:
  1. ARM64 NEON (`dist/limdep_arm64`, raw Mach-O, zero libc/libm)
  2. NEON-C (`baselines/c/limdep_c_simd`, clang -O3 -mcpu=native <arm_neon.h>)
  3. Scalar C + libm (`baselines/c/limdep_c`, clang -O3 -mcpu=native -lm)
  4. Python (`statsmodels` + `scipy` / `numpy`)

Writes exact receipts to `data/benchmark_results.json` and renders
`assets/limdep_benchmark.png` for visual verification.
"""

from __future__ import annotations

import json
import math
import pathlib
import platform
import statistics
import subprocess
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy.special import erfcx, log_ndtr, ndtr

from silicon.protocol import (
    MODE_BOOTSTRAP,
    MODE_HECKMAN_2STEP,
    MODE_HECKMAN_MLE,
    MODE_LOGIT,
    MODE_PROBIT,
    MODE_TOBIT,
    MROZ_HECK_X_COLS,
    MROZ_HECK_Z_COLS,
    MROZ_X_COLS,
    design_matrix,
    load_mroz,
    pack_heckman,
    pack_multispec,
    pack_probe,
    pack_single,
    run_binary,
    unpack_output,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "limdep_arm64"
C_SIMD_BIN = ROOT / "baselines" / "c" / "limdep_c_simd"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "limdep_c"
OUT_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "limdep_benchmark.png"

INV_SQRT_2 = 1.0 / math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _imr_py(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    neg = z <= 0.0
    out[neg] = SQRT_2_OVER_PI / erfcx(-z[neg] * INV_SQRT_2)
    out[~neg] = (INV_SQRT_2PI * np.exp(-0.5 * z[~neg] ** 2)) / ndtr(z[~neg])
    return out


def _py_logit(y: np.ndarray, X: np.ndarray) -> None:
    res = sm.Logit(y, X).fit(disp=False, method="newton", tol=1e-12)
    _ = res.bse
    _ = res.get_margeff().margeff


def _py_probit(y: np.ndarray, X: np.ndarray) -> None:
    res = sm.Probit(y, X).fit(disp=False, method="newton", tol=1e-12)
    _ = res.bse
    _ = res.get_margeff().margeff


def _py_probit_weighted(y: np.ndarray, X: np.ndarray, w: np.ndarray) -> np.ndarray:
    b = np.zeros(X.shape[1])
    q = 2.0 * y - 1.0
    for _ in range(60):
        z = q * (X @ b)
        lam = _imr_py(z)
        g = X.T @ (w * q * lam)
        H = X.T @ ((w * lam * (lam + z))[:, None] * X)
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def _py_logit_weighted(y: np.ndarray, X: np.ndarray, w: np.ndarray) -> np.ndarray:
    b = np.zeros(X.shape[1])
    for _ in range(60):
        eta = X @ b
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))
        g = X.T @ (w * (y - p))
        H = X.T @ ((w * p * (1.0 - p))[:, None] * X)
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def _py_tobit(y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    N, _K = X.shape
    wt = np.ones(N) if w is None else w
    sw = float(np.sum(wt))
    b_ols = np.linalg.solve(X.T @ (wt[:, None] * X), X.T @ (wt * y))
    s0 = math.sqrt(max(float(np.sum(wt * (y - X @ b_ols) ** 2)) / sw, 1e-8))
    theta = b_ols / s0
    h = 1.0 / s0
    pos = y > 0.0
    neg = ~pos
    for _ in range(60):
        eta = X @ theta
        r = _imr_py(-eta[neg])
        d = r * (r - eta[neg])
        g_th = -X[neg].T @ (wt[neg] * r)
        H_tt = X[neg].T @ ((wt[neg] * d)[:, None] * X[neg])
        e = h * y[pos] - eta[pos]
        g_th += X[pos].T @ (wt[pos] * e)
        g_h = float(np.sum(wt[pos])) / h - float(np.dot(wt[pos] * e, y[pos]))
        H_tt += X[pos].T @ (wt[pos, None] * X[pos])
        H_th = -(X[pos].T @ (wt[pos] * y[pos]))
        H_hh = float(np.sum(wt[pos])) / (h * h) + float(np.dot(wt[pos] * y[pos], y[pos]))
        H_full = np.block([[H_tt, H_th[:, None]], [H_th[None, :], np.array([[H_hh]])]])
        step = np.linalg.solve(H_full, np.append(g_th, g_h))
        alpha = 1.0
        while h + alpha * step[-1] <= 0:
            alpha *= 0.5
        theta += alpha * step[:-1]
        h += alpha * step[-1]
        if max(np.max(np.abs(alpha * step[:-1]) / np.maximum(np.abs(theta), 1e-6)), abs(alpha * step[-1]) / h) < 1e-13:
            break
    return theta / h, 1.0 / h


def _py_heckman_2step(s: np.ndarray, y: np.ndarray, X: np.ndarray, Z: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    wt = np.ones(len(s)) if w is None else w
    gamma = _py_probit_weighted(s, Z, wt)
    sel = s > 0.5
    zg = Z[sel] @ gamma
    lam = _imr_py(zg)
    W = np.column_stack([X[sel], lam])
    ws = wt[sel]
    A = np.linalg.inv(W.T @ (ws[:, None] * W))
    th2 = A @ (W.T @ (ws * y[sel]))
    if w is None:
        # Compute full Heckman-Greene SEs for single-fit parity
        q = 2.0 * s - 1.0
        z_all = q * (Z @ gamma)
        lam_all = _imr_py(z_all)
        Vg = np.linalg.inv(Z.T @ ((lam_all * (lam_all + z_all))[:, None] * Z))
        del1 = lam * (lam + zg)
        e2 = y[sel] - W @ th2
        sig2 = float(np.mean(e2**2) + np.mean(del1) * th2[-1] ** 2)
        rho = max(-1.0, min(1.0, th2[-1] / math.sqrt(sig2)))
        C = W.T @ ((1.0 - rho**2 * del1)[:, None] * W)
        M = W.T @ (del1[:, None] * Z[sel])
        _ = sig2 * (A @ (C + rho**2 * (M @ Vg @ M.T)) @ A)
    return th2


def _py_heckman_mle(s: np.ndarray, y: np.ndarray, X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    K1, K2 = X.shape[1], Z.shape[1]
    P = K1 + K2 + 2
    sel = s > 0.5
    ns = ~sel
    gamma1 = _py_probit_weighted(s, Z, np.ones(len(s)))
    zg1 = Z[sel] @ gamma1
    lam1 = _imr_py(zg1)
    W = np.column_stack([X[sel], lam1])
    th2 = np.linalg.lstsq(W, y[sel], rcond=None)[0]
    del1 = lam1 * (lam1 + zg1)
    sig2 = float(np.mean((y[sel] - W @ th2) ** 2) + np.mean(del1) * th2[-1] ** 2)
    rho0 = max(-0.95, min(0.95, th2[-1] / math.sqrt(sig2)))
    psi = np.concatenate([th2[:K1], gamma1, [math.atanh(rho0), 0.5 * math.log(sig2)]])

    def eval_fn(p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        b, g, alpha, tau = p[:K1], p[K1 : K1 + K2], p[K1 + K2], p[K1 + K2 + 1]
        a, c, h = math.sinh(alpha), math.cosh(alpha), math.exp(-tau)
        grad = np.zeros(P)
        negH = np.zeros((P, P))
        zg0 = Z[ns] @ g
        ll0 = float(np.sum(log_ndtr(-zg0)))
        r0 = _imr_py(-zg0)
        d0 = r0 * (r0 - zg0)
        grad[K1 : K1 + K2] -= Z[ns].T @ r0
        negH[K1 : K1 + K2, K1 : K1 + K2] += Z[ns].T @ (d0[:, None] * Z[ns])
        zgs = Z[sel] @ g
        u = h * (y[sel] - X[sel] @ b)
        w = c * zgs + a * u
        ll1 = float(np.sum(-HALF_LOG_2PI - tau - 0.5 * u * u + log_ndtr(w)))
        r1 = _imr_py(w)
        d1 = r1 * (r1 + w)
        dw_da = a * zgs + c * u
        grad[:K1] += X[sel].T @ (h * (u - a * r1))
        grad[K1 : K1 + K2] += Z[sel].T @ (c * r1)
        grad[K1 + K2] += float(np.dot(r1, dw_da))
        grad[K1 + K2 + 1] += float(np.sum(-1.0 + u * u - a * r1 * u))
        N1 = int(np.sum(sel))
        Ju = np.zeros((N1, P))
        Ju[:, :K1] = -h * X[sel]
        Ju[:, K1 + K2 + 1] = -u
        Jw = np.zeros((N1, P))
        Jw[:, :K1] = (-a * h) * X[sel]
        Jw[:, K1 : K1 + K2] = c * Z[sel]
        Jw[:, K1 + K2] = dw_da
        Jw[:, K1 + K2 + 1] = -a * u
        negH += Ju.T @ Ju + Jw.T @ (d1[:, None] * Jw)
        xb_t = X[sel].T @ (h * (u - a * r1))
        negH[:K1, K1 + K2 + 1] += xb_t
        negH[K1 + K2 + 1, :K1] += xb_t
        negH[K1 + K2 + 1, K1 + K2 + 1] += float(np.sum(u * u - a * r1 * u))
        ba_t = X[sel].T @ (c * h * r1)
        negH[:K1, K1 + K2] += ba_t
        negH[K1 + K2, :K1] += ba_t
        ga_t = Z[sel].T @ (-a * r1)
        negH[K1 : K1 + K2, K1 + K2] += ga_t
        negH[K1 + K2, K1 : K1 + K2] += ga_t
        negH[K1 + K2, K1 + K2] += float(np.dot(-r1, w))
        at_t = float(np.dot(c * r1, u))
        negH[K1 + K2, K1 + K2 + 1] += at_t
        negH[K1 + K2 + 1, K1 + K2] += at_t
        return ll0 + ll1, grad, negH

    for _ in range(50):
        _ll, grad, negH = eval_fn(psi)
        step = np.linalg.solve(negH, grad)
        psi += step
        if np.max(np.abs(step)) < 1e-12 and np.max(np.abs(grad)) < 1e-9:
            break
    _, _, negH = eval_fn(psi)
    _ = np.linalg.inv(negH)
    return psi


def bench_native_interleaved(payload: bytes, trials: int) -> dict:
    """Run interleaved trials across ARM64, NEON-C, Scalar-C to eliminate thermal drift bias."""
    bins = {"arm64": ARM_BIN, "c_simd": C_SIMD_BIN, "c_scalar": C_SCALAR_BIN}
    comp = {k: [] for k in bins}
    e2e = {k: [] for k in bins}
    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "in.bin"
        out_p = pathlib.Path(td) / "out.bin"
        in_p.write_bytes(payload)
        # 1 warm-up per binary
        for b in bins.values():
            subprocess.run([str(b), str(in_p), str(out_p)], check=True)
        order = list(bins.keys())
        for t in range(trials):
            # Rotate order each trial for strict fairness
            rot = order[t % 3 :] + order[: t % 3]
            for name in rot:
                t0 = time.perf_counter()
                subprocess.run([str(bins[name]), str(in_p), str(out_p)], check=True)
                t1 = time.perf_counter()
                res = unpack_output(out_p.read_bytes())
                comp[name].append(res.compute_ms)
                e2e[name].append((t1 - t0) * 1000.0)
    return {
        name: {
            "compute_ms": statistics.median(comp[name]),
            "e2e_ms": statistics.median(e2e[name]),
            "trials": trials,
        }
        for name in bins
    }


def bench_python(fn, trials: int) -> dict:
    fn()  # warm-up
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return {"compute_ms": statistics.median(times), "trials": trials}


def make_plot(results: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": "#0E131D",
            "figure.facecolor": "#0B0F17",
            "text.color": "#E6EDF3",
            "axes.labelcolor": "#C9D1D9",
            "xtick.color": "#C9D1D9",
            "ytick.color": "#C9D1D9",
            "axes.edgecolor": "#263042",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.16, wspace=0.25)

    # Panel A: 4-Way Compute Throughput (Batch & Single Workloads, log-scale ms)
    w_keys = [
        ("boot1k_probit", "1k Probit\nBoot"),
        ("boot1k_tobit", "1k Tobit\nBoot"),
        ("boot1k_heck2s", "1k Heck2S\nBoot"),
        ("spec127_probit", "127-Spec\nSweep"),
        ("heckman_mle", "Heckman\nFull MLE"),
        ("tobit", "Tobit\n(ll=0)"),
        ("probit", "Probit\n+ AME"),
        ("logit", "Logit\n+ AME"),
    ]
    labels = [lbl for _, lbl in w_keys]
    arm_v = [results["benchmarks"][k]["arm64"]["compute_ms"] for k, _ in w_keys]
    simd_v = [results["benchmarks"][k]["c_simd"]["compute_ms"] for k, _ in w_keys]
    sc_v = [results["benchmarks"][k]["c_scalar"]["compute_ms"] for k, _ in w_keys]
    py_v = [results["benchmarks"][k]["python"]["compute_ms"] for k, _ in w_keys]

    x = np.arange(len(labels))
    w = 0.20
    ax1.bar(x - 1.5 * w, arm_v, w, label="Raw ARM64 NEON (32.4 KiB)", color="#38BDF8")
    ax1.bar(x - 0.5 * w, simd_v, w, label="NEON-C (-O3 <arm_neon.h>)", color="#A78BFA")
    ax1.bar(x + 0.5 * w, sc_v, w, label="Scalar C (-O3 -lm)", color="#F59E0B")
    ax1.bar(x + 1.5 * w, py_v, w, label="Python (statsmodels / SciPy)", color="#64748B")

    ax1.set_yscale("log")
    ax1.set_ylim(0.06, 1500.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Compute-Only Median Time (ms, log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. 4-Way Compute Latency (Mroz 1987, N = 753)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", color="#1E293B", linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#131A26", edgecolor="#263042")

    # Annotate speedup vs Python above ARM64 bar on top workloads
    for i, (av, pv) in enumerate(zip(arm_v, py_v, strict=True)):
        sp = pv / av
        ax1.text(
            x[i] - 1.5 * w,
            av * 1.22,
            f"{sp:.0f}×" if sp >= 10 else f"{sp:.1f}×",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#7DD3FC",
            fontweight="bold",
        )

    # Panel B: Deep-Tail Accuracy of Raw ARM64 NEON Normal CDF / logPhi / IMR over z in [-30, +30]
    probe = results["tail_probe"]
    zs = np.array(probe["z_grid"])
    ax2.semilogy(zs, np.maximum(probe["imr_rel_err"], 1e-17), label=r"Inverse Mills $\lambda(z)=\phi/\Phi$", color="#38BDF8", lw=1.6)
    ax2.semilogy(zs, np.maximum(probe["logphi_rel_err"], 1e-17), label=r"$\ln\Phi(z)$", color="#A78BFA", lw=1.4, alpha=0.9)
    ax2.semilogy(zs, np.maximum(probe["exp_rel_err"], 1e-17), label=r"NEON $\exp(z)$", color="#34D399", lw=1.2, alpha=0.85)
    ax2.axhline(1e-12, color="#F87171", linestyle=":", lw=1.1, label="1e-12 parity bar")
    ax2.axvline(-5.657, color="#475569", linestyle="--", lw=0.9)
    ax2.axvline(5.657, color="#475569", linestyle="--", lw=0.9)
    ax2.text(-18, 2.2e-12, "Laplace CF\n(36-step .2d)", fontsize=8.0, color="#94A3B8", ha="center")
    ax2.text(0, 2.2e-12, "Cody I/II\n(branchless .2d)", fontsize=8.0, color="#94A3B8", ha="center")
    ax2.set_ylim(1e-17, 1e-10)
    ax2.set_xlim(-30.5, 30.5)
    ax2.set_xlabel("Standard Normal Argument z", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Relative Error vs SciPy erfcx / log_ndtr", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Raw ARM64 NEON Deep-Tail Precision (Zero libm)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, which="major", color="#1E293B", linestyle="--", linewidth=0.7)
    ax2.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#131A26", edgecolor="#263042")

    fig.suptitle(
        "limdep-silicon: Logit, Probit, Tobit & Heckman MLE in 32.4 KiB Raw ARM64 NEON (Apple M5)",
        fontsize=13,
        fontweight="bold",
        y=0.96,
        color="#F8FAFC",
    )
    fig.text(
        0.5,
        0.02,
        "Labels in Panel A show ARM64 NEON compute speedup vs Python statsmodels/SciPy. "
        "Native timings: CNTVCT_EL0 (24 MHz), interleaved trials; Mroz (1987, Econometrica), N=753.",
        ha="center",
        fontsize=8.2,
        color="#94A3B8",
    )
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)


def main() -> None:
    df = load_mroz(ROOT / "data" / "mroz.csv")
    oracle = json.loads((ROOT / "data" / "stata_oracle.json").read_text(encoding="utf-8"))
    X = design_matrix(df, MROZ_X_COLS)
    y_inlf = df["inlf"].to_numpy(dtype=np.float64)
    y_hours = df["hours"].to_numpy(dtype=np.float64)
    Xh = design_matrix(df, MROZ_HECK_X_COLS)
    Zh = design_matrix(df, MROZ_HECK_Z_COLS)
    y_w = df["lwage"].fillna(0.0).to_numpy(dtype=np.float64)
    masks = [((1 << 7) | m) for m in range(1, 128)]

    # 1. Exact parity summary vs StataNow 19.5 SE
    r0 = run_binary(ARM_BIN, pack_single(MODE_LOGIT, y_inlf, X))
    r1 = run_binary(ARM_BIN, pack_single(MODE_PROBIT, y_inlf, X))
    r2 = run_binary(ARM_BIN, pack_single(MODE_TOBIT, y_hours, X))
    r3 = run_binary(ARM_BIN, pack_heckman(MODE_HECKMAN_2STEP, y_inlf, y_w, Xh, Zh))
    r4 = run_binary(ARM_BIN, pack_heckman(MODE_HECKMAN_MLE, y_inlf, y_w, Xh, Zh))

    def _arr(d: dict, prefix: str, cols: list[str]) -> np.ndarray:
        return np.array([d[f"{prefix}:{c}"] for c in cols])

    parity = {
        "logit": {
            "ll_arm": r0.ll,
            "ll_stata": oracle["models"]["logit"]["ll"],
            "abs_dll": abs(r0.ll - oracle["models"]["logit"]["ll"]),
            "max_dbeta": float(np.max(np.abs(r0.values[:8] - _arr(oracle["models"]["logit"]["coefs"], "inlf", MROZ_X_COLS + ["_cons"])))),
            "max_dse": float(np.max(np.abs(r0.values[8:16] - _arr(oracle["models"]["logit"]["ses"], "inlf", MROZ_X_COLS + ["_cons"])))),
            "max_dame": float(np.max(np.abs(r0.values[16:23] - np.array([oracle["ames"]["logit"]["dydx"][c] for c in MROZ_X_COLS])))),
            "iters": r0.iters,
        },
        "probit": {
            "ll_arm": r1.ll,
            "ll_stata": oracle["models"]["probit"]["ll"],
            "abs_dll": abs(r1.ll - oracle["models"]["probit"]["ll"]),
            "max_dbeta": float(np.max(np.abs(r1.values[:8] - _arr(oracle["models"]["probit"]["coefs"], "inlf", MROZ_X_COLS + ["_cons"])))),
            "max_dse": float(np.max(np.abs(r1.values[8:16] - _arr(oracle["models"]["probit"]["ses"], "inlf", MROZ_X_COLS + ["_cons"])))),
            "max_dame": float(np.max(np.abs(r1.values[16:23] - np.array([oracle["ames"]["probit"]["dydx"][c] for c in MROZ_X_COLS])))),
            "iters": r1.iters,
        },
        "tobit": {
            "ll_arm": r2.ll,
            "ll_stata": oracle["models"]["tobit"]["ll"],
            "abs_dll": abs(r2.ll - oracle["models"]["tobit"]["ll"]),
            "max_rel_dbeta": float(
                np.max(
                    np.abs(r2.values[:8] - _arr(oracle["models"]["tobit"]["coefs"], "hours", MROZ_X_COLS + ["_cons"]))
                    / np.maximum(np.abs(_arr(oracle["models"]["tobit"]["coefs"], "hours", MROZ_X_COLS + ["_cons"])), 1.0)
                )
            ),
            "rel_dvar": float(abs(r2.values[26] - oracle["models"]["tobit"]["coefs"]["/var(e.hours)"]) / oracle["models"]["tobit"]["coefs"]["/var(e.hours)"]),
            "max_rel_dse": float(
                np.max(
                    np.abs(r2.values[8:16] - _arr(oracle["models"]["tobit"]["ses"], "hours", MROZ_X_COLS + ["_cons"]))
                    / np.maximum(np.abs(_arr(oracle["models"]["tobit"]["ses"], "hours", MROZ_X_COLS + ["_cons"])), 1.0)
                )
            ),
            "max_rel_dame": float(
                np.max(
                    np.abs(r2.values[16:23] - np.array([oracle["ames"]["tobit"]["dydx"][c] for c in MROZ_X_COLS]))
                    / np.maximum(np.abs(np.array([oracle["ames"]["tobit"]["dydx"][c] for c in MROZ_X_COLS])), 1.0)
                )
            ),
            "iters": r2.iters,
        },
        "heckman_2step": {
            "max_dth2": float(
                np.max(
                    np.abs(
                        r3.values[:5]
                        - np.append(
                            _arr(oracle["models"]["heckman_2step"]["coefs"], "lwage", MROZ_HECK_X_COLS + ["_cons"]),
                            oracle["models"]["heckman_2step"]["coefs"]["/mills:lambda"],
                        )
                    )
                )
            ),
            "max_dse2": float(
                np.max(
                    np.abs(
                        r3.values[5:10]
                        - np.append(
                            _arr(oracle["models"]["heckman_2step"]["ses"], "lwage", MROZ_HECK_X_COLS + ["_cons"]),
                            oracle["models"]["heckman_2step"]["ses"]["/mills:lambda"],
                        )
                    )
                )
            ),
            "abs_drho": float(abs(r3.values[26] - oracle["models"]["heckman_2step"]["extra"]["rho"])),
            "abs_dsigma": float(abs(r3.values[27] - oracle["models"]["heckman_2step"]["extra"]["sigma"])),
            "abs_dlambda": float(abs(r3.values[28] - oracle["models"]["heckman_2step"]["extra"]["lambda"])),
        },
        "heckman_mle": {
            "ll_arm": r4.ll,
            "ll_stata": oracle["models"]["heckman_mle"]["ll"],
            "abs_dll": abs(r4.ll - oracle["models"]["heckman_mle"]["ll"]),
            "max_dpsi": float(
                np.max(
                    np.abs(
                        r4.values[:14]
                        - np.concatenate(
                            [
                                _arr(oracle["models"]["heckman_mle"]["coefs"], "lwage", MROZ_HECK_X_COLS + ["_cons"]),
                                _arr(oracle["models"]["heckman_mle"]["coefs"], "inlf", MROZ_HECK_Z_COLS + ["_cons"]),
                                [oracle["models"]["heckman_mle"]["coefs"]["/athrho"], oracle["models"]["heckman_mle"]["coefs"]["/lnsigma"]],
                            ]
                        )
                    )
                )
            ),
            "max_dse": float(
                np.max(
                    np.abs(
                        r4.values[14:28]
                        - np.concatenate(
                            [
                                _arr(oracle["models"]["heckman_mle"]["ses"], "lwage", MROZ_HECK_X_COLS + ["_cons"]),
                                _arr(oracle["models"]["heckman_mle"]["ses"], "inlf", MROZ_HECK_Z_COLS + ["_cons"]),
                                [oracle["models"]["heckman_mle"]["ses"]["/athrho"], oracle["models"]["heckman_mle"]["ses"]["/lnsigma"]],
                            ]
                        )
                    )
                )
            ),
            "iters": r4.iters,
        },
    }

    # 2. Deep-tail probe grid for Panel B
    zs = np.linspace(-30.0, 30.0, 241)
    rp = run_binary(ARM_BIN, pack_probe(zs))
    mat = rp.values.reshape(-1, 6)
    ref_exp = np.exp(zs)
    ref_phi = INV_SQRT_2PI * np.exp(-0.5 * zs**2)
    ref_Phi = ndtr(zs)
    ref_lp = log_ndtr(zs)
    ref_imr = np.where(zs <= 0.0, SQRT_2_OVER_PI / erfcx(-zs * INV_SQRT_2), ref_phi / ref_Phi)
    tail_probe = {
        "z_grid": zs.tolist(),
        "exp_rel_err": (np.abs(mat[:, 0] - ref_exp) / ref_exp).tolist(),
        "logphi_rel_err": (np.abs(mat[:, 4] - ref_lp) / np.maximum(np.abs(ref_lp), 1e-12)).tolist(),
        "imr_rel_err": (np.abs(mat[:, 5] - ref_imr) / ref_imr).tolist(),
    }

    # 3. Interleaved 4-way benchmarks
    rng = np.random.default_rng(20261224)
    boot_w = [np.bincount(rng.integers(0, len(y_inlf), size=len(y_inlf)), minlength=len(y_inlf)).astype(np.float64) for _ in range(1000)]

    benchmarks: dict = {}
    workloads = [
        ("logit", pack_single(MODE_LOGIT, y_inlf, X), 15, lambda: _py_logit(y_inlf, X), 7),
        ("probit", pack_single(MODE_PROBIT, y_inlf, X), 15, lambda: _py_probit(y_inlf, X), 7),
        ("tobit", pack_single(MODE_TOBIT, y_hours, X), 15, lambda: _py_tobit(y_hours, X), 7),
        ("heckman_2step", pack_heckman(MODE_HECKMAN_2STEP, y_inlf, y_w, Xh, Zh), 15, lambda: _py_heckman_2step(y_inlf, y_w, Xh, Zh), 7),
        ("heckman_mle", pack_heckman(MODE_HECKMAN_MLE, y_inlf, y_w, Xh, Zh), 15, lambda: _py_heckman_mle(y_inlf, y_w, Xh, Zh), 7),
        ("spec127_probit", pack_multispec(y_inlf, X, masks, subtype=1), 11, lambda: [_py_probit_weighted(y_inlf, X[:, [j for j in range(8) if m & (1 << j)]], np.ones(len(y_inlf))) for m in masks], 3),
        ("boot1k_logit", pack_single(MODE_BOOTSTRAP, y_inlf, X, flags=0, n_reps=1000, seed=20261224), 7, lambda: [_py_logit_weighted(y_inlf, X, w) for w in boot_w], 1),
        ("boot1k_probit", pack_single(MODE_BOOTSTRAP, y_inlf, X, flags=1, n_reps=1000, seed=20261224), 7, lambda: [_py_probit_weighted(y_inlf, X, w) for w in boot_w], 1),
        ("boot1k_tobit", pack_single(MODE_BOOTSTRAP, y_hours, X, flags=2, n_reps=1000, seed=20261224), 7, lambda: [_py_tobit(y_hours, X, w) for w in boot_w], 1),
        ("boot1k_heck2s", pack_heckman(MODE_BOOTSTRAP, y_inlf, y_w, Xh, Zh, flags=3, n_reps=1000, seed=20261224), 7, lambda: [_py_heckman_2step(y_inlf, y_w, Xh, Zh, w) for w in boot_w], 1),
    ]

    for key, payload, n_tr, py_fn, py_tr in workloads:
        res_nat = bench_native_interleaved(payload, n_tr)
        res_py = bench_python(py_fn, py_tr)
        res_nat["python"] = res_py
        arm_ms = res_nat["arm64"]["compute_ms"]
        res_nat["speedup_vs_c_simd"] = res_nat["c_simd"]["compute_ms"] / arm_ms
        res_nat["speedup_vs_c_scalar"] = res_nat["c_scalar"]["compute_ms"] / arm_ms
        res_nat["speedup_vs_python"] = res_py["compute_ms"] / arm_ms
        benchmarks[key] = res_nat
        print(
            f"{key:15s}: ARM64={arm_ms:7.3f}ms (E2E {res_nat['arm64']['e2e_ms']:7.3f}ms) | "
            f"NEON-C={res_nat['c_simd']['compute_ms']:7.3f}ms ({res_nat['speedup_vs_c_simd']:.2f}x) | "
            f"ScalarC={res_nat['c_scalar']['compute_ms']:7.3f}ms ({res_nat['speedup_vs_c_scalar']:.2f}x) | "
            f"Py={res_py['compute_ms']:8.2f}ms ({res_nat['speedup_vs_python']:.1f}x)"
        )

    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    os_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    neon_count = sum(1 for line in disasm.splitlines() if ".2d" in line or ".16b" in line)

    results = {
        "system": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "macos": os_ver,
            "binary_bytes": ARM_BIN.stat().st_size,
            "c_simd_bytes": C_SIMD_BIN.stat().st_size,
            "c_scalar_bytes": C_SCALAR_BIN.stat().st_size,
            "neon_instruction_count": neon_count,
            "stata_version": oracle["stata_version"],
        },
        "parity": parity,
        "benchmarks": benchmarks,
        "tail_probe": tail_probe,
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    make_plot(results)
    print(f"Saved {OUT_JSON} and {OUT_PNG}")


if __name__ == "__main__":
    main()
