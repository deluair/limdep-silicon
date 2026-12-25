![limdep-silicon header](assets/header.jpg)
*Decorative banner artwork. Supported models are binary Logit, binary Probit, left-censored Tobit (`ll = 0`), Heckman two-step, and Heckman full MLE with Average Marginal Effects (AMEs); ordered/multinomial choice and panel random-effects limited-dependent models are outside scope (see [Scope, Limitations & Where We Lose](#scope-limitations--where-we-lose)).*

# limdep-silicon

**Logit, Probit, Tobit & Heckman Selection (2-Step + Full MLE) + Average Marginal Effects in Raw ARM64 + 128-bit NEON Machine Code**

`limdep-silicon` emits a standalone **33,145-byte (32.4 KiB)** macOS Apple Silicon Mach-O executable (`dist/limdep_arm64`) directly from pure-Python 32-bit AArch64 instruction words — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` calls** (`nm -u` exit `0` and stdout empty; direct XNU `svc #0x80` syscalls; inline SHA-256 `LC_CODE_SIGNATURE`; `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` is present solely to satisfy macOS `dyld` loader validation and zero symbols are imported from it).

Across **3,896 ARM64 instructions** (including **452 128-bit NEON `.2d`/`.16b` SIMD instructions**), the binary implements:
- **Fused 2-wide NEON FP64 transcendentals & deep-tail Normal/Mills routines:** degree-11 Horner `exp_2d` with Cody-Waite split reduction, degree-19 odd-series `ln_2d`, and a fused `_neon_norm_stats_2d` kernel computing $\phi(z)$, $\Phi(z)$, $\ln\Phi(z)$, and the Inverse Mills Ratio $\lambda(z) = \phi(z)/\Phi(z)$ using **one `exp_2d`** (reusing $e^{x^2} = 1/e^{-z^2/2}$ inside Cody 1969 Table I) and **one `ln_2d`** per pair, backed by Cody Table II and a guarded 36-step 2-wide NEON Laplace continued fraction for $|z| > 5.657$ (unfloored max relative errors over a 6,001-point grid on $z \in [-30, +30]$ vs SciPy: `8.63e-15` on `exp`, `2.91e-16` on `ln`, `8.65e-15` on `phi`, `1.71e-13` on `Phi`, `1.14e-13` on `logPhi` / `5.48e-16` for $z \le 0$, and `1.00e-14` on IMR);
- **Exact analytical Newton-Raphson MLE solvers:** Binary **Logit** (`Mode 0`), Binary **Probit** (`Mode 1`), **Left-Censored Tobit** at `0` via Olsen's (1978, *Econometrica*) globally concave $(\theta = \beta/\sigma, h = 1/\sigma)$ parameterization with exact Jacobian OIM SEs (`Mode 2`), **Heckman 2-Step** with exact Heckman (1979) / Greene (1981) two-step asymptotic covariance (`Mode 3`), and **Heckman Full MLE** warm-started from 2-Step with exact analytical gradient, exact analytical Hessian in $(\beta, \gamma, \operatorname{atanh}\rho, \ln\sigma)$, Levenberg-Marquardt damping on singular/non-ascent steps, and Cholesky SPD verification on $-H$ (`Mode 4`);
- **Average Marginal Effects (AMEs)** matching Stata `margins, dydx(*)` for Logit, Probit, and unconditional Tobit $E[\max(0, y^*) \mid x]$ (`predict(ystar(0,.))`);
- **High-throughput batch workloads:** Deterministic `splitmix64` **1,000-draw pairs bootstrap** (`Mode 5`, all 4 estimators) and **127-specification nested covariate bitmask sweep** returning `(LL, AIC, BIC, K)` for Logit, Probit, and Tobit (`Mode 6`), plus a direct **transcendental & deep-tail probe** (`Mode 7`).

![limdep-silicon 10-workload benchmark and deep-tail precision](assets/limdep_benchmark.png)

---

## Verified Disassembly (`otool -tvj dist/limdep_arm64`)

Core 2-wide NEON FP64 Cody-Waite range-reduced exponential (`_neon_exp_2d`, zero `libm`) and odd-series logarithm (`_neon_log_2d`):

| Virtual Address | Hex Word | ARM64 / NEON Instruction | Operation |
| :--- | :--- | :--- | :--- |
| `0x10000217c` | `6e61dc02` | `fmul.2d v2, v0, v1` | Multiply 2× FP64 inputs by $1/\ln 2$ |
| `0x100002180` | `4e618842` | `frintn.2d v2, v2` | Round to nearest integer $k$ (ties even) |
| `0x100002184` | `4e61a843` | `fcvtns.2d v3, v2` | Convert $k$ to 2× signed `int64` |
| `0x100002190` | `4ee4cc40` | `fmls.2d v0, v2, v4` | Cody-Waite split reduction $r = x - k \cdot \ln 2_{\text{hi}}$ |
| `0x100002194` | `4ee5cc40` | `fmls.2d v0, v2, v5` | Low-order correction $r \leftarrow r - k \cdot \ln 2_{\text{lo}}$ |
| `0x1000021a0` | `4e60cc85` | `fmla.2d v5, v4, v0` | Degree-11 Horner FMA chain ($1/11! \dots 1/1!$) |
| `0x100002248` | `6ee18402` | `sub.2d v2, v0, v1` | Center IEEE-754 mantissa around $[\sqrt{1/2}, \sqrt{2}]$ |
| `0x10000224c` | `4f4c0442` | `sshr.2d v2, v2, #0x34` | Extract 2× signed FP64 exponents $e$ in parallel |
| `0x100002250` | `4f745443` | `shl.2d v3, v2, #0x34` | Reconstruct $e \cdot 2^{52}$ bit offset |
| `0x100002258` | `4e61d842` | `scvtf.2d v2, v2` | Convert 2× integer exponents to FP64 |
| `0x100002268` | `6e64fc63` | `fdiv.2d v3, v3, v4` | $z = (m - 1)/(m + 1)$, $|z| \le 0.1716$ |
| `0x100002278` | `4e64cca6` | `fmla.2d v6, v5, v4` | Degree-19 odd-series Horner FMA ($2/(2k+1)$) |

Binary hygiene (`scripts/verify.sh`): **33,145 B** (`<= 65,536 B`), `nm -u` exit `0` and stdout empty, `codesign -vvv` valid on disk, **452** NEON `.2d`/`.16b` instructions, **0** `mov x*, sp`, **0** `xzr`/`wzr` operands, **0** non-stack `sp` uses, **0** invalid `.long` words, per-mode `K1`/`K2` + sweep-mask + overflow-checked `mmap` size validation across Modes `0..7`, anonymous `SYS_mmap` carry checks, Cholesky SPD + positive variance-diagonal verification, NaN-propagating `fmax` + ordered `b.mi` convergence, and explicit non-zero exit codes on malformed/truncated/overflow payloads or invalid masks (`3`), `NaN`/`Inf` or out-of-domain inputs (`8`), collinearity/perfect separation/non-PD information matrix (`9`), and non-convergence (`10`).

---

## Numerical Parity Against Live StataNow 19.5 SE & Python `statsmodels`

Evaluated on the canonical **Mroz (1987, *Econometrica*)** married women's labor supply dataset ($N = 753$, `428` working, `325` censored at `hours = 0`). Every figure below is recorded verbatim in [`data/stata_oracle.json`](data/stata_oracle.json) and [`data/benchmark_results.json`](data/benchmark_results.json):

| Estimator (Mroz 1987, $N = 753$) | ARM64 Log-Lik | StataNow 19.5 Log-Lik | `|dLL|` | `max|dCoef|` vs Stata | `max|dSE|` vs Stata | `max|dAME|` vs Stata | NR Iters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Logit MLE** (`inlf`, $K = 8$) | `-401.7651512433172` | `-401.7651512433173` | `1.14e-13` | `7.53e-14` | `1.35e-14` | `8.26e-16` | `6` |
| **Probit MLE** (`inlf`, $K = 8$) | `-401.3021932657580` | `-401.3021932657581` | `5.68e-14` | `4.27e-14` | `2.50e-14` | `1.44e-15` | `6` |
| **Tobit MLE** (`hours, ll(0)`, $K = 8 + \sigma^2$) | `-3819.0945588304767` | `-3819.0945588304770` | `4.55e-13` | `1.57e-11`* | `1.14e-11`* | `1.31e-10`* | `6` |
| **Heckman 2-Step** (`lwage` / `inlf`, Greene SEs) | *(2-step)* | *(2-step)* | — | `4.14e-14` | `1.32e-13` | — | `6` |
| **Heckman Full MLE** ($P = 14$ unconstrained) | `-832.8850864596408` | `-832.8850864596417` | `9.09e-13` | `1.78e-13` | `3.65e-14` | — | `5` |

*\*Tobit reports maximum **relative** difference vs StataNow 19.5 (`rel_dvar = 2.07e-11` on `var(e.hours) = 1,258,932.62`) because Stata stops at `nrtolerance(1e-12)` with `max|grad_beta| = 4.60e-11`, whereas our globally concave Olsen Newton solver converges to `max|grad_beta| = 3.55e-14` and matches both C baselines closely (`max rel diff = 5.27e-14` vs NEON-C, `7.02e-14` vs Scalar-C). For Heckman 2-Step, Stata's `heckman, twostep` runs Stage-1 probit at Stata's default tolerance (`3.91e-10` Stage-1 SE diff); against tight `probit, nrtolerance(1e-12)`, all 8 Stage-1 SEs match to `1.51e-14`, and all 5 Stage-2 Heckman-Greene outcome + Mills SEs match Stata to `1.32e-13` (`|drho| = 3.53e-14`, `|dsigma| = 5.55e-16`, `|dlambda| = 2.34e-14`).*

### Deep-Tail Normal & Inverse Mills Ratio Verification (`Mode 7`, 6,001 points on $z \in [-30, +30]$)
All errors below are **unfloored** relative errors $|a - b|/|b|$ vs SciPy `erfcx` / `log_ndtr` / `ndtr` recorded verbatim in [`data/benchmark_results.json`](data/benchmark_results.json):
- `exp_2d(z)`: max relative error **`8.63e-15`** (at $z = -12.13$)
- `ln_2d(|z| + 1e-6)`: max relative error **`2.91e-16`** (at $z = -1.10$)
- Normal PDF $\phi(z)$: max relative error **`8.65e-15`** (at $z = -21.79$, max abs err `2.28e-15`)
- Normal CDF $\Phi(z)$: max relative error **`1.71e-13`** (at $z = -28.31$, driven by FP64 rounding of $-\frac{1}{2}z^2$; max abs err `1.69e-15`)
- Log Normal CDF $\ln\Phi(z)$: max relative error **`1.14e-13`** across $[-30, +30]$ (peaking in the extreme positive tail at $z = +25.56$ where $|\ln\Phi(z)| \approx 2\times 10^{-144}$; max abs err `1.71e-13`) and **`5.48e-16`** across the entire negative tail $z \le 0$ (zero underflow at $z = -30$, where $\Phi(-30) \approx 4.9 \times 10^{-198}$)
- Inverse Mills Ratio $\lambda(z) = \phi(z)/\Phi(z)$: max relative error **`1.00e-14`** vs SciPy across $[-30, +30]$ (max abs err `1.07e-14`, including $\lambda(-30) \approx 30.03329637837$; against arbitrary-precision arithmetic, FP64 rounding of $-\frac{1}{2}z^2$ adds $\sim 3\times 10^{-14}$ relative error near $z \approx +28$ where $\phi(z) \sim 10^{-172}$)

---

## Apple M5 Benchmarks (3-Way Interleaved Native vs Separate Python)

Measured on **Apple M5** (`arm64`, macOS 27.3.1, [`data/benchmark_results.json`](data/benchmark_results.json)).
- **Protocol:** The **three native engines** (`dist/limdep_arm64`, `limdep_c_simd`, `limdep_c`) run in **3-way interleaved trials** with rotating order each trial (`15` trials for single fits, `11` trials for the 127-spec sweep, `7` trials for each 1,000-draw bootstrap) to neutralize thermal drift. **Python** runs separately after the native loop (`7` trials for single fits, `3` trials for the 127-spec sweep, `1` trial per 1,000-draw bootstrap using independently generated `numpy.random.default_rng(20261224)` weights; single-fit Python Tobit computes point estimates only and omits OIM SEs and AMEs).
- **Hardware clocks:** Each native binary wraps its compute-only section (after `mmap`, validation, and scratch padding) with `mrs cntvct_el0` and normalizes ticks by its own `mrs cntfrq_el0` (`ticks / cntfrq * 1000`). On macOS 27.3.1, `dist/limdep_arm64` (stamped `LC_BUILD_VERSION` macOS 14.0) reads `CNTFRQ_EL0 = 24 MHz` (~41.7 ns tick, `0.0417%` resolution on a 100 µs fit), while clang-compiled C baselines (macOS 27.3 SDK) read `CNTFRQ_EL0 = 1 GHz` (1 ns tick). End-to-end medians use Python `time.perf_counter()` around `subprocess.run`.
- **`NEON-C`** (`baselines/c/limdep_c_simd.c`, `clang -O3 -mcpu=native -lm`, `68,208 B`): matched `<arm_neon.h>` baseline using the identical fused Cody I/II + Laplace CF `neon_norm_stats_2d`, single-call `Phi(eta) = 1 - Phi(-eta)` Tobit pass, degree-11 `neon_exp_2d`, degree-19 `neon_log_2d`, column-major 2-wide NEON loops, and identical Heckman MLE LM fallback + Cholesky SPD check.
- **`Scalar C + libm`** (`baselines/c/limdep_c.c`, `clang -O3 -mcpu=native -lm`, `67,624 B`): clean scalar C loops calling `libm` `exp`/`log` and branching past `wt[i] == 0` and uncensored Tobit `erfcx` calls. Because the shared wire format stores $X$ column-major (`X[j*N + i]`), Scalar C incurs stride-$N$ column reads inside its observation-major loops.
- **`Python`**: `statsmodels.Logit`/`Probit` (with `.bse` and `.get_margeff()`) for single Logit/Probit, and vectorized NumPy/SciPy (`erfcx`/`log_ndtr`) Newton solvers for Tobit, Heckman, sweeps, and bootstraps.

| Workload (Mroz 1987, $N = 753$) | ARM64 Compute | ARM64 E2E | NEON-C Compute | Scalar C Compute | Python Compute | vs NEON-C | vs Scalar C | vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logit MLE + OIM SE + AME** | **0.115 ms** | 3.21 ms | 0.126 ms | 0.205 ms | 0.85 ms | **1.10×** | **1.78×** | **7.4×** |
| **Probit MLE + OIM SE + AME** | **0.147 ms** | 3.04 ms | 0.161 ms | 0.227 ms | 0.91 ms | **1.10×** | **1.54×** | **6.2×** |
| **Tobit MLE (`ll=0`) + OIM SE + AME** | **0.181 ms** | 3.23 ms | 0.195 ms | 0.191 ms | 0.54 ms | **1.08×** | **1.06×** | **3.0×** |
| **Heckman 2-Step + Greene SEs** | **0.169 ms** | 3.05 ms | 0.178 ms | 0.239 ms | 0.28 ms | **1.05×** | **1.42×** | **1.7×** |
| **Heckman Full MLE ($P = 14$) + OIM SE** | **0.379 ms** | 3.19 ms | 0.364 ms | 0.518 ms | 1.21 ms | **0.96×** | **1.36×** | **3.2×** |
| **127-Spec Nested Probit Sweep** | **12.08 ms** | 15.62 ms | 12.07 ms | 19.56 ms | 22.34 ms | **1.00×** | **1.62×** | **1.8×** |
| **1,000-Draw Pairs Bootstrap — Logit** | **107.15 ms** | 111.25 ms | 118.72 ms | 136.24 ms | 142.62 ms | **1.11×** | **1.27×** | **1.3×** |
| **1,000-Draw Pairs Bootstrap — Probit** | **134.58 ms** | 138.81 ms | 144.15 ms | 145.86 ms | 193.03 ms | **1.07×** | **1.08×** | **1.4×** |
| **1,000-Draw Pairs Bootstrap — Tobit** | **185.58 ms** | 189.75 ms | 197.42 ms | 167.03 ms | 618.53 ms | **1.06×** | **0.90×** | **3.3×** |
| **1,000-Draw Pairs Bootstrap — Heckman 2S** | **138.77 ms** | 142.87 ms | 148.21 ms | 149.08 ms | 247.84 ms | **1.07×** | **1.07×** | **1.8×** |

---

## Primary-Source Dataset (`data/manifest.json`)

Zero synthetic or mock data. Checksums for `data/mroz.csv` and `data/stata_oracle.json` are pinned in [`data/manifest.json`](data/manifest.json):
- **Mroz (1987) Married Women's Labor Supply** (`data/mroz.csv`, $N = 753$, 22 columns, `428` working women with `inlf = 1, hours > 0`, `325` left-censored at `hours = 0`): retrieved from the Boston College Economics / Wooldridge archive (`http://fmwww.bc.edu/ec-p/data/wooldridge/mroz.dta`, `68,886 B`, SHA-256 `ce65a5ac986c4cbb...`).

### Citations
- Mroz, T. A. (1987). The Sensitivity of an Empirical Model of Married Women's Hours of Work to Economic and Statistical Assumptions. *Econometrica*, 55(4), 765–799.
- Tobin, J. (1958). Estimation of Relationships for Limited Dependent Variables. *Econometrica*, 26(1), 24–36.
- Olsen, R. J. (1978). Note on the Uniqueness of the Maximum Likelihood Estimator for the Tobit Model. *Econometrica*, 46(5), 1211–1215.
- Heckman, J. J. (1979). Sample Selection Bias as a Specification Error. *Econometrica*, 47(1), 153–161.
- Greene, W. H. (1981). Sample Selection Bias as a Specification Error: Comment. *Econometrica*, 49(3), 795–798.
- Cody, W. J. (1969). Rational Chebyshev Approximations for the Error Function. *Mathematics of Computation*, 23(107), 631–637.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data* (2nd ed.). MIT Press.

---

## Scope, Limitations & Where We Lose

- **Where Scalar C beats branchless 2-wide NEON (`boot1k_tobit` `0.90×`):** On 1,000-draw Tobit bootstrap, Scalar C (`167.03 ms`) beats both raw ARM64 NEON (`185.58 ms`) and `NEON-C` (`197.42 ms`). Two structural reasons explain this: (1) in pairs bootstrap, $e^{-1} \approx 36.8\%$ of observations draw zero multiplicity weight (`wt[i] == 0`), and (2) in Mroz Tobit, $56.8\%$ of observations (`428/753`) are uncensored (`hours > 0`). Scalar C branches past zero-weight and uncensored rows without evaluating `erfcx`, whereas branchless 2-wide NEON computes `norm_stats_2d` on both lanes unconditionally.
- **Where matched `NEON-C` matches or beats raw ARM64 (`0.96×–1.11×`):** When C is given the exact same fused NEON math and column-major layout, `clang -O3 -mcpu=native` beats raw hand-emitted ARM64 on Heckman Full MLE (`0.96×`, `0.364 ms` vs `0.379 ms`, where `clang` inlines the scalar lane Hessian loop), ties on the 127-spec Probit sweep (`1.00×`, `12.07 ms` vs `12.08 ms`), and trails slightly (`1.05×–1.11×`) on Logit, Probit, Tobit, Heckman 2-Step, and the four 1,000-draw bootstraps. Raw machine-code emission's distinctive advantage is zero toolchain/`libc`/`libm` dependency and a `32.4 KiB` binary (`66.6 KiB` for `limdep_c_simd`).
- **Process-launch overhead dominates single sub-millisecond fits:** Subprocess E2E time (`~3.0–3.2 ms`) is ~95% macOS process launch + `mmap` + output write on single `N = 753` fits (`0.12–0.38 ms` compute). Calling `statsmodels` or NumPy in-process (`0.28–1.21 ms`) is faster end-to-end for interactive one-off regressions; native execution pays off on batch workloads (1,000-draw bootstraps, multi-spec sweeps, or larger $N$).
- **AME, Heckman 2-Step `rho`, and tolerance caveats:**
  - **AME scope:** AMEs report point estimates only (no delta-method AME standard errors). Polynomial covariates entered as separate columns (e.g., `exper` and `expersq`) receive separate partial derivatives $\partial E[y|x]/\partial x_j$ without chain-rule coupling, matching Stata `margins, dydx(exper expersq)` rather than factor-variable `c.exper##c.exper`.
  - **Heckman 2-Step `rho`:** The reported scalar `rho = lambda / sigma` is unrestricted (can exceed `|rho| > 1` in finite samples), whereas the Heckman-Greene asymptotic covariance matrix clamps `rho` to `[-1, 1]`, matching Stata `heckman, twostep`.
  - **Absolute tolerances & tested $N$:** Header validation enforces `1 <= N <= 1,000,000` and `1 <= K1, K2 <= 24`, while the largest dataset exercised end-to-end in the verification suite is Mroz ($N = 753$). Absolute stopping thresholds (`1e-12` LL slack, `1e-8`/`1e-9` gradient norm, `max|beta| > 1e4` separation guard) assume reasonably scaled covariates and may trigger false exits `9`/`10` on unscaled regressors or very large $N$.
- **Mach-O `libSystem.B.dylib` & `CNTVCT_EL0` timer qualifications:** `dist/limdep_arm64` declares `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` solely because macOS `dyld` rejects main executables without it, while importing zero symbols (`nm -u` empty) and invoking XNU syscalls directly via `svc #0x80`. `dist/limdep_arm64` reads `CNTVCT_EL0` at `CNTFRQ_EL0 = 24 MHz` (~41.7 ns tick, `0.0417%` resolution on `100 µs` fits), while clang-compiled C baselines read `1 GHz` (1 ns tick).
- **Model scope & platform:** Supports binary Logit, binary Probit, left-censored Tobit at `0` (not general interval/two-limit censoring), Heckman 2-Step, and Heckman Full MLE with classical OIM / Heckman-Greene SEs (no HC/clustered/robust sandwich SEs, no ordered/multinomial/panel random-effects models, no right-censoring). Targets macOS Apple Silicon (`arm64` Mach-O + XNU syscalls) only.

---

## Build & 6-Gate Local Verification

```bash
# Run all 6 local verification gates (read-only manifest SHA-256, rebuild ARM64 + both C baselines,
# binary hygiene & full reg-31 scan, full StataNow/statsmodels/deep-tail/safety pytest suite, ruff, zero workflows)
bash scripts/verify.sh

# Regenerate 3-way interleaved native + separate Python benchmarks, JSON receipts, and assets/limdep_benchmark.png
PYTHONPATH=. uv run --with numpy --with pandas --with scipy --with statsmodels --with matplotlib python3 scripts/benchmark_and_plot.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (limdep-silicon):** **Borderline (`1.10×` vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is usually more pragmatic.** Fused 1-exp+1-ln NEON Normal/Mills kernel beats matched NEON-C by 1.10× on Logit and Probit in 32.4 KiB with exact StataNow 19.5 parity; still, C/Rust is within 10%. Pure raw ARM64+NEON earns a genuine `+10%` single-core edge and a `33,145 B` zero-import binary, while Rust/C + NEON intrinsics captures ~`91%` of the throughput with compile-time memory safety, `x86_64`/Linux portability, and trivial multi-threading.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native`) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Mroz (1987) Logit/Probit/Tobit/Heckman MLE + OIM + AME`) | **`0.147 ms`** (`1.00×`) | `0.161 ms` (**`1.10×`**) | `0.227 ms` (`1.54×`) | 0.91 ms (`6.2×` vs Python (7.4× Logit)) |
| **Binary Footprint & Imports** | **`33,145 B`**, `664` NEON/Q ops, **`0` libc/libm imports** | `68,208 B` (`clang`/LLVM; same backend as `rustc`) | `67,624 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [LICENSE](LICENSE).
