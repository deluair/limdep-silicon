![limdep-silicon header](assets/header.jpg)
*Decorative banner artwork. Supported models are binary Logit, binary Probit, left-censored Tobit (`ll = 0`), Heckman two-step, and Heckman full MLE with Average Marginal Effects (AMEs); ordered/multinomial choice and panel random-effects limited-dependent models are outside scope (see [Scope, Limitations & Where We Lose](#scope-limitations--where-we-lose)).*

# limdep-silicon

**Logit, Probit, Tobit & Heckman Selection (2-Step + Full MLE) + Average Marginal Effects in Raw ARM64 + 128-bit NEON Machine Code**

`limdep-silicon` emits a standalone **33,145-byte (32.4 KiB)** macOS Apple Silicon Mach-O executable (`dist/limdep_arm64`) directly from pure-Python 32-bit AArch64 instruction words — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` calls** (`nm -u` exit `0` and stdout empty; direct XNU `svc #0x80` syscalls; inline SHA-256 `LC_CODE_SIGNATURE`; `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` is present solely to satisfy macOS `dyld` loader validation and zero symbols are imported from it).

Across **3,804 ARM64 instructions** (including **452 128-bit NEON `.2d`/`.16b` SIMD instructions**), the binary implements:
- **Fused 2-wide NEON FP64 transcendentals & deep-tail Normal/Mills routines:** degree-11 Horner `exp_2d`, degree-19 odd-series `ln_2d`, and a fused `_neon_norm_stats_2d` kernel computing $\phi(z)$, $\Phi(z)$, $\ln\Phi(z)$, and the Inverse Mills Ratio $\lambda(z) = \phi(z)/\Phi(z)$ using **one `exp_2d`** (reusing $e^{x^2} = 1/e^{-z^2/2}$ inside Cody 1969 Table I) and **one `ln_2d`** per pair, backed by Cody Table II and a guarded 36-step 2-wide NEON Laplace continued fraction for $|z| > 5.657$ (verified `<= 8.6e-15` rel err on `exp`, `<= 2.9e-16` on `ln`, `<= 8.1e-15` on IMR, `<= 1.1e-14` on `logPhi`, and `<= 1.1e-13` on `Phi` over $z \in [-30, +30]$);
- **Exact analytical Newton-Raphson MLE solvers:** Binary **Logit** (`Mode 0`), Binary **Probit** (`Mode 1`), **Left-Censored Tobit** at `0` via Olsen's (1978, *Econometrica*) globally concave $(\theta = \beta/\sigma, h = 1/\sigma)$ parameterization with exact Jacobian OIM SEs (`Mode 2`), **Heckman 2-Step** with exact Heckman (1979) / Greene (1981) two-step asymptotic covariance (`Mode 3`), and **Heckman Full MLE** warm-started from 2-Step with exact analytical gradient, exact analytical Hessian in $(\beta, \gamma, \operatorname{atanh}\rho, \ln\sigma)$, and Levenberg-Marquardt damping (`Mode 4`);
- **Average Marginal Effects (AMEs)** matching Stata `margins, dydx(*)` for Logit, Probit, and unconditional Tobit $E[\max(0, y^*) \mid x]$ (`predict(ystar(0,.))`);
- **High-throughput batch workloads:** Deterministic `splitmix64` **1,000-draw pairs bootstrap** (`Mode 5`, all 4 estimators) and **127-specification nested covariate bitmask sweep** returning `(LL, AIC, BIC, K)` (`Mode 6`), plus a direct **transcendental & deep-tail probe** (`Mode 7`).

![limdep-silicon 4-way benchmark and deep-tail precision](assets/limdep_benchmark.png)

---

## Verified Disassembly (`otool -tvj dist/limdep_arm64`)

Core 2-wide NEON FP64 range-reduced exponential (`_neon_exp_2d`, zero `libm`) and odd-series logarithm (`_neon_log_2d`):

| Virtual Address | Hex Word | ARM64 / NEON Instruction | Operation |
| :--- | :--- | :--- | :--- |
| `0x10000212c` | `6e61dc02` | `fmul.2d v2, v0, v1` | Multiply 2× FP64 inputs by $1/\ln 2$ |
| `0x100002130` | `4e618842` | `frintn.2d v2, v2` | Round to nearest integer $k$ (ties even) |
| `0x100002134` | `4e61a843` | `fcvtns.2d v3, v2` | Convert $k$ to 2× signed `int64` |
| `0x100002140` | `4ee4cc40` | `fmls.2d v0, v2, v4` | Payne-Hanek split reduction $r = x - k \cdot \ln 2_{\text{hi}}$ |
| `0x100002144` | `4ee5cc40` | `fmls.2d v0, v2, v5` | Low-order correction $r \leftarrow r - k \cdot \ln 2_{\text{lo}}$ |
| `0x100002150` | `4e60cc85` | `fmla.2d v5, v4, v0` | Degree-11 Horner FMA chain ($1/11! \dots 1/1!$) |
| `0x1000021f8` | `6ee18402` | `sub.2d v2, v0, v1` | Center IEEE-754 mantissa around $[\sqrt{1/2}, \sqrt{2}]$ |
| `0x1000021fc` | `4f4c0442` | `sshr.2d v2, v2, #0x34` | Extract 2× signed FP64 exponents $e$ in parallel |
| `0x100002200` | `4f745443` | `shl.2d v3, v2, #0x34` | Reconstruct $e \cdot 2^{52}$ bit offset |
| `0x100002208` | `4e61d842` | `scvtf.2d v2, v2` | Convert 2× integer exponents to FP64 |
| `0x100002218` | `6e64fc63` | `fdiv.2d v3, v3, v4` | $z = (m - 1)/(m + 1)$, $|z| \le 0.1716$ |
| `0x100002228` | `4e64cca6` | `fmla.2d v6, v5, v4` | Degree-19 odd-series Horner FMA ($2/(2k+1)$) |

Binary hygiene (`scripts/verify.sh`): **33,145 B** (`<= 65,536 B`), `nm -u` exit `0` and stdout empty, `codesign -vvv` valid on disk, **452** NEON `.2d`/`.16b` instructions, **0** `mov x*, sp`, **0** `mov *, xzr`, **0** invalid `.long` words, overflow-checked payload size validation, anonymous `SYS_mmap` carry checks, NaN-propagating `fmax` + ordered `b.mi` convergence, and explicit non-zero exit codes on malformed/truncated payloads (`3`), `NaN`/`Inf` or out-of-domain inputs (`8`), collinearity/perfect separation (`9`), and non-convergence (`10`).

---

## Numerical Parity Against Live StataNow 19.5 SE & Python `statsmodels`

Evaluated on the canonical **Mroz (1987, *Econometrica*)** married women's labor supply dataset ($N = 753$, `428` working, `325` censored at `hours = 0`). All values below are recorded verbatim in [`data/stata_oracle.json`](data/stata_oracle.json) and [`data/benchmark_results.json`](data/benchmark_results.json):

| Estimator (Mroz 1987, $N = 753$) | ARM64 Log-Lik | StataNow 19.5 Log-Lik | `|dLL|` | `max|dCoef|` vs Stata | `max|dSE|` vs Stata | `max|dAME|` vs Stata | NR Iters |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Logit MLE** (`inlf`, $K = 8$) | `-401.7651512433172` | `-401.7651512433173` | `1.14e-13` | `7.53e-14` | `1.35e-14` | `8.26e-16` | `6` |
| **Probit MLE** (`inlf`, $K = 8$) | `-401.3021932657580` | `-401.3021932657581` | `5.68e-14` | `4.27e-14` | `2.50e-14` | `1.44e-15` | `6` |
| **Tobit MLE** (`hours, ll(0)`, $K = 8 + \sigma^2$) | `-3819.0945588304767` | `-3819.0945588304770` | `4.55e-13` | `1.57e-11`* | `1.14e-11`* | `1.31e-10`* | `6` |
| **Heckman 2-Step** (`lwage` / `inlf`, Greene SEs) | *(2-step)* | *(2-step)* | — | `4.14e-14` | `1.32e-13` | — | `6` |
| **Heckman Full MLE** ($P = 14$ unconstrained) | `-832.8850864596408` | `-832.8850864596417` | `9.09e-13` | `1.78e-13` | `3.65e-14` | — | `5` |

*\*Tobit reports maximum **relative** difference vs StataNow 19.5 (`rel_dvar = 2.07e-11` on `var(e.hours) = 1,258,932.62`) because Stata stops at `nrtolerance(1e-12)` with `max|grad_beta| = 4.59e-11`, whereas our globally concave Olsen Newton solver converges to `max|grad_beta| = 4.26e-14` (and matches both C baselines to `< 1e-13` relative). For Heckman 2-Step, Stata's `heckman, twostep` runs Stage-1 probit at Stata's default tolerance (`3.91e-10` Stage-1 SE diff); against tight `probit, nrtolerance(1e-12)`, all 8 Stage-1 SEs match to `< 1e-12` (`max = 2.50e-14`), and all 5 Stage-2 Heckman-Greene outcome + Mills SEs match Stata to `1.32e-13` (`|drho| = 3.53e-14`, `|dsigma| = 5.55e-16`, `|dlambda| = 2.34e-14`).*

### Deep-Tail Normal & Inverse Mills Ratio Verification (`Mode 7`, $z \in [-30, +30]$)
- `exp_2d(z)`: max relative error **`8.63e-15`** vs `scipy`
- `ln_2d(|z| + 1e-6)`: max relative error **`2.91e-16`**
- Normal PDF $\phi(z)$: max relative error **`8.05e-15`**
- Normal CDF $\Phi(z)$: max relative error **`1.14e-13`**
- Log Normal CDF $\ln\Phi(z)$: max relative error **`1.07e-14`** (zero underflow at $z = -30$, where $\Phi(-30) \approx 4.9 \times 10^{-198}$)
- Inverse Mills Ratio $\lambda(z) = \phi(z)/\Phi(z)$: max relative error **`8.05e-15`** (including $\lambda(-30) \approx 30.03329637837$)

---

## Apple M5 Benchmarks (4-Way Interleaved: ARM64 NEON vs NEON-C vs Scalar C vs Python)

Measured on **Apple M5** (`arm64`, macOS 27.3.1) using **interleaved trials** (rotating engine order each trial to eliminate thermal drift) with hardware **`CNTVCT_EL0` (24 MHz nominal tick counter, ~41.7 ns resolution)** around compute-only sections (after `mmap`, validation, and scratch allocation) and full `subprocess` wall time for end-to-end medians ([`data/benchmark_results.json`](data/benchmark_results.json)).
- **`NEON-C`** (`baselines/c/limdep_c_simd.c`, `clang -O3 -mcpu=native -lm`, `68,176 B`): matched `<arm_neon.h>` baseline using the identical fused Cody I/II + Laplace CF `neon_norm_stats_2d`, degree-11 `neon_exp_2d`, degree-19 `neon_log_2d`, and column-major 2-wide NEON loops.
- **`Scalar C + libm`** (`baselines/c/limdep_c.c`, `clang -O3 -mcpu=native -lm`, `67,624 B`): clean scalar C loops calling `libm` `exp`/`log` and branching past `wt[i] == 0` and uncensored Tobit `erfcx` calls.
- **`Python`**: `statsmodels.Logit`/`Probit` (with `.bse` and `.get_margeff()`) for single Logit/Probit, and vectorized NumPy/SciPy (`erfcx`/`log_ndtr`) Newton solvers for Tobit, Heckman, sweeps, and bootstraps.

| Workload (Mroz 1987, $N = 753$) | ARM64 Compute | ARM64 E2E | NEON-C Compute | Scalar C Compute | Python Compute | vs NEON-C | vs Scalar C | vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logit MLE + OIM SE + AME** | **0.115 ms** | 2.90 ms | 0.116 ms | 0.181 ms | 0.81 ms | **1.01×** | **1.57×** | **7.1×** |
| **Probit MLE + OIM SE + AME** | **0.149 ms** | 3.52 ms | 0.156 ms | 0.222 ms | 0.90 ms | **1.04×** | **1.49×** | **6.0×** |
| **Tobit MLE (`ll=0`) + OIM SE + AME** | **0.180 ms** | 3.12 ms | 0.185 ms | 0.186 ms | 0.53 ms | **1.03×** | **1.03×** | **2.9×** |
| **Heckman 2-Step + Greene SEs** | **0.177 ms** | 2.91 ms | 0.181 ms | 0.242 ms | 0.28 ms | **1.02×** | **1.37×** | **1.6×** |
| **Heckman Full MLE ($P = 14$) + OIM SE** | **0.399 ms** | 3.26 ms | 0.370 ms | 0.513 ms | 1.21 ms | **0.93×** | **1.28×** | **3.0×** |
| **127-Spec Nested Probit Sweep** | **12.06 ms** | 15.18 ms | 11.67 ms | 18.19 ms | 21.36 ms | **0.97×** | **1.51×** | **1.8×** |
| **1,000-Draw Pairs Bootstrap — Logit** | **115.73 ms** | 120.49 ms | 116.83 ms | 130.29 ms | 137.26 ms | **1.01×** | **1.13×** | **1.2×** |
| **1,000-Draw Pairs Bootstrap — Probit** | **143.38 ms** | 149.07 ms | 148.44 ms | 149.87 ms | 193.12 ms | **1.04×** | **1.05×** | **1.3×** |
| **1,000-Draw Pairs Bootstrap — Tobit** | **187.49 ms** | 191.29 ms | 189.17 ms | 152.48 ms | 548.84 ms | **1.01×** | **0.81×** | **2.9×** |
| **1,000-Draw Pairs Bootstrap — Heckman 2S** | **146.98 ms** | 151.37 ms | 149.49 ms | 144.83 ms | 229.47 ms | **1.02×** | **0.99×** | **1.6×** |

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

- **Where Scalar C beats branchless 2-wide NEON (sparse bootstrap & censored Tobit):** On `boot1k_tobit` (`0.81×` vs Scalar C) and `boot1k_heck2s` (`0.99×`), scalar C is faster than both raw ARM64 NEON and `NEON-C`. Two structural reasons explain this honestly: (1) in pairs bootstrap, $e^{-1} \approx 36.8\%$ of observations draw zero multiplicity weight (`wt[i] == 0`), and (2) in Mroz Tobit, $56.8\%$ of observations (`428/753`) are uncensored (`hours > 0`). Scalar C branches past zero-weight and uncensored rows without evaluating `erfcx`, whereas branchless 2-wide NEON computes `norm_stats_2d` on both lanes unconditionally.
- **Matched NEON-C (`clang -O3`) runs at parity (`0.93×–1.04×`):** When C is given the exact same fused NEON math and column-major layout, `clang -O3 -mcpu=native` matches raw hand-emitted ARM64 closely (`0.93×` on Heckman Full MLE where `clang` inlines the scalar lane Hessian loop; `1.01×–1.04×` in favor of raw ARM64 on Logit, Probit, Tobit, Heckman 2-Step, and all four 1,000-draw bootstraps). Raw machine-code emission's distinctive advantage is zero toolchain/`libc`/`libm` dependency and a `32.4 KiB` binary (`66.6 KiB` for `limdep_c_simd`).
- **Process-launch overhead dominates single sub-millisecond fits:** Subprocess E2E time (`~2.9–3.5 ms`) is ~95% macOS process launch + `mmap` + output write on single `N = 753` fits (`0.11–0.40 ms` compute). Calling `statsmodels` or NumPy in-process (`0.28–1.21 ms`) is faster end-to-end for interactive one-off regressions; native execution pays off on batch workloads (1,000-draw bootstraps, multi-spec sweeps, or larger $N$).
- **Mach-O `libSystem.B.dylib` & `CNTVCT_EL0` timer qualifications:** `dist/limdep_arm64` declares `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` solely because macOS `dyld` rejects main executables without it, while importing zero symbols (`nm -u` empty) and invoking XNU syscalls directly via `svc #0x80`. Compute timings read `CNTVCT_EL0` at Apple Silicon's `CNTFRQ_EL0 = 24 MHz` (~41.7 ns tick granularity), which is coarse relative to microsecond sub-steps though accurate to `< 0.04%` on `>= 100 µs` fits.
- **Model scope & hard bounds:** Supports binary Logit, binary Probit, left-censored Tobit at `0` (not general interval/two-limit censoring), Heckman 2-Step, and Heckman Full MLE with classical OIM / Heckman-Greene SEs (no HC/clustered/robust sandwich SEs, no ordered/multinomial/panel random-effects models, no right-censoring). Design dimensions are bounded to `1 <= N <= 1,000,000` and `1 <= K1, K2 <= 24`. Targets macOS Apple Silicon (`arm64` Mach-O + XNU syscalls) only.

---

## Build & 6-Gate Local Verification

```bash
# Run all 6 local verification gates (read-only manifest SHA-256, rebuild ARM64 + both C baselines,
# binary hygiene & reg-31 scan, full StataNow/statsmodels/deep-tail/safety pytest suite, ruff, cost guard)
bash scripts/verify.sh

# Regenerate interleaved 4-way benchmarks, JSON receipts, and assets/limdep_benchmark.png
PYTHONPATH=. uv run --with numpy --with pandas --with scipy --with statsmodels --with matplotlib python3 scripts/benchmark_and_plot.py
```

## License

MIT — see [LICENSE](LICENSE).
