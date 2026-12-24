"""Gate 3 & Gate 4: Deep-tail math accuracy, StataNow SE + statsmodels parity, and safety tests."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.special import erfcx, log_ndtr, ndtr

from silicon.protocol import (
    MAGIC_IN,
    MODE_BOOTSTRAP,
    MODE_HECKMAN_2STEP,
    MODE_HECKMAN_MLE,
    MODE_LOGIT,
    MODE_MULTISPEC,
    MODE_PROBE,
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
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "limdep_arm64"
C_SIMD_BIN = ROOT / "baselines" / "c" / "limdep_c_simd"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "limdep_c"
ALL_BINS = (ARM_BIN, C_SIMD_BIN, C_SCALAR_BIN)


@pytest.fixture(scope="module")
def mroz_data() -> dict:
    df = load_mroz(ROOT / "data" / "mroz.csv")
    oracle = json.loads((ROOT / "data" / "stata_oracle.json").read_text(encoding="utf-8"))
    return {
        "df": df,
        "oracle": oracle,
        "X": design_matrix(df, MROZ_X_COLS),
        "y_inlf": df["inlf"].to_numpy(dtype=np.float64),
        "y_hours": df["hours"].to_numpy(dtype=np.float64),
        "Xh": design_matrix(df, MROZ_HECK_X_COLS),
        "Zh": design_matrix(df, MROZ_HECK_Z_COLS),
        "y_w": df["lwage"].fillna(0.0).to_numpy(dtype=np.float64),
    }


def _run_raw_rc(binary: pathlib.Path, payload: bytes) -> int:
    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "in.bin"
        out_p = pathlib.Path(td) / "out.bin"
        in_p.write_bytes(payload)
        proc = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, check=False)
        return proc.returncode


# ==============================================================================
# 1. Deep-Tail Transcendental & Inverse Mills Ratio Accuracy (z in [-30, +30])
# ==============================================================================


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_transcendentals_and_deep_tail_mills_ratio(binary: pathlib.Path) -> None:
    knots = np.array(
        [
            -30.0, -25.0, -20.0, -15.0, -10.0, -5.66, -5.656854249492381, -5.65,
            -2.5, -0.663, -0.6629126073623883, -0.662, -1e-6, 0.0, 1e-6,
            0.662, 0.663, 2.5, 5.65, 5.66, 10.0, 15.0, 20.0, 25.0, 30.0,
        ],
        dtype=np.float64,
    )
    zs = np.concatenate([np.linspace(-30.0, 30.0, 601), knots])
    res = run_binary(binary, pack_probe(zs))
    mat = res.values.reshape(-1, 6)
    assert np.all(np.isfinite(mat)), f"{binary.name} produced non-finite probe outputs"

    ref_exp = np.exp(zs)
    ref_ln = np.log(np.abs(zs) + 1e-6)
    ref_phi = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * zs**2)
    ref_Phi = ndtr(zs)
    ref_lp = log_ndtr(zs)
    ref_imr = np.where(
        zs <= 0.0,
        math.sqrt(2.0 / math.pi) / erfcx(-zs / math.sqrt(2.0)),
        ref_phi / ref_Phi,
    )

    # True unfloored relative errors (every non-zero reference value included!)
    assert np.max(np.abs(mat[:, 0] - ref_exp) / np.abs(ref_exp)) < 2e-14
    ln_nz = ref_ln != 0.0
    assert np.max(np.abs(mat[ln_nz, 1] - ref_ln[ln_nz]) / np.abs(ref_ln[ln_nz])) < 2e-15
    assert np.max(np.abs(mat[:, 2] - ref_phi) / np.abs(ref_phi)) < 2e-14
    assert np.max(np.abs(mat[:, 3] - ref_Phi) / np.abs(ref_Phi)) < 5e-13
    lp_nz = ref_lp != 0.0
    assert np.max(np.abs(mat[lp_nz, 4] - ref_lp[lp_nz]) / np.abs(ref_lp[lp_nz])) < 5e-13
    assert np.max(np.abs(mat[:, 4] - ref_lp)) < 5e-13
    neg_tail = zs <= 0.0
    assert np.max(np.abs(mat[neg_tail, 4] - ref_lp[neg_tail]) / np.abs(ref_lp[neg_tail])) < 2e-15
    assert np.max(np.abs(mat[:, 5] - ref_imr) / np.abs(ref_imr)) < 2e-14

    # Explicit check on extreme negative tail z = -30 (IMR ~ 30.03329637837...)
    idx_m30 = int(np.argmin(np.abs(zs - (-30.0))))
    assert abs(mat[idx_m30, 5] - ref_imr[idx_m30]) / ref_imr[idx_m30] < 1e-14
    assert abs(mat[idx_m30, 4] - ref_lp[idx_m30]) / abs(ref_lp[idx_m30]) < 1e-14


# ==============================================================================
# 2. Exact Parity vs Live StataNow SE + Python statsmodels + Both C Baselines
# ==============================================================================


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_logit_parity_vs_stata_and_statsmodels(binary: pathlib.Path, mroz_data: dict) -> None:
    payload = pack_single(MODE_LOGIT, mroz_data["y_inlf"], mroz_data["X"])
    res = run_binary(binary, payload)
    ref = mroz_data["oracle"]["models"]["logit"]
    ref_b = np.array([ref["coefs"][f"inlf:{c}"] for c in MROZ_X_COLS + ["_cons"]])
    ref_se = np.array([ref["ses"][f"inlf:{c}"] for c in MROZ_X_COLS + ["_cons"]])
    ref_ame = np.array([mroz_data["oracle"]["ames"]["logit"]["dydx"][c] for c in MROZ_X_COLS])

    assert abs(res.ll - ref["ll"]) < 1e-11
    assert np.max(np.abs(res.values[:8] - ref_b)) < 1e-12
    assert np.max(np.abs(res.values[8:16] - ref_se)) < 1e-12
    assert np.max(np.abs(res.values[16:23] - ref_ame)) < 1e-13

    if binary == ARM_BIN:
        sm_fit = sm.Logit(mroz_data["y_inlf"], mroz_data["X"]).fit(disp=False, method="newton", tol=1e-13)
        assert abs(res.ll - sm_fit.llf) < 1e-12
        assert np.max(np.abs(res.values[:8] - sm_fit.params)) < 1e-12
        assert np.max(np.abs(res.values[8:16] - sm_fit.bse)) < 1e-12


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_probit_parity_vs_stata_and_statsmodels(binary: pathlib.Path, mroz_data: dict) -> None:
    payload = pack_single(MODE_PROBIT, mroz_data["y_inlf"], mroz_data["X"])
    res = run_binary(binary, payload)
    ref = mroz_data["oracle"]["models"]["probit"]
    ref_b = np.array([ref["coefs"][f"inlf:{c}"] for c in MROZ_X_COLS + ["_cons"]])
    ref_se = np.array([ref["ses"][f"inlf:{c}"] for c in MROZ_X_COLS + ["_cons"]])
    ref_ame = np.array([mroz_data["oracle"]["ames"]["probit"]["dydx"][c] for c in MROZ_X_COLS])

    assert abs(res.ll - ref["ll"]) < 1e-11
    assert np.max(np.abs(res.values[:8] - ref_b)) < 1e-12
    assert np.max(np.abs(res.values[8:16] - ref_se)) < 1e-12
    assert np.max(np.abs(res.values[16:23] - ref_ame)) < 1e-13

    if binary == ARM_BIN:
        sm_fit = sm.Probit(mroz_data["y_inlf"], mroz_data["X"]).fit(disp=False, method="newton", tol=1e-13)
        assert abs(res.ll - sm_fit.llf) < 1e-12
        assert np.max(np.abs(res.values[:8] - sm_fit.params)) < 1e-12
        assert np.max(np.abs(res.values[8:16] - sm_fit.bse)) < 1e-12


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_tobit_parity_vs_stata(binary: pathlib.Path, mroz_data: dict) -> None:
    payload = pack_single(MODE_TOBIT, mroz_data["y_hours"], mroz_data["X"])
    res = run_binary(binary, payload)
    ref = mroz_data["oracle"]["models"]["tobit"]
    ref_b = np.array([ref["coefs"][f"hours:{c}"] for c in MROZ_X_COLS + ["_cons"]])
    ref_se = np.array([ref["ses"][f"hours:{c}"] for c in MROZ_X_COLS + ["_cons"]])
    ref_var = ref["coefs"]["/var(e.hours)"]
    ref_se_var = ref["ses"]["/var(e.hours)"]
    ref_ame = np.array([mroz_data["oracle"]["ames"]["tobit"]["dydx"][c] for c in MROZ_X_COLS])

    assert abs(res.ll - ref["ll"]) < 1e-10
    assert np.max(np.abs(res.values[:8] - ref_b) / np.maximum(np.abs(ref_b), 1.0)) < 1e-9
    assert np.max(np.abs(res.values[8:16] - ref_se) / np.maximum(np.abs(ref_se), 1.0)) < 1e-9
    assert abs(res.values[26] - ref_var) / ref_var < 1e-9
    assert abs(res.values[27] - ref_se_var) / ref_se_var < 1e-9
    assert np.max(np.abs(res.values[16:23] - ref_ame) / np.maximum(np.abs(ref_ame), 1.0)) < 1e-9

    if binary == ARM_BIN:
        for c_bin in (C_SIMD_BIN, C_SCALAR_BIN):
            c_res = run_binary(c_bin, payload)
            assert abs(res.ll - c_res.ll) < 1e-11
            assert np.max(np.abs(res.values - c_res.values) / np.maximum(np.abs(c_res.values), 1.0)) < 1e-13


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_heckman_2step_parity_vs_stata(binary: pathlib.Path, mroz_data: dict) -> None:
    payload = pack_heckman(MODE_HECKMAN_2STEP, mroz_data["y_inlf"], mroz_data["y_w"], mroz_data["Xh"], mroz_data["Zh"])
    res = run_binary(binary, payload)
    ref = mroz_data["oracle"]["models"]["heckman_2step"]
    ref_th2 = np.array(
        [ref["coefs"][f"lwage:{c}"] for c in MROZ_HECK_X_COLS + ["_cons"]] + [ref["coefs"]["/mills:lambda"]]
    )
    ref_se2 = np.array(
        [ref["ses"][f"lwage:{c}"] for c in MROZ_HECK_X_COLS + ["_cons"]] + [ref["ses"]["/mills:lambda"]]
    )
    ref_g = np.array([ref["coefs"][f"inlf:{c}"] for c in MROZ_HECK_Z_COLS + ["_cons"]])
    ref_seg = np.array([ref["ses"][f"inlf:{c}"] for c in MROZ_HECK_Z_COLS + ["_cons"]])

    assert np.max(np.abs(res.values[0:5] - ref_th2)) < 1e-12
    assert np.max(np.abs(res.values[5:10] - ref_se2)) < 1e-12
    assert np.max(np.abs(res.values[10:18] - ref_g)) < 1e-12
    # Stata `heckman, twostep` runs Stage-1 probit at default tolerance (3.9e-10 SE diff vs nrtolerance(1e-12))
    assert np.max(np.abs(res.values[18:26] - ref_seg)) < 1e-9
    ref_prob = mroz_data["oracle"]["models"]["probit"]
    ref_seg_tight = np.array([ref_prob["ses"][f"inlf:{c}"] for c in MROZ_HECK_Z_COLS + ["_cons"]])
    assert np.max(np.abs(res.values[18:26] - ref_seg_tight)) < 1e-12
    assert abs(res.values[26] - ref["extra"]["rho"]) < 1e-12
    assert abs(res.values[27] - ref["extra"]["sigma"]) < 1e-12
    assert abs(res.values[28] - ref["extra"]["lambda"]) < 1e-12


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_heckman_mle_parity_vs_stata(binary: pathlib.Path, mroz_data: dict) -> None:
    payload = pack_heckman(MODE_HECKMAN_MLE, mroz_data["y_inlf"], mroz_data["y_w"], mroz_data["Xh"], mroz_data["Zh"])
    res = run_binary(binary, payload)
    ref = mroz_data["oracle"]["models"]["heckman_mle"]
    ref_psi = np.array(
        [ref["coefs"][f"lwage:{c}"] for c in MROZ_HECK_X_COLS + ["_cons"]]
        + [ref["coefs"][f"inlf:{c}"] for c in MROZ_HECK_Z_COLS + ["_cons"]]
        + [ref["coefs"]["/athrho"], ref["coefs"]["/lnsigma"]]
    )
    ref_se = np.array(
        [ref["ses"][f"lwage:{c}"] for c in MROZ_HECK_X_COLS + ["_cons"]]
        + [ref["ses"][f"inlf:{c}"] for c in MROZ_HECK_Z_COLS + ["_cons"]]
        + [ref["ses"]["/athrho"], ref["ses"]["/lnsigma"]]
    )

    assert abs(res.ll - ref["ll"]) < 1e-11
    assert np.max(np.abs(res.values[0:14] - ref_psi)) < 1e-12
    assert np.max(np.abs(res.values[14:28] - ref_se)) < 1e-12
    assert abs(res.values[28] - ref["extra"]["rho"]) < 1e-12
    assert abs(res.values[29] - ref["extra"]["sigma"]) < 1e-12
    assert abs(res.values[30] - ref["extra"]["lambda"]) < 1e-12


def test_bootstrap_and_multispec_parity_across_engines(mroz_data: dict) -> None:
    # Mode 5: Bootstrap parity (all 4 subtypes, 50 reps in test for speed; 1000 reps in benchmark)
    for sub, payload in (
        (0, pack_single(MODE_BOOTSTRAP, mroz_data["y_inlf"], mroz_data["X"], flags=0, n_reps=50, seed=42)),
        (1, pack_single(MODE_BOOTSTRAP, mroz_data["y_inlf"], mroz_data["X"], flags=1, n_reps=50, seed=42)),
        (2, pack_single(MODE_BOOTSTRAP, mroz_data["y_hours"], mroz_data["X"], flags=2, n_reps=50, seed=42)),
        (
            3,
            pack_heckman(
                MODE_BOOTSTRAP,
                mroz_data["y_inlf"],
                mroz_data["y_w"],
                mroz_data["Xh"],
                mroz_data["Zh"],
                flags=3,
                n_reps=50,
                seed=42,
            ),
        ),
    ):
        r_arm = run_binary(ARM_BIN, payload)
        r_simd = run_binary(C_SIMD_BIN, payload)
        r_sc = run_binary(C_SCALAR_BIN, payload)
        assert r_arm.iters == r_simd.iters == r_sc.iters == 50, f"subtype {sub} conv mismatch"
        assert np.max(np.abs(r_arm.values - r_simd.values) / np.maximum(np.abs(r_simd.values), 1.0)) < 1e-11
        assert np.max(np.abs(r_arm.values - r_sc.values) / np.maximum(np.abs(r_sc.values), 1.0)) < 1e-11

    # Mode 6: Multi-spec sweep parity across ALL THREE subtypes (Logit=0, Probit=1, Tobit=2) and ALL THREE engines!
    masks_all = [((1 << 7) | m) for m in range(1, 128)]
    ln_n = math.log(len(mroz_data["y_inlf"]))
    for sub, y_vec, masks in (
        (0, mroz_data["y_inlf"], masks_all[:16] + [255]),
        (1, mroz_data["y_inlf"], masks_all),
        (2, mroz_data["y_hours"], masks_all[:16] + [255]),
    ):
        payload_ms = pack_multispec(y_vec, mroz_data["X"], masks, subtype=sub)
        r_arm = run_binary(ARM_BIN, payload_ms)
        r_simd = run_binary(C_SIMD_BIN, payload_ms)
        r_sc = run_binary(C_SCALAR_BIN, payload_ms)
        assert r_arm.iters == r_simd.iters == r_sc.iters == len(masks)
        assert np.max(np.abs(r_arm.values - r_simd.values)) < 1e-10, f"sweep subtype {sub} vs NEON-C mismatch"
        assert np.max(np.abs(r_arm.values - r_sc.values)) < 1e-10, f"sweep subtype {sub} vs Scalar-C mismatch"
        # Directly verify AIC and BIC formulas against math.log(N)
        rows = r_arm.values.reshape(-1, 4)
        for sp_idx, m in enumerate(masks):
            sll, aic, bic, ks = rows[sp_idx]
            assert int(ks) == m.bit_count()
            kpar = ks + (1.0 if sub == 2 else 0.0)
            assert abs(aic - (-2.0 * sll + 2.0 * kpar)) < 1e-10
            assert abs(bic - (-2.0 * sll + ln_n * kpar)) < 1e-10


# ==============================================================================
# 3. Malformed, Overflow, NaN, Singularity, Separation & Non-Convergence Safety
# ==============================================================================


@pytest.mark.parametrize("binary", ALL_BINS, ids=["arm64", "c_simd", "c_scalar"])
def test_safety_malformed_overflow_nan_separation_singularity(binary: pathlib.Path, mroz_data: dict) -> None:
    # 1. Bad CLI argc -> exit 1
    p = subprocess.run([str(binary)], capture_output=True, check=False)
    assert p.returncode == 1

    # 2. Missing file -> exit 2; short file (< 64 B) -> exit 2
    assert _run_raw_rc(binary, b"short") == 2

    # 3. Bad magic -> exit 3
    bad_magic = struct.pack("<8Q", 0xDEADBEEF, 0, 10, 2, 0, 0, 50, 0) + b"\x00" * 240
    assert _run_raw_rc(binary, bad_magic) == 3

    # 4. Out-of-bounds / overflow dimensions across ALL modes 0..7 -> exit 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, 0, 2_000_000, 8, 0, 0, 50, 0)) == 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, 0, 100, 30, 0, 0, 50, 0)) == 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, 99, 100, 2, 0, 0, 50, 0)) == 3
    # Non-zero / overflow K2 on Modes 0, 1, 2, 5 (flags<=2), 6 -> exit 3
    for bad_k2 in (1, 1 << 60, (1 << 64) - 1):
        for m in (MODE_LOGIT, MODE_PROBIT, MODE_TOBIT):
            assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, m, 10, 2, bad_k2, 0, 50, 0) + b"\x00" * 240) == 3
        assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_BOOTSTRAP, 10, 2, bad_k2, 1, 5, 42) + b"\x00" * 240) == 3
        assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_MULTISPEC, 10, 2, bad_k2, 1, 1, 0) + b"\x00" * 248) == 3
    # Invalid K2 (0 or > MAX_K or overflow) on Modes 3, 4, 5 (flags==3) -> exit 3
    for bad_k2 in (0, 25, 1 << 60):
        for m in (MODE_HECKMAN_2STEP, MODE_HECKMAN_MLE):
            assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, m, 10, 2, bad_k2, 0, 50, 0) + b"\x00" * 400) == 3
        assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_BOOTSTRAP, 10, 2, bad_k2, 3, 5, 42) + b"\x00" * 400) == 3
    # Non-zero / overflow K1 or K2 on Mode 7 (Probe) -> exit 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_PROBE, 4, 1, 0, 0, 0, 0) + b"\x00" * 32) == 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_PROBE, 4, 0, 1, 0, 0, 0) + b"\x00" * 32) == 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_PROBE, 4, 1 << 60, 1 << 60, 0, 0, 0) + b"\x00" * 32) == 3
    # 64-bit n_reps wraparound ((1 << 32) + 50) on Modes 0..4 -> exit 3 (must not narrow to int 50!)
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_LOGIT, 10, 2, 0, 0, (1 << 32) + 50, 0) + b"\x00" * 240) == 3
    assert _run_raw_rc(binary, struct.pack("<8Q", MAGIC_IN, MODE_HECKMAN_MLE, 10, 2, 2, 0, (1 << 32) + 50, 0) + b"\x00" * 480) == 3
    # Invalid Mode 6 sweep masks (0, bit >= K1, high bit set) -> exit 3
    for bad_mask in (0, 1 << 8, (1 << 63) | 1):
        bad_ms = pack_multispec(mroz_data["y_inlf"], mroz_data["X"], [bad_mask], subtype=1)
        assert _run_raw_rc(binary, bad_ms) == 3

    # 5. Truncated payload (short by 8 bytes) -> exit 3
    valid_logit = pack_single(MODE_LOGIT, mroz_data["y_inlf"], mroz_data["X"])
    assert _run_raw_rc(binary, valid_logit[:-8]) == 3

    # 6. NaN and +Inf in X -> exit 8
    X_nan = mroz_data["X"].copy()
    X_nan[10, 2] = float("nan")
    assert _run_raw_rc(binary, pack_single(MODE_LOGIT, mroz_data["y_inlf"], X_nan)) == 8
    X_inf = mroz_data["X"].copy()
    X_inf[0, 0] = float("inf")
    assert _run_raw_rc(binary, pack_single(MODE_PROBIT, mroz_data["y_inlf"], X_inf)) == 8

    # 7. Out-of-domain y (non-binary in Logit, negative in Tobit) -> exit 8
    y_bad = mroz_data["y_inlf"].copy()
    y_bad[5] = 2.0
    assert _run_raw_rc(binary, pack_single(MODE_LOGIT, y_bad, mroz_data["X"])) == 8
    y_neg = mroz_data["y_hours"].copy()
    y_neg[0] = -5.0
    assert _run_raw_rc(binary, pack_single(MODE_TOBIT, y_neg, mroz_data["X"])) == 8

    # 8. Rank-deficient (collinear duplicate column) -> exit 9
    X_col = np.column_stack([mroz_data["X"][:, 0], mroz_data["X"][:, 0], np.ones(len(mroz_data["y_inlf"]))])
    assert _run_raw_rc(binary, pack_single(MODE_PROBIT, mroz_data["y_inlf"], X_col)) == 9

    # 9. Perfect separation in Logit & Probit -> deterministic exit 9
    x_sep = np.linspace(-5.0, 5.0, 100)
    y_sep = (x_sep > 0.0).astype(np.float64)
    X_sep = np.column_stack([x_sep, np.ones_like(x_sep)])
    rc_sep_l = _run_raw_rc(binary, pack_single(MODE_LOGIT, y_sep, X_sep, n_reps=50))
    rc_sep_p = _run_raw_rc(binary, pack_single(MODE_PROBIT, y_sep, X_sep, n_reps=50))
    assert rc_sep_l == 9, f"Expected deterministic exit 9 on Logit separation, got {rc_sep_l}"
    assert rc_sep_p == 9, f"Expected deterministic exit 9 on Probit separation, got {rc_sep_p}"

    # 10. Non-convergence (max_iter = 1) -> exit 10
    assert _run_raw_rc(binary, pack_single(MODE_LOGIT, mroz_data["y_inlf"], mroz_data["X"], n_reps=1)) == 10
    assert _run_raw_rc(binary, pack_single(MODE_PROBIT, mroz_data["y_inlf"], mroz_data["X"], n_reps=1)) == 10
    assert _run_raw_rc(binary, pack_single(MODE_TOBIT, mroz_data["y_hours"], mroz_data["X"], n_reps=1)) == 10
