"""Raw ARM64 + 128-bit NEON FP64 Mach-O emitter for limdep-silicon.

Emits a standalone macOS Apple Silicon executable (`dist/limdep_arm64`, <= 65,536 B)
directly from pure-Python AArch64 machine-code words:
  - Zero C compiler, zero assembler, zero linker, zero libc/libm calls (`nm -u` empty)
  - Direct XNU BSD syscalls (`svc #0x80`) + hardware `CNTVCT_EL0` / `CNTFRQ_EL0` timing
  - 2-wide NEON FP64 `exp_2d`, `ln_2d`, and fused `norm_stats_2d` (phi, Phi, logPhi, IMR)
    with Cody (1969) Table I/II + 36-step 2-wide NEON Laplace continued fraction for
    deep tails (accurate to ~1e-15 over z in [-30, +30])
  - Mode 0: Logit MLE + OIM SEs + Average Marginal Effects (AMEs)
  - Mode 1: Probit MLE + OIM SEs + AMEs
  - Mode 2: Left-censored Tobit MLE at 0 (Olsen globally concave) + OIM SEs + AMEs
  - Mode 3: Heckman 2-Step + exact Heckman (1979) / Greene (1981) asymptotic SEs
  - Mode 4: Heckman Full MLE (analytical gradient & exact analytical Hessian) + OIM SEs
  - Mode 5: Deterministic pairs bootstrap (splitmix64 integer weights, Logit/Probit/Tobit/Heck2S)
  - Mode 6: Multi-specification covariate bitmask sweep (LL, AIC, BIC)
  - Mode 7: Transcendental & deep-tail accuracy probe
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_write_file_subroutine,
)

MAGIC_IN = 0x314D444C494C534E
MAGIC_OUT = 0x314F444C494C534E
MAX_N = 1_000_000
MAX_K = 24
MAX_BOOT = 10_000
MAX_SPECS = 1_024
MAX_P = 52  # 24 + 24 + 2 + margin

# Workspace base register (callee-saved across all subroutines)
WS = 28

# Workspace header fields (offsets 0..248, accessible via direct LDR/STR [WS, #off])
WS_IN_MAP = 0
WS_FILE_SIZE = 8
WS_MODE = 16
WS_N = 24
WS_K1 = 32
WS_K2 = 40
WS_FLAGS = 48
WS_NREPS = 56
WS_SEED = 64
WS_NPAD = 72
WS_MAXITER = 80
WS_T0 = 88
WS_CNTFRQ = 96
WS_OUT_BUF = 104
WS_OUT_BYTES = 112
WS_NOUT_F64 = 120

WS_S_PAD = 128
WS_Y_PAD = 136
WS_X_PAD = 144
WS_Z_PAD = 152
WS_WT_UNIT = 160
WS_WT_BUF = 168
WS_ETA = 176
WS_RVEC = 184
WS_HVEC = 192
WS_LAM_BUF = 200
WS_DEL_BUF = 208
WS_W_MAT = 216
WS_OUT_PATH = 224
WS_RNG_STATE = 232
WS_LL_TMP = 240
WS_ITERS_TMP = 248
WS_LNN = 256  # dedicated slot for Mode 6 ln(N) (never overwritten by WS_AUX)

# Fixed-size scratch arrays inside WS (aligned to 64 bytes, 128 KiB total static arena)
WS_H = 0x0400  # 52*52*8 = 21,632 B (ends 0x5880)
WS_HWORK = 0x5C00  # 21,632 B (ends 0xB080)
WS_V = 0xB400  # 21,632 B (ends 0x10880)
WS_VG = 0x10C00  # 24*24*8 = 4,608 B
WS_A_MAT = 0x12000  # 25*25*8 = 5,000 B
WS_C_MAT = 0x13400  # 25*25*8 = 5,000 B
WS_M_MAT = 0x14800  # 25*24*8 = 4,800 B
WS_MV_MAT = 0x15C00  # 25*24*8 = 4,800 B
WS_AC_MAT = 0x17000  # 25*25*8 = 5,000 B
WS_VTH = 0x18400  # 25*25*8 = 5,000 B
WS_G = 0x19800  # 64*8 = 512 B
WS_STEP = 0x19A00  # 512 B
WS_BTRY = 0x19C00  # 512 B
WS_THETA = 0x19E00  # 512 B
WS_TH2 = 0x1A000  # 512 B
WS_GAMMA1 = 0x1A200  # 512 B
WS_WTY = 0x1A400  # 512 B
WS_EST = 0x1A600  # 512 B
WS_BSUM = 0x1A800  # 512 B
WS_BSUM2 = 0x1AA00  # 512 B
WS_AUX = 0x1AC00  # 512 B (misc scalars: rho, sigma, se_sigma, se_var, etc.)
WS_STATIC_SIZE = 0x20000  # 128 KiB static scratch arena

LN2 = math.log(2.0)
LN2_HI = 0.6931471803691238
LN2_LO = 1.9082149292705877e-10
INV_LN2 = 1.0 / LN2
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
INV_SQRT_2 = 1.0 / math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _ws_addr(asm: Arm64Asm, rd: int, offset: int) -> None:
    """Compute rd = WS + offset without touching SP or XZR."""
    if offset == 0:
        asm.mov(rd, WS)
    elif offset < 4096:
        asm.add_imm(rd, WS, offset)
    elif (offset & 0xFFF) == 0 and (offset >> 12) < 4096:
        asm.add_imm(rd, WS, offset >> 12, shift12=True)
    else:
        asm.mov_imm64(rd, offset)
        asm.add(rd, WS, rd)


def _emit_branch_if_nonfinite(asm: Arm64Asm, d_reg: int, scratch_x: int, target: str) -> None:
    """Branch to target if FP64 d_reg is NaN or +/-Inf (exponent == 0x7FF)."""
    asm.fmov_x_d(scratch_x, d_reg)
    asm.ubfx(scratch_x, scratch_x, 52, 11)
    asm.cmp_imm(scratch_x, 0x7FF)
    asm.b_cond("eq", target)


def _add_rodata_constants(asm: Arm64Asm) -> None:
    # 1. Table for _neon_exp_2d (16-byte aligned entries):
    # [0]=-708, [16]=709, [32]=INV_LN2, [48]=LN2_HI, [64]=LN2_LO, [80]=1023 (int64 x2),
    # [96..272] = 1/11!, 1/10!, ..., 1/1!, 1.0
    exp_tbl = bytearray()
    for v in (-708.0, 709.0, INV_LN2, LN2_HI, LN2_LO):
        exp_tbl.extend(struct.pack("<dd", v, v))
    exp_tbl.extend(struct.pack("<qq", 1023, 1023))
    for k in range(11, 0, -1):
        c = 1.0 / math.factorial(k)
        exp_tbl.extend(struct.pack("<dd", c, c))
    exp_tbl.extend(struct.pack("<dd", 1.0, 1.0))
    asm.add_rodata("c_exp_tbl", bytes(exp_tbl), align=16)

    # 2. Table for _neon_log_2d (16-byte aligned):
    # [0]=sqrt(1/2) bits, [16]=1.0, [32]=LN2, [48..192]=2/19..2/1
    log_tbl = bytearray()
    log_tbl.extend(struct.pack("<QQ", 0x3FE6A09E667F3BCD, 0x3FE6A09E667F3BCD))
    log_tbl.extend(struct.pack("<dd", 1.0, 1.0))
    log_tbl.extend(struct.pack("<dd", LN2, LN2))
    for denom in (19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        c = 2.0 / denom
        log_tbl.extend(struct.pack("<dd", c, c))
    asm.add_rodata("c_log_tbl", bytes(log_tbl), align=16)

    # 3. Table for _neon_norm_stats_2d (16-byte aligned):
    # [0]=INV_SQRT_2, [16]=0.5, [32]=1.0, [48]=0.46875, [64]=4.0,
    # [80]=INV_SQRT_PI, [96]=INV_SQRT_2PI, [112]=SQRT_2_OVER_PI, [128]=LN2,
    # [144]=1e-3, [160]=1e-300, [176]=0.2, [192]=0.25, [208]=1/3
    norm_tbl = bytearray()
    for v in (
        INV_SQRT_2,
        0.5,
        1.0,
        0.46875,
        4.0,
        INV_SQRT_PI,
        INV_SQRT_2PI,
        SQRT_2_OVER_PI,
        LN2,
        1e-3,
        1e-300,
        0.2,
        0.25,
        1.0 / 3.0,
    ):
        norm_tbl.extend(struct.pack("<dd", v, v))
    asm.add_rodata("c_norm_tbl", bytes(norm_tbl), align=16)

    # Cody Table I: A[4], A[0..3], B[0..3] (9 x 16B = 144B)
    cody1 = bytearray()
    for v in (
        1.85777706184603153e-1,
        3.16112374387056560e00,
        2.36012909523441209e01,
        1.13864154151050156e02,
        2.44024637934444173e02,
        3.77485237685302021e02,
        1.28261652607737228e03,
        3.20937758913846947e03,
        2.84423683343917062e03,
    ):
        cody1.extend(struct.pack("<dd", v, v))
    asm.add_rodata("c_cody1", bytes(cody1), align=16)

    # Cody Table II: C[8], then pairs (C[i], D[i]) for i=0..7 (17 x 16B = 272B)
    cody2 = bytearray()
    c_vals = (
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
    )
    d_vals = (
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    )
    cody2.extend(struct.pack("<dd", 2.15311535474403846e-8, 2.15311535474403846e-8))
    if len(c_vals) != len(d_vals):
        raise ValueError("Cody Table II numerator/denominator length mismatch")
    for cv, dv in zip(c_vals, d_vals):
        cody2.extend(struct.pack("<dd", cv, cv))
        cody2.extend(struct.pack("<dd", dv, dv))
    asm.add_rodata("c_cody2", bytes(cody2), align=16)

    # Shared 2D vector constants
    asm.add_f64x2_const("c_zero_2d", 0.0)
    asm.add_f64x2_const("c_one_2d", 1.0)
    asm.add_f64x2_const("c_two_2d", 2.0)
    asm.add_f64x2_const("c_half_2d", 0.5)
    asm.add_f64x2_const("c_nhalf_2d", -0.5)
    asm.add_f64x2_const("c_1e6m_2d", 1e-6)

    # Shared scalar constants
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_negone", -1.0)
    asm.add_f64_const("c_two", 2.0)
    asm.add_f64_const("c_negtwo", -2.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_nhalf", -0.5)
    asm.add_f64_const("c_095", 0.95)
    asm.add_f64_const("c_n095", -0.95)
    asm.add_f64_const("c_8", 8.0)
    asm.add_f64_const("c_10", 10.0)
    asm.add_f64_const("c_20", 20.0)
    asm.add_f64_const("c_1e4", 1e4)
    asm.add_f64_const("c_1e5", 1e5)
    asm.add_f64_const("c_1e3m", 1e-3)
    asm.add_f64_const("c_1e6m", 1e-6)
    asm.add_f64_const("c_1e8m", 1e-8)
    asm.add_f64_const("c_1e9m", 1e-9)
    asm.add_f64_const("c_1e11m", 1e-11)
    asm.add_f64_const("c_1e12m", 1e-12)
    asm.add_f64_const("c_1e13m", 1e-13)
    asm.add_f64_const("c_1e14m", 1e-14)
    asm.add_f64_const("c_1e18m", 1e-18)
    asm.add_f64_const("c_nhalf_log2pi", -HALF_LOG_2PI)
    asm.add_u64_const("c_nan", 0x7FF8000000000000)


# ==============================================================================
# PART B: 2-WIDE NEON FP64 TRANSCENDENTALS (v0..v7 scratch only for exp/log!)
# ==============================================================================


def _emit_neon_exp_2d(asm: Arm64Asm) -> None:
    """v0.2d = exp(v0.2d). Clobbers v0..v7, x9. Preserves v8..v31, x0..x8, x10..x28."""
    asm.label("_neon_exp_2d")
    asm.adr(9, "c_exp_tbl")
    asm.ldr_q(1, 9, 0)  # v1 = -708.0
    asm.ldr_q(2, 9, 16)  # v2 = 709.0
    # under = (v0 < -708.0) -> save mask in v7
    asm.fcmgt_2d(7, 1, 0)  # v7 = (-708.0 > v0) = (v0 < -708.0)
    asm.fmax_2d(0, 0, 1)
    asm.fmin_2d(0, 0, 2)  # v0 = xc clamped to [-708, 709]

    asm.ldr_q(1, 9, 32)  # INV_LN2
    asm.fmul_2d(2, 0, 1)
    asm.frintn_2d(2, 2)  # v2 = kf
    asm.fcvtns_2d(3, 2)  # v3 = ki (int64x2)
    asm.ldr_q(4, 9, 48)  # LN2_HI
    asm.ldr_q(5, 9, 64)  # LN2_LO
    asm.fmls_2d(0, 2, 4)  # r = xc - kf * LN2_HI
    asm.fmls_2d(0, 2, 5)  # r -= kf * LN2_LO

    # Horner degree-11 polynomial: v4 = 1/11! .. 1.0
    asm.ldr_q(4, 9, 96)  # 1/11!
    for off in range(112, 288, 16):
        asm.ldr_q(5, 9, off)
        asm.fmla_2d(5, 4, 0)  # v5 = c_k + v4 * r
        asm.orr_v16b(4, 5, 5)  # v4 = v5

    # Reconstruct 2^ki = (ki + 1023) << 52
    asm.ldr_q(5, 9, 80)  # 1023
    asm.add_2d(3, 3, 5)
    asm.shl_2d(3, 3, 52)
    asm.fmul_2d(0, 4, 3)

    # Zero underflowing lanes
    asm.eor_v16b(1, 1, 1)
    asm.bsl_v16b(7, 1, 0)  # v7 = under ? 0.0 : v0
    asm.orr_v16b(0, 7, 7)
    asm.ret()


def _emit_neon_log_2d(asm: Arm64Asm) -> None:
    """v0.2d = ln(v0.2d). Clobbers v0..v7, x9. Preserves v8..v31, x0..x8, x10..x28."""
    asm.label("_neon_log_2d")
    asm.adr(9, "c_log_tbl")
    asm.ldr_q(1, 9, 0)  # sqrt(1/2) bits
    asm.sub_2d(2, 0, 1)
    asm.sshr_2d(2, 2, 52)  # e (int64x2)
    asm.shl_2d(3, 2, 52)
    asm.sub_2d(0, 0, 3)  # m in [sqrt(1/2), sqrt(2)]
    asm.scvtf_2d(2, 2)  # ef (FP64)

    asm.ldr_q(1, 9, 16)  # 1.0
    asm.fsub_2d(3, 0, 1)  # m - 1
    asm.fadd_2d(4, 0, 1)  # m + 1
    asm.fdiv_2d(3, 3, 4)  # z = (m - 1)/(m + 1)
    asm.fmul_2d(4, 3, 3)  # s = z^2

    asm.ldr_q(5, 9, 48)  # 2/19
    for off in range(64, 208, 16):
        asm.ldr_q(6, 9, off)
        asm.fmla_2d(6, 5, 4)  # c_k + v5 * s
        asm.orr_v16b(5, 6, 6)

    asm.ldr_q(1, 9, 32)  # LN2
    asm.fmul_2d(0, 2, 1)  # ef * LN2
    asm.fmla_2d(0, 5, 3)  # + poly * z
    asm.ret()


def _emit_neon_norm_stats_2d(asm: Arm64Asm) -> None:
    """Fused 2-wide NEON normal PDF, CDF, log-CDF, and Inverse Mills Ratio.

    Input:  v0.2d = z
    Output: v0.2d = phi(z), v1.2d = Phi(z), v2.2d = logPhi(z), v3.2d = imr(z)
    Preserves v8..v15, x0..x8, x19..x28. Uses v16..v31 across _neon_exp_2d / _neon_log_2d (zero spills!).
    Clobbers x9, x10, x11, v0..v7, v16..v31.
    """
    asm.label("_neon_norm_stats_2d")
    asm.stp_pre(FP, LR, SP, -16)

    asm.adr(10, "c_norm_tbl")
    asm.orr_v16b(16, 0, 0)  # v16 = z
    asm.fabs_2d(17, 16)  # |z|
    asm.ldr_q(1, 10, 0)  # INV_SQRT_2
    asm.fmul_2d(17, 17, 1)  # v17 = x = |z| / sqrt(2)

    # half_z2 = 0.5 * z^2 -> v18; ez = exp(-half_z2) -> v19
    asm.fmul_2d(18, 16, 16)
    asm.ldr_q(1, 10, 16)  # 0.5
    asm.fmul_2d(18, 18, 1)  # v18 = half_z2
    asm.fneg_2d(0, 18)
    asm.bl("_neon_exp_2d")
    asm.orr_v16b(19, 0, 0)  # v19 = ez = exp(-0.5*z^2)

    # Reload norm_tbl in x10 (preserved across _neon_exp_2d)
    # Masks: m_small (x <= 0.46875) -> v20; m_tail (x > 4.0) -> v21
    asm.ldr_q(1, 10, 48)  # 0.46875
    asm.fcmge_2d(20, 1, 17)  # v20 = (0.46875 >= x) = m_small
    asm.ldr_q(2, 10, 64)  # 4.0
    asm.fcmgt_2d(21, 17, 2)  # v21 = (x > 4.0) = m_tail

    # Cody Table I: xs = min(x, 0.46875), x2 = xs^2 -> r1 = (1 - xs * P1/Q1) / max(ez, 0.5)
    asm.fmin_2d(22, 17, 1)  # v22 = xs
    asm.fmul_2d(23, 22, 22)  # v23 = x2
    asm.adr(11, "c_cody1")
    asm.ldr_q(0, 11, 0)  # p1 = A[4]
    asm.ldr_q(1, 10, 32)  # q1 = 1.0
    for idx in range(4):
        asm.ldr_q(2, 11, (1 + 2 * idx) * 16)  # A[idx]
        asm.fmla_2d(2, 0, 23)
        asm.orr_v16b(0, 2, 2)
        asm.ldr_q(3, 11, (2 + 2 * idx) * 16)  # B[idx]
        asm.fmla_2d(3, 1, 23)
        asm.orr_v16b(1, 3, 3)
    asm.fdiv_2d(0, 0, 1)  # P1/Q1
    asm.ldr_q(2, 10, 32)  # 1.0
    asm.fmls_2d(2, 22, 0)  # 1.0 - xs * (P1/Q1)
    asm.ldr_q(3, 10, 16)  # 0.5
    asm.fmax_2d(3, 19, 3)  # max(ez, 0.5)
    asm.fdiv_2d(24, 2, 3)  # v24 = r1

    # Cody Table II: xm = min(x, 4.0) -> r2 = P2/Q2
    asm.ldr_q(2, 10, 64)  # 4.0
    asm.fmin_2d(22, 17, 2)  # v22 = xm
    asm.adr(11, "c_cody2")
    asm.ldr_q(0, 11, 0)  # p2 = C[8]
    asm.ldr_q(1, 10, 32)  # q2 = 1.0
    for idx in range(8):
        asm.ldr_q(2, 11, (1 + 2 * idx) * 16)  # C[idx]
        asm.fmla_2d(2, 0, 22)
        asm.orr_v16b(0, 2, 2)
        asm.ldr_q(3, 11, (2 + 2 * idx) * 16)  # D[idx]
        asm.fmla_2d(3, 1, 22)
        asm.orr_v16b(1, 3, 3)
    asm.fdiv_2d(25, 0, 1)  # v25 = r2

    # ex = m_small ? r1 : r2 -> v25
    asm.orr_v16b(0, 20, 20)
    asm.bsl_v16b(0, 24, 25)
    asm.orr_v16b(25, 0, 0)  # v25 = ex

    # Check rare deep tail (x > 4.0): extract both 64-bit mask lanes and OR
    asm.fmov_x_d(9, 21)
    asm.umov_x_d1(11, 21)
    asm.orr_reg(9, 9, 11)
    asm.cbz(9, "_ns_no_tail")

    # 36-step 2-wide NEON Laplace continued fraction for x > 4.0
    asm.ldr_q(2, 10, 64)  # 4.0
    asm.fmax_2d(22, 17, 2)  # v22 = xt = max(x, 4.0)
    asm.eor_v16b(0, 0, 0)  # v0 = cf = 0.0
    asm.movz(9, 36)
    asm.ldr_q(3, 10, 16)  # 0.5
    asm.label("_ns_cf_loop")
    asm.scvtf_d_x(1, 9)
    asm.dup_2d_elem0(1, 1)
    asm.fmul_2d(1, 1, 3)  # 0.5 * k
    asm.fadd_2d(2, 22, 0)  # xt + cf
    asm.fdiv_2d(0, 1, 2)  # cf = (0.5*k) / (xt + cf)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_ns_cf_loop")
    asm.ldr_q(1, 10, 80)  # INV_SQRT_PI
    asm.fadd_2d(2, 22, 0)
    asm.fdiv_2d(24, 1, 2)  # v24 = r3
    asm.orr_v16b(0, 21, 21)
    asm.bsl_v16b(0, 24, 25)
    asm.orr_v16b(25, 0, 0)  # v25 = ex (tail blended)

    asm.label("_ns_no_tail")
    # phi = INV_SQRT_2PI * ez -> v26
    asm.ldr_q(1, 10, 96)  # INV_SQRT_2PI
    asm.fmul_2d(26, 1, 19)  # v26 = phi
    # q = 0.5 * ez * ex -> v27
    asm.ldr_q(1, 10, 16)  # 0.5
    asm.fmul_2d(27, 1, 19)
    asm.fmul_2d(27, 27, 25)  # v27 = q
    # is_neg = (z <= 0.0) -> v28
    asm.fcmle_2d_zero(28, 16)
    # Phi_pos = 1.0 - q -> v29; safe_Phi = max(Phi_pos, 1e-300) -> v30
    asm.ldr_q(1, 10, 32)  # 1.0
    asm.fsub_2d(29, 1, 27)  # v29 = Phi_pos
    asm.ldr_q(2, 10, 160)  # 1e-300
    asm.fmax_2d(30, 29, 2)  # v30 = safe_Phi

    # Single _neon_log_2d call on bsl(is_neg, ex, safe_Phi)!
    asm.orr_v16b(0, 28, 28)
    asm.bsl_v16b(0, 25, 30)
    asm.bl("_neon_log_2d")
    asm.orr_v16b(24, 0, 0)  # v24 = ln_val

    # lp_neg = -half_z2 - LN2 + ln_val -> v22
    asm.fneg_2d(22, 18)
    asm.ldr_q(1, 10, 128)  # LN2
    asm.fsub_2d(22, 22, 1)
    asm.fadd_2d(22, 22, 24)

    # lp_pos = (q < 1e-3) ? -q*(1 + q*(0.5 + q*(1/3 + q*(0.25 + 0.2*q)))) : ln_val -> v23
    asm.ldr_q(0, 10, 176)  # 0.2
    asm.ldr_q(1, 10, 192)  # 0.25
    asm.fmla_2d(1, 0, 27)
    asm.ldr_q(0, 10, 208)  # 1/3
    asm.fmla_2d(0, 1, 27)
    asm.ldr_q(1, 10, 16)  # 0.5
    asm.fmla_2d(1, 0, 27)
    asm.ldr_q(0, 10, 32)  # 1.0
    asm.fmla_2d(0, 1, 27)
    asm.fmul_2d(0, 0, 27)
    asm.fneg_2d(0, 0)  # lp_tay
    asm.ldr_q(1, 10, 144)  # 1e-3
    asm.fcmgt_2d(2, 1, 27)  # q < 1e-3
    asm.bsl_v16b(2, 0, 24)  # v2 = lp_pos

    # Output v2 = logPhi = is_neg ? lp_neg : lp_pos
    asm.orr_v16b(3, 28, 28)
    asm.bsl_v16b(3, 22, 2)
    asm.orr_v16b(2, 3, 3)

    # Output v1 = Phi = is_neg ? q : Phi_pos
    asm.orr_v16b(1, 28, 28)
    asm.bsl_v16b(1, 27, 29)

    # Output v3 = imr = is_neg ? (SQRT_2_OVER_PI / ex) : (phi / safe_Phi)
    asm.ldr_q(4, 10, 112)  # SQRT_2_OVER_PI
    asm.fdiv_2d(4, 4, 25)
    asm.fdiv_2d(5, 26, 30)
    asm.orr_v16b(3, 28, 28)
    asm.bsl_v16b(3, 4, 5)

    # Output v0 = phi
    asm.orr_v16b(0, 26, 26)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART C: LINEAR ALGEBRA & UTILITIES
# ==============================================================================


def _emit_utils(asm: Arm64Asm) -> None:
    # _zero_mem(x0=ptr, x1=n_bytes [multiple of 8])
    asm.label("_zero_mem")
    asm.cbz(1, "_zm_done")
    asm.movz(9, 0)
    asm.label("_zm_loop")
    asm.str(9, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.subs_imm(1, 1, 8)
    asm.b_cond("ne", "_zm_loop")
    asm.label("_zm_done")
    asm.ret()

    # _copy_mem(x0=dst, x1=src, x2=n_bytes [multiple of 8])
    asm.label("_copy_mem")
    asm.cbz(2, "_cm_done")
    asm.label("_cm_loop")
    asm.ldr(9, 1, 0)
    asm.str(9, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.add_imm(1, 1, 8)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("ne", "_cm_loop")
    asm.label("_cm_done")
    asm.ret()

    # _splitmix64(x0=&state) -> x0 = random uint64
    asm.label("_splitmix64")
    asm.ldr(9, 0, 0)
    asm.mov_imm64(10, 0x9E3779B97F4A7C15)
    asm.add(9, 9, 10)
    asm.str(9, 0, 0)
    asm.lsr_imm(10, 9, 30)
    asm.eor_reg(9, 9, 10)
    asm.mov_imm64(10, 0xBF58476D1CE4E5B9)
    asm.mul(9, 9, 10)
    asm.lsr_imm(10, 9, 27)
    asm.eor_reg(9, 9, 10)
    asm.mov_imm64(10, 0x94D049BB133111EB)
    asm.mul(9, 9, 10)
    asm.lsr_imm(10, 9, 31)
    asm.eor_reg(0, 9, 10)
    asm.ret()

    # _neon_matvec(x0=X, x1=beta, x2=eta_out, x3=N_pad, x4=K)
    # Computes eta_out[0..N_pad-1] = X * beta in 2-wide NEON. Preserves x19..x28.
    asm.label("_neon_matvec")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.mov(19, 0)  # X
    asm.mov(20, 1)  # beta
    asm.mov(21, 2)  # eta
    asm.mov(22, 3)  # N_pad

    # Zero eta
    asm.mov(0, 21)
    asm.lsl_imm(1, 22, 3)
    asm.bl("_zero_mem")

    asm.movz(9, 0)  # j = 0
    asm.label("_mv_j")
    asm.cmp(9, 4)
    asm.b_cond("hs", "_mv_done")
    asm.ldr_d_reg_lsl3(0, 20, 9)
    asm.dup_2d_elem0(0, 0)  # v0 = [beta[j], beta[j]]
    asm.mul(10, 9, 22)
    asm.add(10, 19, 10, shift_lsl=3)  # xj = X + j*N_pad*8
    asm.mov(11, 21)  # eta cursor
    asm.mov(12, 22)  # rem = N_pad (even)
    asm.label("_mv_i")
    asm.ldr_q_post(1, 10, 16)
    asm.ldr_q(2, 11, 0)
    asm.fmla_2d(2, 0, 1)
    asm.str_q_post(2, 11, 16)
    asm.subs_imm(12, 12, 2)
    asm.b_cond("ne", "_mv_i")
    asm.add_imm(9, 9, 1)
    asm.b("_mv_j")

    asm.label("_mv_done")
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # _neon_accum_gH(x0=X, x1=r_vec, x2=h_vec, x3=N_pad, x4=K, x5=g_out, x6=H_out, x7=H_stride)
    # Pure 2-wide NEON score + symmetric Hessian accumulation. Preserves x19..x28.
    asm.label("_neon_accum_gH")
    asm.movz(9, 0)  # j = 0
    asm.label("_agh_j")
    asm.cmp(9, 4)
    asm.b_cond("hs", "_agh_done")
    asm.mul(10, 9, 3)
    asm.add(10, 0, 10, shift_lsl=3)  # xj_base

    # If g_out != NULL && r_vec != NULL: g[j] = dot(r_vec, xj)
    asm.cbz(5, "_agh_no_g")
    asm.cbz(1, "_agh_no_g")
    asm.eor_v16b(0, 0, 0)
    asm.mov(11, 10)
    asm.mov(12, 1)
    asm.mov(13, 3)
    asm.label("_agh_g_loop")
    asm.ldr_q_post(1, 12, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.fmla_2d(0, 1, 2)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("ne", "_agh_g_loop")
    asm.faddp_d(0, 0)
    asm.str_d_reg_lsl3(0, 5, 9)

    asm.label("_agh_no_g")
    asm.cbz(6, "_agh_next_j")
    asm.cbz(2, "_agh_next_j")
    asm.mov(14, 9)  # l = j
    asm.label("_agh_l")
    asm.cmp(14, 4)
    asm.b_cond("hs", "_agh_next_j")
    asm.mul(15, 14, 3)
    asm.add(15, 0, 15, shift_lsl=3)  # xl_base
    asm.eor_v16b(0, 0, 0)
    asm.eor_v16b(4, 4, 4)
    asm.mov(11, 10)
    asm.mov(12, 2)  # h_vec
    asm.mov(13, 3)  # rem = N_pad (even)
    asm.cmp_imm(13, 4)
    asm.b_cond("lo", "_agh_h_tail")
    asm.label("_agh_h_loop4")
    asm.ldp_q_post(1, 5, 12, 32)  # h[i..i+1], h[i+2..i+3]
    asm.ldp_q_post(2, 6, 11, 32)  # xj[i..i+1], xj[i+2..i+3]
    asm.ldp_q_post(3, 7, 15, 32)  # xl[i..i+1], xl[i+2..i+3]
    asm.fmul_2d(1, 1, 2)
    asm.fmul_2d(5, 5, 6)
    asm.fmla_2d(0, 1, 3)
    asm.fmla_2d(4, 5, 7)
    asm.subs_imm(13, 13, 4)
    asm.cmp_imm(13, 4)
    asm.b_cond("hs", "_agh_h_loop4")
    asm.label("_agh_h_tail")
    asm.cbz(13, "_agh_h_sum")
    asm.ldr_q_post(1, 12, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.ldr_q_post(3, 15, 16)
    asm.fmul_2d(1, 1, 2)
    asm.fmla_2d(0, 1, 3)
    asm.label("_agh_h_sum")
    asm.fadd_2d(0, 0, 4)
    asm.faddp_d(0, 0)
    # Store H[j*H_stride + l] and H[l*H_stride + j]
    asm.madd(11, 9, 7, 14)
    asm.str_d_reg_lsl3(0, 6, 11)
    asm.madd(11, 14, 7, 9)
    asm.str_d_reg_lsl3(0, 6, 11)
    asm.add_imm(14, 14, 1)
    asm.b("_agh_l")

    asm.label("_agh_next_j")
    asm.add_imm(9, 9, 1)
    asm.b("_agh_j")

    asm.label("_agh_done")
    asm.ret()


def _emit_lin_solve(asm: Arm64Asm) -> None:
    """Gauss-Jordan linear solver / matrix inverter with partial pivoting & NaN-safe pivot check.

    Input:  x0 = A (n x n, destroyed), x1 = B (n x nrhs, overwritten with X), x2 = n, x3 = nrhs
    Output: x0 = 0 on success, 9 on singular / non-finite matrix.
    Preserves x19..x28, FP, LR.
    """
    asm.label("_lin_solve")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # A
    asm.mov(20, 1)  # B
    asm.mov(21, 2)  # n
    asm.mov(22, 3)  # nrhs

    # Compute max_diag = max_i |A[i*n + i]| using NaN-propagating fmax_d
    asm.ldr_d_lit(7, "c_zero")  # d7 = max_diag
    asm.movz(9, 0)
    asm.label("_ls_diag_loop")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ls_diag_done")
    asm.madd(10, 9, 21, 9)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    _emit_branch_if_nonfinite(asm, 0, 11, "_ls_sing")
    asm.fabs_d(0, 0)
    asm.fmax_d(7, 7, 0)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_diag_loop")

    asm.label("_ls_diag_done")
    asm.ldr_d_lit(0, "c_1e14m")
    asm.fmul_d(7, 7, 0)
    asm.ldr_d_lit(0, "c_1e18m")
    asm.fmax_d(7, 7, 0)  # d7 = piv_tol = fmax(1e-18, 1e-14 * max_diag)

    asm.movz(23, 0)  # col = 0
    asm.label("_ls_col_loop")
    asm.cmp(23, 21)
    asm.b_cond("hs", "_ls_ok")

    # Partial pivoting: find piv_row in [col..n-1]
    asm.mov(24, 23)  # piv_row = col
    asm.madd(10, 23, 21, 23)
    asm.ldr_d_reg_lsl3(6, 19, 10)
    asm.fabs_d(6, 6)  # d6 = piv_abs
    asm.add_imm(9, 23, 1)
    asm.label("_ls_piv_search")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ls_piv_found")
    asm.madd(10, 9, 21, 23)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.fabs_d(0, 0)
    asm.fcmp_d(0, 6)
    asm.b_cond("ls", "_ls_piv_next")  # ordered <= (skip)
    asm.fmov_d(6, 0)
    asm.mov(24, 9)
    asm.label("_ls_piv_next")
    asm.add_imm(9, 9, 1)
    asm.b("_ls_piv_search")

    asm.label("_ls_piv_found")
    _emit_branch_if_nonfinite(asm, 6, 10, "_ls_sing")
    asm.fcmp_d(6, 7)
    asm.b_cond("mi", "_ls_sing")  # ordered piv_abs < piv_tol

    # Swap rows col and piv_row if different
    asm.cmp(24, 23)
    asm.b_cond("eq", "_ls_no_swap")
    asm.mov(9, 23)  # c = col..n-1
    asm.label("_ls_swap_a")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ls_swap_b_init")
    asm.madd(10, 23, 21, 9)
    asm.madd(11, 24, 21, 9)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.ldr_d_reg_lsl3(1, 19, 11)
    asm.str_d_reg_lsl3(1, 19, 10)
    asm.str_d_reg_lsl3(0, 19, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_swap_a")

    asm.label("_ls_swap_b_init")
    asm.movz(9, 0)
    asm.label("_ls_swap_b")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_ls_no_swap")
    asm.madd(10, 23, 22, 9)
    asm.madd(11, 24, 22, 9)
    asm.ldr_d_reg_lsl3(0, 20, 10)
    asm.ldr_d_reg_lsl3(1, 20, 11)
    asm.str_d_reg_lsl3(1, 20, 10)
    asm.str_d_reg_lsl3(0, 20, 11)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_swap_b")

    asm.label("_ls_no_swap")
    # Scale pivot row by inv_piv = 1.0 / A[col, col]
    asm.madd(10, 23, 21, 23)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(5, 1, 0)  # d5 = inv_piv
    asm.mov(9, 23)
    asm.label("_ls_scale_a")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ls_scale_b_init")
    asm.madd(10, 23, 21, 9)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.fmul_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 19, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_scale_a")

    asm.label("_ls_scale_b_init")
    asm.movz(9, 0)
    asm.label("_ls_scale_b")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_ls_elim_init")
    asm.madd(10, 23, 22, 9)
    asm.ldr_d_reg_lsl3(0, 20, 10)
    asm.fmul_d(0, 0, 5)
    asm.str_d_reg_lsl3(0, 20, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_scale_b")

    # Eliminate all other rows r != col
    asm.label("_ls_elim_init")
    asm.movz(12, 0)  # r = 0
    asm.label("_ls_elim_r")
    asm.cmp(12, 21)
    asm.b_cond("hs", "_ls_col_next")
    asm.cmp(12, 23)
    asm.b_cond("eq", "_ls_elim_r_next")
    asm.madd(10, 12, 21, 23)
    asm.ldr_d_reg_lsl3(4, 19, 10)  # d4 = f = A[r, col]
    asm.fcmp_d_zero(4)
    asm.b_cond("eq", "_ls_elim_r_next")

    asm.mov(9, 23)
    asm.label("_ls_elim_a")
    asm.cmp(9, 21)
    asm.b_cond("hs", "_ls_elim_b_init")
    asm.madd(10, 12, 21, 9)
    asm.madd(11, 23, 21, 9)
    asm.ldr_d_reg_lsl3(0, 19, 10)
    asm.ldr_d_reg_lsl3(1, 19, 11)
    asm.fmsub_d(0, 4, 1, 0)  # A[r,c] - f * A[col,c]
    asm.str_d_reg_lsl3(0, 19, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_elim_a")

    asm.label("_ls_elim_b_init")
    asm.movz(9, 0)
    asm.label("_ls_elim_b")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_ls_elim_r_next")
    asm.madd(10, 12, 22, 9)
    asm.madd(11, 23, 22, 9)
    asm.ldr_d_reg_lsl3(0, 20, 10)
    asm.ldr_d_reg_lsl3(1, 20, 11)
    asm.fmsub_d(0, 4, 1, 0)
    asm.str_d_reg_lsl3(0, 20, 10)
    asm.add_imm(9, 9, 1)
    asm.b("_ls_elim_b")

    asm.label("_ls_elim_r_next")
    asm.add_imm(12, 12, 1)
    asm.b("_ls_elim_r")

    asm.label("_ls_col_next")
    asm.add_imm(23, 23, 1)
    asm.b("_ls_col_loop")

    asm.label("_ls_ok")
    asm.movz(0, 0)
    asm.b("_ls_ret")
    asm.label("_ls_sing")
    asm.movz(0, 9)
    asm.label("_ls_ret")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # In-place Cholesky SPD verification: _is_spd(x0=A_copy, x1=n) -> x0=0 (SPD) or 9 (non-PD)
    asm.label("_is_spd")
    asm.movz(9, 0)  # i = 0
    asm.label("_spd_i")
    asm.cmp(9, 1)
    asm.b_cond("hs", "_spd_ok")
    asm.movz(10, 0)  # j = 0
    asm.label("_spd_j")
    asm.cmp(10, 9)
    asm.b_cond("hi", "_spd_i_next")
    asm.madd(12, 9, 1, 10)
    asm.ldr_d_reg_lsl3(0, 0, 12)  # sum = A[i, j]
    asm.movz(11, 0)  # k = 0
    asm.label("_spd_k")
    asm.cmp(11, 10)
    asm.b_cond("hs", "_spd_k_done")
    asm.madd(13, 9, 1, 11)
    asm.ldr_d_reg_lsl3(1, 0, 13)  # A[i, k]
    asm.madd(14, 10, 1, 11)
    asm.ldr_d_reg_lsl3(2, 0, 14)  # A[j, k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.b("_spd_k")
    asm.label("_spd_k_done")
    asm.cmp(9, 10)
    asm.b_cond("eq", "_spd_diag")
    asm.madd(13, 10, 1, 10)
    asm.ldr_d_reg_lsl3(3, 0, 13)  # A[j, j]
    asm.fdiv_d(0, 0, 3)
    asm.str_d_reg_lsl3(0, 0, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_spd_j")
    asm.label("_spd_diag")
    _emit_branch_if_nonfinite(asm, 0, 14, "_spd_fail")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_spd_fail")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 0, 12)
    asm.add_imm(10, 10, 1)
    asm.b("_spd_j")
    asm.label("_spd_i_next")
    asm.add_imm(9, 9, 1)
    asm.b("_spd_i")
    asm.label("_spd_ok")
    asm.movz(0, 0)
    asm.ret()
    asm.label("_spd_fail")
    asm.movz(0, 9)
    asm.ret()


# ==============================================================================
# PART D: ECONOMETRIC ESTIMATORS (LOGIT, PROBIT, TOBIT, HECKMAN 2S & FULL MLE)
# ==============================================================================


def _emit_fit_logit(asm: Arm64Asm) -> None:
    """Mode 0: Logit MLE in 2-wide NEON.

    Args: x0=y_pad, x1=X_pad, x2=wt_pad, x3=N_pad, x4=K, x5=max_iter, x6=beta_out, x7=V_out(or 0)
    Also stores AME to WS_AUX if x7 != 0 (caller copies if desired) — actually pass ame_out at [SP] or WS_AUX!
    Convention: ALWAYS writes AME[0..K-1] to WS_EST (scratch), caller copies if needed!
    Returns: x0=rc (0/9/10), x1=iters, d0=ll.
    """
    asm.label("_fit_logit")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)  # keep 16B aligned
    asm.sub_imm(SP, SP, 32)  # [SP+0]=ll, [SP+8]=alpha, [SP+16]=V_out, [SP+24]=max_iter

    asm.mov(19, 0)  # y
    asm.mov(20, 1)  # X
    asm.mov(21, 2)  # wt
    asm.mov(22, 3)  # N_pad
    asm.mov(23, 4)  # K
    asm.str(5, SP, 24)  # max_iter
    asm.mov(24, 6)  # beta_out
    asm.str(7, SP, 16)  # V_out

    # Zero beta_out
    asm.mov(0, 24)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_zero_mem")

    asm.movz(25, 1)  # it = 1
    asm.label("_log_it")
    # eta = X * beta
    asm.mov(0, 20)
    asm.mov(1, 24)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    # 2-wide NEON pass: ll, r_vec = w*(y - p), h_vec = w*p*(1 - p)
    asm.ldr(10, WS, WS_ETA)
    asm.mov(11, 19)  # y
    asm.mov(12, 21)  # wt
    asm.ldr(13, WS, WS_RVEC)
    asm.ldr(14, WS, WS_HVEC)
    asm.mov(15, 22)  # rem = N_pad
    asm.eor_v16b(16, 16, 16)  # v16 = ll_acc
    asm.ldr_q_lit(17, "c_one_2d")
    asm.label("_log_pass")
    asm.ldr_q_post(18, 10, 16)  # e
    asm.ldr_q_post(19, 11, 16)  # y
    asm.ldr_q_post(20, 12, 16)  # w
    asm.fabs_2d(0, 18)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")  # v0 = em = exp(-|e|)
    asm.orr_v16b(21, 0, 0)  # v21 = em
    asm.fadd_2d(0, 17, 21)  # 1 + em
    asm.orr_v16b(22, 0, 0)  # v22 = 1 + em
    asm.bl("_neon_log_2d")  # v0 = l1p = ln(1 + em)
    asm.fcmle_2d_zero(23, 18)  # neg = (e <= 0)
    asm.fdiv_2d(1, 17, 22)  # inv1p = 1/(1+em)
    asm.fmul_2d(2, 21, 1)  # em/(1+em)
    asm.orr_v16b(3, 23, 23)
    asm.bsl_v16b(3, 2, 1)  # v3 = p
    # lli = neg ? (y*e - l1p) : ((y-1)*e - l1p)
    asm.fmul_2d(4, 19, 18)
    asm.fsub_2d(4, 4, 0)
    asm.fsub_2d(5, 19, 17)
    asm.fmul_2d(5, 5, 18)
    asm.fsub_2d(5, 5, 0)
    asm.orr_v16b(6, 23, 23)
    asm.bsl_v16b(6, 4, 5)  # lli
    asm.fmla_2d(16, 20, 6)
    # r = w * (y - p), h = w * p * (1 - p)
    asm.fsub_2d(4, 19, 3)
    asm.fmul_2d(4, 20, 4)
    asm.str_q_post(4, 13, 16)
    asm.fsub_2d(5, 17, 3)
    asm.fmul_2d(5, 3, 5)
    asm.fmul_2d(5, 20, 5)
    asm.str_q_post(5, 14, 16)
    asm.subs_imm(15, 15, 2)
    asm.b_cond("ne", "_log_pass")

    asm.faddp_d(0, 16)
    asm.str_d(0, SP, 0)  # ll

    # Accumulate g -> WS_G, H -> WS_H
    asm.mov(0, 20)
    asm.ldr(1, WS, WS_RVEC)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    _ws_addr(asm, 5, WS_G)
    _ws_addr(asm, 6, WS_H)
    asm.mov(7, 23)
    asm.bl("_neon_accum_gH")

    # Solve H * step = g (copy H -> HWORK, g -> STEP)
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_H)
    asm.mul(2, 23, 23)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_STEP)
    _ws_addr(asm, 1, WS_G)
    asm.lsl_imm(2, 23, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_STEP)
    asm.mov(2, 23)
    asm.movz(3, 1)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_log_fail9")

    # Backtracking line search (alpha = 1.0, up to 25 halvings)
    asm.ldr_d_lit(0, "c_one")
    asm.str_d(0, SP, 8)
    asm.movz(26, 0)  # ls = 0
    asm.label("_log_ls")
    # b_try = beta + alpha * step
    asm.ldr_d(0, SP, 8)
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_BTRY)
    asm.movz(11, 0)
    asm.label("_log_btry")
    asm.ldr_d_reg_lsl3(1, 24, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d_reg_lsl3(1, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 23)
    asm.b_cond("lo", "_log_btry")

    # eta = X * b_try
    asm.mov(0, 20)
    _ws_addr(asm, 1, WS_BTRY)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    # Compute ll_try
    asm.ldr(10, WS, WS_ETA)
    asm.mov(11, 19)
    asm.mov(12, 21)
    asm.mov(15, 22)
    asm.eor_v16b(16, 16, 16)
    asm.ldr_q_lit(17, "c_one_2d")
    asm.label("_log_ls_pass")
    asm.ldr_q_post(18, 10, 16)
    asm.ldr_q_post(19, 11, 16)
    asm.ldr_q_post(20, 12, 16)
    asm.fabs_2d(0, 18)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")
    asm.fadd_2d(0, 17, 0)
    asm.bl("_neon_log_2d")
    asm.fcmle_2d_zero(23, 18)
    asm.fmul_2d(4, 19, 18)
    asm.fsub_2d(4, 4, 0)
    asm.fsub_2d(5, 19, 17)
    asm.fmul_2d(5, 5, 18)
    asm.fsub_2d(5, 5, 0)
    asm.bsl_v16b(23, 4, 5)
    asm.fmla_2d(16, 20, 23)
    asm.subs_imm(15, 15, 2)
    asm.b_cond("ne", "_log_ls_pass")

    asm.faddp_d(0, 16)  # ll_try
    _emit_branch_if_nonfinite(asm, 0, 9, "_log_ls_halve")
    asm.ldr_d(1, SP, 0)  # ll
    asm.ldr_d_lit(2, "c_1e12m")
    asm.fsub_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_log_ls_ok")  # ordered >=

    asm.label("_log_ls_halve")
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 8)
    asm.add_imm(26, 26, 1)
    asm.cmp_imm(26, 25)
    asm.b_cond("lo", "_log_ls")
    asm.b("_log_fail9")

    asm.label("_log_ls_ok")
    # Update beta = b_try; compute NaN-propagating max_step, max_b, max_g
    asm.ldr_d(0, SP, 8)  # alpha
    asm.ldr_d_lit(5, "c_zero")  # max_step
    asm.ldr_d_lit(6, "c_zero")  # max_b
    asm.ldr_d_lit(7, "c_zero")  # max_g
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_BTRY)
    _ws_addr(asm, 11, WS_G)
    asm.movz(12, 0)
    asm.label("_log_upd")
    asm.ldr_d_reg_lsl3(1, 9, 12)
    asm.fmul_d(1, 1, 0)
    asm.fabs_d(1, 1)
    asm.fmax_d(5, 5, 1)
    asm.ldr_d_reg_lsl3(2, 10, 12)
    asm.str_d_reg_lsl3(2, 24, 12)
    asm.fabs_d(2, 2)
    asm.fmax_d(6, 6, 2)
    asm.ldr_d_reg_lsl3(3, 11, 12)
    asm.fabs_d(3, 3)
    asm.fmax_d(7, 7, 3)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_log_upd")

    # Separation / non-finite guard: max_b <= 1e4 (ordered ls -> rejects NaN!)
    _emit_branch_if_nonfinite(asm, 6, 9, "_log_fail9")
    asm.ldr_d_lit(1, "c_1e4")
    asm.fcmp_d(6, 1)
    asm.b_cond("gt", "_log_fail9")

    # Convergence: ordered max_step < 1e-12 AND max_g < 1e-8 (b.mi rejects NaN!)
    asm.ldr_d_lit(1, "c_1e12m")
    asm.fcmp_d(5, 1)
    asm.b_cond("ge", "_log_next_it")  # if >= 1e-12, continue (note: wait if NaN? check nonfinite!)
    _emit_branch_if_nonfinite(asm, 5, 9, "_log_fail9")
    _emit_branch_if_nonfinite(asm, 7, 9, "_log_fail9")
    asm.ldr_d_lit(1, "c_1e8m")
    asm.fcmp_d(7, 1)
    asm.b_cond("mi", "_log_conv")

    asm.label("_log_next_it")
    asm.ldr(9, SP, 24)
    asm.cmp(25, 9)
    asm.b_cond("hs", "_log_fail10")
    asm.add_imm(25, 25, 1)
    asm.b("_log_it")

    asm.label("_log_conv")
    # Final LL, H, V_out, and AME (in WS_EST)
    asm.mov(0, 20)
    asm.mov(1, 24)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    asm.ldr(10, WS, WS_ETA)
    asm.mov(11, 19)
    asm.mov(12, 21)
    asm.ldr(14, WS, WS_HVEC)
    asm.mov(15, 22)
    asm.eor_v16b(16, 16, 16)  # ll
    asm.eor_v16b(24, 24, 24)  # dp_acc
    asm.eor_v16b(25, 25, 25)  # w_acc
    asm.ldr_q_lit(17, "c_one_2d")
    asm.label("_log_fin")
    asm.ldr_q_post(18, 10, 16)
    asm.ldr_q_post(19, 11, 16)
    asm.ldr_q_post(20, 12, 16)
    asm.fabs_2d(0, 18)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_exp_2d")
    asm.orr_v16b(21, 0, 0)
    asm.fadd_2d(0, 17, 21)
    asm.orr_v16b(22, 0, 0)
    asm.bl("_neon_log_2d")
    asm.fcmle_2d_zero(23, 18)
    asm.fdiv_2d(1, 17, 22)
    asm.fmul_2d(2, 21, 1)
    asm.orr_v16b(3, 23, 23)
    asm.bsl_v16b(3, 2, 1)  # p
    asm.fmul_2d(4, 19, 18)
    asm.fsub_2d(4, 4, 0)
    asm.fsub_2d(5, 19, 17)
    asm.fmul_2d(5, 5, 18)
    asm.fsub_2d(5, 5, 0)
    asm.orr_v16b(6, 23, 23)
    asm.bsl_v16b(6, 4, 5)
    asm.fmla_2d(16, 20, 6)
    asm.fsub_2d(5, 17, 3)
    asm.fmul_2d(5, 3, 5)  # dp
    asm.fmla_2d(24, 20, 5)
    asm.fadd_2d(25, 25, 20)
    asm.fmul_2d(5, 20, 5)
    asm.str_q_post(5, 14, 16)
    asm.subs_imm(15, 15, 2)
    asm.b_cond("ne", "_log_fin")

    asm.faddp_d(0, 16)
    asm.str_d(0, SP, 0)  # final ll
    # AME = (dp_acc / w_acc) * beta -> WS_EST
    asm.faddp_d(1, 24)
    asm.faddp_d(2, 25)
    asm.fdiv_d(1, 1, 2)
    _ws_addr(asm, 9, WS_EST)
    asm.movz(10, 0)
    asm.label("_log_ame")
    asm.ldr_d_reg_lsl3(2, 24, 10)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_log_ame")

    # If V_out != 0: accumulate H and invert
    asm.ldr(26, SP, 16)
    asm.cbz(26, "_log_ok")
    asm.mov(0, 20)
    asm.movz(1, 0)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.movz(5, 0)
    _ws_addr(asm, 6, WS_H)
    asm.mov(7, 23)
    asm.bl("_neon_accum_gH")
    # Initialize V_out = I_K
    asm.mov(0, 26)
    asm.mul(1, 23, 23)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")
    asm.ldr_d_lit(0, "c_one")
    asm.movz(9, 0)
    asm.label("_log_eye")
    asm.madd(10, 9, 23, 9)
    asm.str_d_reg_lsl3(0, 26, 10)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 23)
    asm.b_cond("lo", "_log_eye")
    _ws_addr(asm, 0, WS_H)
    asm.mov(1, 26)
    asm.mov(2, 23)
    asm.mov(3, 23)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_log_fail9")

    asm.label("_log_ok")
    asm.ldr_d(0, SP, 0)
    asm.mov(1, 25)
    asm.movz(0, 0)
    asm.b("_log_ret")

    asm.label("_log_fail9")
    asm.movz(0, 9)
    asm.b("_log_ret")
    asm.label("_log_fail10")
    asm.movz(0, 10)

    asm.label("_log_ret")
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_fit_probit(asm: Arm64Asm) -> None:
    """Mode 1: Probit MLE in 2-wide NEON (uses _neon_norm_stats_2d).

    Args: x0=y_pad, x1=X_pad, x2=wt_pad, x3=N_pad, x4=K, x5=max_iter, x6=beta_out, x7=V_out(or 0)
    Leaves final linear predictor eta = X * beta in WS_ETA (used by Heckman 2-Step!).
    Writes AME[0..K-1] to WS_EST.
    Returns: x0=rc (0/9/10), x1=iters, d0=ll.
    """
    asm.label("_fit_probit")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 64)
    # Save v8..v15? We use v8..v15 inside _fit_probit loops across _neon_norm_stats_2d!
    # Wait: _neon_norm_stats_2d PRESERVES v8..v15! So save caller's v8..v11 on stack!
    asm.stp_q(8, 9, SP, 32)
    # [SP+0]=ll, [SP+8]=alpha, [SP+16]=V_out, [SP+24]=max_iter

    asm.mov(19, 0)  # y
    asm.mov(20, 1)  # X
    asm.mov(21, 2)  # wt
    asm.mov(22, 3)  # N_pad
    asm.mov(23, 4)  # K
    asm.str(5, SP, 24)
    asm.mov(24, 6)  # beta_out
    asm.str(7, SP, 16)

    asm.mov(0, 24)
    asm.lsl_imm(1, 23, 3)
    asm.bl("_zero_mem")

    asm.movz(25, 1)  # it = 1
    asm.label("_prb_it")
    asm.mov(0, 20)
    asm.mov(1, 24)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    # 2-wide NEON Probit pass (v8=ll_acc, v9=q, v10=z, v11=wi — wait: save/restore v10,v11 too?
    # Let's avoid touching v10..v15 by saving only v8..v11 on stack -> bump frame to 96B!)
    # Even cleaner: store w/q/z in v8/v9 and reload w from memory! Only v8..v11 needed -> wait:
    # _neon_norm_stats_2d preserves ALL of v8..v15! We just need to save v8..v11 once at entry.
    # Let's check: [SP+32..63] holds v8, v9. Use v8=ll_acc, v9=q! Reload wi & eta after bl!
    asm.ldr(12, WS, WS_ETA)
    asm.mov(13, 19)  # y
    asm.mov(14, 21)  # wt
    asm.ldr(15, WS, WS_RVEC)
    asm.ldr(17, WS, WS_HVEC)  # x17 = h_vec (preserved by _neon_norm_stats_2d!)
    asm.mov(27, 22)  # rem = N_pad (callee-saved!)
    asm.eor_v16b(8, 8, 8)  # v8 = ll_acc
    asm.label("_prb_pass")
    asm.ldr_q(0, 12, 0)  # eta
    asm.ldr_q(1, 13, 0)  # y
    asm.ldr_q_lit(2, "c_two_2d")
    asm.ldr_q_lit(3, "c_one_2d")
    asm.fmul_2d(9, 2, 1)
    asm.fsub_2d(9, 9, 3)  # v9 = q = 2*y - 1
    asm.fmul_2d(0, 9, 0)  # v0 = z = q * eta
    asm.bl("_neon_norm_stats_2d")  # v2=logPhi, v3=imr
    # Reload wi and eta to get z = q * eta (zero extra callee-saved regs!)
    asm.ldr_q_post(4, 14, 16)  # wi
    asm.ldr_q_post(5, 12, 16)  # eta
    asm.add_imm(13, 13, 16)
    asm.fmla_2d(8, 4, 2)  # ll_acc += wi * logPhi
    asm.fmul_2d(6, 9, 3)  # q * lam
    asm.fmul_2d(6, 4, 6)
    asm.str_q_post(6, 15, 16)  # r_vec = wi * q * lam
    asm.fmul_2d(5, 9, 5)  # z = q * eta
    asm.fadd_2d(5, 3, 5)  # lam + z
    asm.fmul_2d(5, 3, 5)  # lam * (lam + z)
    asm.fmul_2d(5, 4, 5)
    asm.str_q_post(5, 17, 16)  # h_vec
    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_prb_pass")

    asm.faddp_d(0, 8)
    asm.str_d(0, SP, 0)  # ll

    asm.mov(0, 20)
    asm.ldr(1, WS, WS_RVEC)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    _ws_addr(asm, 5, WS_G)
    _ws_addr(asm, 6, WS_H)
    asm.mov(7, 23)
    asm.bl("_neon_accum_gH")

    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_H)
    asm.mul(2, 23, 23)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_STEP)
    _ws_addr(asm, 1, WS_G)
    asm.lsl_imm(2, 23, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_STEP)
    asm.mov(2, 23)
    asm.movz(3, 1)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_prb_fail9")

    # Line search
    asm.ldr_d_lit(0, "c_one")
    asm.str_d(0, SP, 8)
    asm.movz(26, 0)
    asm.label("_prb_ls")
    asm.ldr_d(0, SP, 8)
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_BTRY)
    asm.movz(11, 0)
    asm.label("_prb_btry")
    asm.ldr_d_reg_lsl3(1, 24, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d_reg_lsl3(1, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 23)
    asm.b_cond("lo", "_prb_btry")

    asm.mov(0, 20)
    _ws_addr(asm, 1, WS_BTRY)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    asm.ldr(12, WS, WS_ETA)
    asm.mov(13, 19)
    asm.mov(14, 21)
    asm.mov(27, 22)
    asm.eor_v16b(8, 8, 8)
    asm.label("_prb_ls_pass")
    asm.ldr_q_post(0, 12, 16)
    asm.ldr_q_post(1, 13, 16)
    asm.ldr_q_lit(2, "c_two_2d")
    asm.ldr_q_lit(3, "c_one_2d")
    asm.fmul_2d(1, 2, 1)
    asm.fsub_2d(1, 1, 3)
    asm.fmul_2d(0, 1, 0)
    asm.bl("_neon_norm_stats_2d")
    asm.ldr_q_post(4, 14, 16)
    asm.fmla_2d(8, 4, 2)
    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_prb_ls_pass")

    asm.faddp_d(0, 8)
    _emit_branch_if_nonfinite(asm, 0, 9, "_prb_ls_halve")
    asm.ldr_d(1, SP, 0)
    asm.ldr_d_lit(2, "c_1e12m")
    asm.fsub_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_prb_ls_ok")

    asm.label("_prb_ls_halve")
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 8)
    asm.add_imm(26, 26, 1)
    asm.cmp_imm(26, 25)
    asm.b_cond("lo", "_prb_ls")
    asm.b("_prb_fail9")

    asm.label("_prb_ls_ok")
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(5, "c_zero")
    asm.ldr_d_lit(6, "c_zero")
    asm.ldr_d_lit(7, "c_zero")
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_BTRY)
    _ws_addr(asm, 11, WS_G)
    asm.movz(12, 0)
    asm.label("_prb_upd")
    asm.ldr_d_reg_lsl3(1, 9, 12)
    asm.fmul_d(1, 1, 0)
    asm.fabs_d(1, 1)
    asm.fmax_d(5, 5, 1)
    asm.ldr_d_reg_lsl3(2, 10, 12)
    asm.str_d_reg_lsl3(2, 24, 12)
    asm.fabs_d(2, 2)
    asm.fmax_d(6, 6, 2)
    asm.ldr_d_reg_lsl3(3, 11, 12)
    asm.fabs_d(3, 3)
    asm.fmax_d(7, 7, 3)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_prb_upd")

    _emit_branch_if_nonfinite(asm, 6, 9, "_prb_fail9")
    asm.ldr_d_lit(1, "c_1e4")
    asm.fcmp_d(6, 1)
    asm.b_cond("gt", "_prb_fail9")

    _emit_branch_if_nonfinite(asm, 5, 9, "_prb_fail9")
    _emit_branch_if_nonfinite(asm, 7, 9, "_prb_fail9")
    asm.ldr_d_lit(1, "c_1e12m")
    asm.fcmp_d(5, 1)
    asm.b_cond("ge", "_prb_next_it")
    asm.ldr_d_lit(1, "c_1e8m")
    asm.fcmp_d(7, 1)
    asm.b_cond("mi", "_prb_conv")

    asm.label("_prb_next_it")
    asm.ldr(9, SP, 24)
    asm.cmp(25, 9)
    asm.b_cond("hs", "_prb_fail10")
    asm.add_imm(25, 25, 1)
    asm.b("_prb_it")

    asm.label("_prb_conv")
    # Final eta, LL, AME, H -> V_out
    asm.mov(0, 20)
    asm.mov(1, 24)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    asm.ldr(12, WS, WS_ETA)
    asm.mov(13, 19)
    asm.mov(14, 21)
    asm.ldr(17, WS, WS_HVEC)
    asm.mov(27, 22)
    asm.eor_v16b(8, 8, 8)  # ll_acc
    asm.eor_v16b(9, 9, 9)  # phi_acc
    # Use WS_AUX for w_acc scalar? Even simpler: sum wt in a tiny loop or stack [SP+8]!
    asm.ldr_d_lit(0, "c_zero")
    asm.str_d(0, SP, 8)  # sum_w
    asm.label("_prb_fin")
    asm.ldr_q(0, 12, 0)
    asm.ldr_q(1, 13, 0)
    asm.ldr_q_lit(2, "c_two_2d")
    asm.ldr_q_lit(3, "c_one_2d")
    asm.fmul_2d(1, 2, 1)
    asm.fsub_2d(1, 1, 3)  # q
    asm.fmul_2d(0, 1, 0)  # z = q*eta
    asm.bl("_neon_norm_stats_2d")  # v0=phi, v2=logPhi, v3=imr
    asm.ldr_q_post(4, 14, 16)  # wi
    asm.ldr_q_post(5, 12, 16)  # eta
    asm.ldr_q_post(6, 13, 16)  # y
    asm.fmla_2d(8, 4, 2)  # ll
    asm.fmla_2d(9, 4, 0)  # phi_acc
    asm.faddp_d(7, 4)
    asm.ldr_d(1, SP, 8)
    asm.fadd_d(1, 1, 7)
    asm.str_d(1, SP, 8)
    # h_vec = wi * lam * (lam + z)
    asm.ldr_q_lit(2, "c_two_2d")
    asm.ldr_q_lit(1, "c_one_2d")
    asm.fmul_2d(6, 2, 6)
    asm.fsub_2d(6, 6, 1)  # q
    asm.fmul_2d(5, 6, 5)  # z
    asm.fadd_2d(5, 3, 5)
    asm.fmul_2d(5, 3, 5)
    asm.fmul_2d(5, 4, 5)
    asm.str_q_post(5, 17, 16)
    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_prb_fin")

    asm.faddp_d(0, 8)
    asm.str_d(0, SP, 0)
    asm.faddp_d(1, 9)
    asm.ldr_d(2, SP, 8)
    asm.fdiv_d(1, 1, 2)
    _ws_addr(asm, 9, WS_EST)
    asm.movz(10, 0)
    asm.label("_prb_ame")
    asm.ldr_d_reg_lsl3(2, 24, 10)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_prb_ame")

    asm.ldr(26, SP, 16)
    asm.cbz(26, "_prb_ok")
    asm.mov(0, 20)
    asm.movz(1, 0)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.movz(5, 0)
    _ws_addr(asm, 6, WS_H)
    asm.mov(7, 23)
    asm.bl("_neon_accum_gH")
    asm.mov(0, 26)
    asm.mul(1, 23, 23)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")
    asm.ldr_d_lit(0, "c_one")
    asm.movz(9, 0)
    asm.label("_prb_eye")
    asm.madd(10, 9, 23, 9)
    asm.str_d_reg_lsl3(0, 26, 10)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 23)
    asm.b_cond("lo", "_prb_eye")
    _ws_addr(asm, 0, WS_H)
    asm.mov(1, 26)
    asm.mov(2, 23)
    asm.mov(3, 23)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_prb_fail9")

    asm.label("_prb_ok")
    asm.ldr_d(0, SP, 0)
    asm.mov(1, 25)
    asm.movz(0, 0)
    asm.b("_prb_ret")

    asm.label("_prb_fail9")
    asm.movz(0, 9)
    asm.b("_prb_ret")
    asm.label("_prb_fail10")
    asm.movz(0, 10)

    asm.label("_prb_ret")
    asm.ldp_q(8, 9, SP, 32)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_fit_tobit(asm: Arm64Asm) -> None:
    """Mode 2: Left-censored Tobit MLE at 0 (Olsen globally concave parameterization).

    Args: x0=y_pad, x1=X_pad, x2=wt_pad, x3=N_pad, x4=K, x5=max_iter, x6=beta_out, x7=compute_se (0 or 1)
    Writes:
      beta_out[0..K-1]
      WS_AUX[0]=sigma, WS_AUX[8]=se_sigma, WS_AUX[16]=var_e, WS_AUX[24]=se_var_e
      WS_BTRY[0..K-1]=se_beta (when compute_se!=0)
      WS_EST[0..K-1]=ame
    Returns: x0=rc, x1=iters, d0=ll.
    """
    asm.label("_fit_tobit")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 128)
    asm.stp_q(8, 9, SP, 64)
    asm.stp_q(10, 11, SP, 96)
    # [SP+0]=ll, [SP+8]=h, [SP+16]=sum_w, [SP+24]=alpha, [SP+32]=compute_se, [SP+40]=max_iter, [SP+48]=P(=K+1), [SP+56]=lnh

    asm.mov(19, 0)  # y
    asm.mov(20, 1)  # X
    asm.mov(21, 2)  # wt
    asm.mov(22, 3)  # N_pad
    asm.mov(23, 4)  # K
    asm.str(5, SP, 40)
    asm.mov(24, 6)  # beta_out
    asm.str(7, SP, 32)
    asm.add_imm(9, 23, 1)
    asm.str(9, SP, 48)  # P = K + 1

    # Step 1: OLS starting values (r_vec = wt * y, sum_w = sum(wt))
    asm.mov(10, 19)
    asm.mov(11, 21)
    asm.ldr(12, WS, WS_RVEC)
    asm.mov(13, 22)
    asm.eor_v16b(0, 0, 0)
    asm.label("_tob_ols_prep")
    asm.ldr_q_post(1, 10, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.fadd_2d(0, 0, 2)
    asm.fmul_2d(1, 1, 2)
    asm.str_q_post(1, 12, 16)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("ne", "_tob_ols_prep")
    asm.faddp_d(0, 0)
    asm.str_d(0, SP, 16)  # sum_w

    asm.mov(0, 20)
    asm.ldr(1, WS, WS_RVEC)
    asm.mov(2, 21)
    asm.mov(3, 22)
    asm.mov(4, 23)
    _ws_addr(asm, 5, WS_THETA)  # Xty -> theta_ols
    _ws_addr(asm, 6, WS_H)  # XtX
    asm.mov(7, 23)
    asm.bl("_neon_accum_gH")
    _ws_addr(asm, 0, WS_H)
    _ws_addr(asm, 1, WS_THETA)
    asm.mov(2, 23)
    asm.movz(3, 1)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_tob_fail9")

    # rss = sum wt * (y - X*b_ols)^2
    asm.mov(0, 20)
    _ws_addr(asm, 1, WS_THETA)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")
    asm.mov(10, 19)
    asm.ldr(11, WS, WS_ETA)
    asm.mov(12, 21)
    asm.mov(13, 22)
    asm.eor_v16b(0, 0, 0)
    asm.label("_tob_rss")
    asm.ldr_q_post(1, 10, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.ldr_q_post(3, 12, 16)
    asm.fsub_2d(1, 1, 2)
    asm.fmul_2d(1, 1, 1)
    asm.fmla_2d(0, 3, 1)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("ne", "_tob_rss")
    asm.faddp_d(0, 0)
    asm.ldr_d(1, SP, 16)  # sum_w
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_lit(1, "c_1e8m")
    asm.fmax_d(0, 0, 1)
    asm.fsqrt_d(0, 0)  # s0
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(1, 1, 0)  # h = 1 / s0
    asm.str_d(1, SP, 8)
    _ws_addr(asm, 9, WS_THETA)
    asm.movz(10, 0)
    asm.label("_tob_init_th")
    asm.ldr_d_reg_lsl3(2, 9, 10)
    asm.fmul_d(2, 2, 1)
    asm.str_d_reg_lsl3(2, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_tob_init_th")

    # Step 2: Olsen Newton-Raphson loop
    asm.movz(25, 1)  # it = 1
    asm.label("_tob_it")
    asm.mov(0, 20)
    _ws_addr(asm, 1, WS_THETA)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    # Compute lnh via _neon_log_2d
    asm.ldr_d(0, SP, 8)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_neon_log_2d")
    asm.str_d(0, SP, 56)  # lnh

    # NEON pass over observations: v8=ll_acc, v9=gh_acc, v10=hhh_acc, v11=c0=(-0.5*log2pi + lnh)
    asm.ldr_d(0, SP, 56)
    asm.ldr_d_lit(1, "c_nhalf_log2pi")
    asm.fadd_d(0, 0, 1)
    asm.dup_2d_elem0(11, 0)  # v11 = c0
    asm.eor_v16b(8, 8, 8)
    asm.eor_v16b(9, 9, 9)
    asm.eor_v16b(10, 10, 10)

    asm.ldr(12, WS, WS_ETA)
    asm.mov(13, 19)  # y
    asm.mov(14, 21)  # wt
    asm.ldr(15, WS, WS_RVEC)
    asm.ldr(17, WS, WS_HVEC)
    asm.mov(27, 22)
    asm.label("_tob_pass")
    asm.ldr_q(0, 12, 0)  # eta
    asm.fneg_2d(0, 0)  # -eta
    asm.bl("_neon_norm_stats_2d")  # v2=lp_c, v3=r_c
    asm.ldr_q_post(4, 12, 16)  # eta
    asm.ldr_q_post(5, 13, 16)  # yi
    asm.ldr_q_post(6, 14, 16)  # wi
    asm.fcmgt_2d_zero(7, 5)  # is_pos = (yi > 0)

    # d_c = r_c * (r_c - eta) -> v16
    asm.fsub_2d(16, 3, 4)
    asm.fmul_2d(16, 3, 16)
    # res = h * yi - eta -> v17
    asm.ldr_d(18, SP, 8)
    asm.dup_2d_elem0(18, 18)  # vh
    asm.fmul_2d(17, 18, 5)
    asm.fsub_2d(17, 17, 4)
    # lp_u = c0 - 0.5 * res^2 -> v19
    asm.fmul_2d(19, 17, 17)
    asm.ldr_q_lit(20, "c_nhalf_2d")
    asm.orr_v16b(21, 11, 11)
    asm.fmla_2d(21, 20, 19)  # lp_u
    # lli = is_pos ? lp_u : lp_c
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 21, 2)
    asm.fmla_2d(8, 6, 22)

    # r_th = is_pos ? res : -r_c; h_th = is_pos ? 1.0 : d_c
    asm.fneg_2d(23, 3)
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 17, 23)
    asm.fmul_2d(22, 6, 22)
    asm.str_q_post(22, 15, 16)
    asm.ldr_q_lit(24, "c_one_2d")
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 24, 16)
    asm.fmul_2d(22, 6, 22)
    asm.str_q_post(22, 17, 16)

    # gh_i = is_pos ? (1/h - res*yi) : 0; hh_i = is_pos ? (1/h^2 + yi^2) : 0
    asm.fdiv_2d(25, 24, 18)  # 1/h
    asm.fmul_2d(26, 25, 25)  # 1/h^2
    asm.fmls_2d(25, 17, 5)  # 1/h - res*yi
    asm.fmla_2d(26, 5, 5)  # 1/h^2 + yi^2
    asm.eor_v16b(27, 27, 27)
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 25, 27)
    asm.fmla_2d(9, 6, 22)
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 26, 27)
    asm.fmla_2d(10, 6, 22)

    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_tob_pass")

    asm.faddp_d(0, 8)
    asm.str_d(0, SP, 0)  # ll

    # Accumulate g[0..K-1], H[0..K-1, 0..K-1] with stride P
    asm.mov(0, 20)
    asm.ldr(1, WS, WS_RVEC)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    _ws_addr(asm, 5, WS_G)
    _ws_addr(asm, 6, WS_H)
    asm.ldr(7, SP, 48)  # P
    asm.bl("_neon_accum_gH")

    # Fill g[K], H[K,K], and H[j,K] = H[K,j] = -sum(wt*y*Xj)
    _ws_addr(asm, 9, WS_G)
    asm.faddp_d(0, 9)
    asm.str_d_reg_lsl3(0, 9, 23)
    _ws_addr(asm, 10, WS_H)
    asm.ldr(11, SP, 48)  # P
    asm.madd(12, 23, 11, 23)
    asm.faddp_d(0, 10)
    asm.str_d_reg_lsl3(0, 10, 12)

    asm.movz(12, 0)  # j
    asm.label("_tob_hk_j")
    asm.cmp(12, 23)
    asm.b_cond("hs", "_tob_hk_done")
    asm.mul(13, 12, 22)
    asm.add(13, 20, 13, shift_lsl=3)  # xj
    asm.mov(14, 19)  # y
    asm.mov(15, 21)  # wt
    asm.mov(17, 22)
    asm.eor_v16b(0, 0, 0)
    asm.label("_tob_hk_i")
    asm.ldr_q_post(1, 14, 16)
    asm.ldr_q_post(2, 15, 16)
    asm.ldr_q_post(3, 13, 16)
    asm.fmul_2d(1, 1, 2)
    asm.fmla_2d(0, 1, 3)
    asm.subs_imm(17, 17, 2)
    asm.b_cond("ne", "_tob_hk_i")
    asm.faddp_d(0, 0)
    asm.fneg_d(0, 0)
    asm.madd(13, 12, 11, 23)
    asm.str_d_reg_lsl3(0, 10, 13)
    asm.madd(13, 23, 11, 12)
    asm.str_d_reg_lsl3(0, 10, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_tob_hk_j")

    asm.label("_tob_hk_done")
    # Solve H * step = g (P x P)
    asm.ldr(26, SP, 48)  # P
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_H)
    asm.mul(2, 26, 26)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_STEP)
    _ws_addr(asm, 1, WS_G)
    asm.lsl_imm(2, 26, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_STEP)
    asm.mov(2, 26)
    asm.movz(3, 1)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_tob_fail9")

    # Line search keeping h_try > 0
    asm.ldr_d_lit(0, "c_one")
    asm.str_d(0, SP, 24)  # alpha
    asm.movz(26, 0)
    asm.label("_tob_ls")
    asm.ldr_d(0, SP, 24)  # alpha
    asm.ldr_d(1, SP, 8)  # h
    _ws_addr(asm, 9, WS_STEP)
    asm.ldr_d_reg_lsl3(2, 9, 23)  # step[K]
    asm.fmadd_d(3, 0, 2, 1)  # h_try
    asm.fcmp_d_zero(3)
    asm.b_cond("gt", "_tob_ls_h_ok")
    asm.b("_tob_ls_halve")

    asm.label("_tob_ls_h_ok")
    # b_try = theta + alpha * step[0..K-1]
    _ws_addr(asm, 10, WS_THETA)
    _ws_addr(asm, 11, WS_BTRY)
    asm.movz(12, 0)
    asm.label("_tob_btry")
    asm.ldr_d_reg_lsl3(4, 10, 12)
    asm.ldr_d_reg_lsl3(5, 9, 12)
    asm.fmadd_d(4, 0, 5, 4)
    asm.str_d_reg_lsl3(4, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_tob_btry")

    # Save h_try in v9, c0_try = -0.5*log2pi + ln(h_try) in v10
    asm.dup_2d_elem0(9, 3)  # v9 = h_try
    asm.orr_v16b(0, 9, 9)
    asm.bl("_neon_log_2d")
    asm.ldr_d_lit(1, "c_nhalf_log2pi")
    asm.dup_2d_elem0(1, 1)
    asm.fadd_2d(10, 0, 1)  # v10 = c0_try

    asm.mov(0, 20)
    _ws_addr(asm, 1, WS_BTRY)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    asm.ldr(12, WS, WS_ETA)
    asm.mov(13, 19)
    asm.mov(14, 21)
    asm.mov(27, 22)
    asm.eor_v16b(8, 8, 8)
    asm.label("_tob_ls_pass")
    asm.ldr_q(0, 12, 0)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_norm_stats_2d")  # v2=lp_c
    asm.ldr_q_post(4, 12, 16)
    asm.ldr_q_post(5, 13, 16)
    asm.ldr_q_post(6, 14, 16)
    asm.fcmgt_2d_zero(7, 5)
    asm.fmul_2d(17, 9, 5)
    asm.fsub_2d(17, 17, 4)  # res
    asm.fmul_2d(17, 17, 17)
    asm.ldr_q_lit(18, "c_nhalf_2d")
    asm.orr_v16b(19, 10, 10)
    asm.fmla_2d(19, 18, 17)  # lp_u
    asm.bsl_v16b(7, 19, 2)
    asm.fmla_2d(8, 6, 7)
    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_tob_ls_pass")

    asm.faddp_d(0, 8)
    _emit_branch_if_nonfinite(asm, 0, 9, "_tob_ls_halve")
    asm.ldr_d(1, SP, 0)
    asm.ldr_d_lit(2, "c_1e11m")
    asm.fsub_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_tob_ls_ok")

    asm.label("_tob_ls_halve")
    asm.ldr_d(0, SP, 24)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 24)
    asm.add_imm(26, 26, 1)
    asm.cmp_imm(26, 25)
    asm.b_cond("lo", "_tob_ls")
    asm.b("_tob_fail9")

    asm.label("_tob_ls_ok")
    asm.ldr_d(0, SP, 24)  # alpha
    asm.ldr_d_lit(5, "c_zero")  # max_rel
    asm.ldr_d_lit(6, "c_zero")  # max_th
    asm.ldr_d_lit(7, "c_1e6m")
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_THETA)
    _ws_addr(asm, 11, WS_BTRY)
    asm.movz(12, 0)
    asm.label("_tob_upd")
    asm.ldr_d_reg_lsl3(1, 9, 12)
    asm.fmul_d(1, 1, 0)
    asm.fabs_d(1, 1)
    asm.ldr_d_reg_lsl3(2, 11, 12)
    asm.str_d_reg_lsl3(2, 10, 12)
    asm.fabs_d(2, 2)
    asm.fmax_d(6, 6, 2)
    asm.fmax_d(3, 2, 7)
    asm.fdiv_d(1, 1, 3)
    asm.fmax_d(5, 5, 1)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_tob_upd")

    # Update h
    asm.ldr_d(2, SP, 8)
    asm.ldr_d_reg_lsl3(1, 9, 23)
    asm.fmul_d(1, 1, 0)
    asm.fadd_d(2, 2, 1)
    asm.str_d(2, SP, 8)
    asm.fabs_d(1, 1)
    asm.ldr_d_lit(3, "c_1e12m")
    asm.fmax_d(3, 2, 3)
    asm.fdiv_d(1, 1, 3)
    asm.fmax_d(5, 5, 1)

    _emit_branch_if_nonfinite(asm, 6, 9, "_tob_fail9")
    _emit_branch_if_nonfinite(asm, 2, 9, "_tob_fail9")
    asm.fcmp_d_zero(2)
    asm.b_cond("ls", "_tob_fail9")
    asm.ldr_d_lit(3, "c_1e5")
    asm.fcmp_d(6, 3)
    asm.b_cond("gt", "_tob_fail9")

    _emit_branch_if_nonfinite(asm, 5, 9, "_tob_fail9")
    asm.ldr_d_lit(3, "c_1e13m")
    asm.fcmp_d(5, 3)
    asm.b_cond("mi", "_tob_conv")

    asm.ldr(9, SP, 40)
    asm.cmp(25, 9)
    asm.b_cond("hs", "_tob_fail10")
    asm.add_imm(25, 25, 1)
    asm.b("_tob_it")

    asm.label("_tob_conv")
    # Final LL, H, AME, beta = theta / h, sigma = 1 / h, exact Jacobian SEs
    asm.mov(0, 20)
    _ws_addr(asm, 1, WS_THETA)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    asm.ldr_d(0, SP, 8)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_neon_log_2d")
    asm.ldr_d_lit(1, "c_nhalf_log2pi")
    asm.fadd_d(0, 0, 1)
    asm.dup_2d_elem0(11, 0)  # c0
    asm.eor_v16b(8, 8, 8)  # ll
    asm.eor_v16b(9, 9, 9)  # Phi_acc
    asm.eor_v16b(10, 10, 10)  # hhh_acc

    asm.ldr(12, WS, WS_ETA)
    asm.mov(13, 19)
    asm.mov(14, 21)
    asm.ldr(17, WS, WS_HVEC)
    asm.mov(27, 22)
    asm.label("_tob_fin")
    # Note: Phi(eta) = 1 - Phi(-eta)! So ONE _neon_norm_stats_2d(-eta) gives BOTH lp_c, r_c AND Phi(eta) = 1 - v1!!
    asm.ldr_q(0, 12, 0)
    asm.fneg_2d(0, 0)
    asm.bl("_neon_norm_stats_2d")  # v1=Phi(-eta), v2=lp_c, v3=r_c
    asm.ldr_q_post(4, 12, 16)
    asm.ldr_q_post(5, 13, 16)
    asm.ldr_q_post(6, 14, 16)
    asm.ldr_q_lit(24, "c_one_2d")
    asm.fsub_2d(16, 24, 1)  # Phi(eta) = 1 - Phi(-eta)
    asm.fmla_2d(9, 6, 16)
    asm.fcmgt_2d_zero(7, 5)
    asm.fsub_2d(16, 3, 4)
    asm.fmul_2d(16, 3, 16)  # d_c
    asm.ldr_d(18, SP, 8)
    asm.dup_2d_elem0(18, 18)  # vh
    asm.fmul_2d(17, 18, 5)
    asm.fsub_2d(17, 17, 4)  # res
    asm.fmul_2d(19, 17, 17)
    asm.ldr_q_lit(20, "c_nhalf_2d")
    asm.orr_v16b(21, 11, 11)
    asm.fmla_2d(21, 20, 19)  # lp_u
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 21, 2)
    asm.fmla_2d(8, 6, 22)
    asm.orr_v16b(22, 7, 7)
    asm.bsl_v16b(22, 24, 16)
    asm.fmul_2d(22, 6, 22)
    asm.str_q_post(22, 17, 16)
    asm.fdiv_2d(25, 24, 18)
    asm.fmul_2d(26, 25, 25)
    asm.fmla_2d(26, 5, 5)
    asm.eor_v16b(27, 27, 27)
    asm.bsl_v16b(7, 26, 27)
    asm.fmla_2d(10, 6, 7)
    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_tob_fin")

    asm.faddp_d(0, 8)
    asm.str_d(0, SP, 0)  # final ll

    # beta = theta * sig; sigma = 1/h; var = sig^2
    asm.ldr_d(1, SP, 8)
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(2, 2, 1)  # d2 = sig
    _ws_addr(asm, 9, WS_AUX)
    asm.str_d(2, 9, 0)  # sigma
    asm.fmul_d(3, 2, 2)
    asm.str_d(3, 9, 16)  # var_e

    _ws_addr(asm, 10, WS_THETA)
    _ws_addr(asm, 11, WS_EST)
    asm.faddp_d(4, 9)
    asm.ldr_d(5, SP, 16)  # sum_w
    asm.fdiv_d(4, 4, 5)  # mean(Phi)
    asm.movz(12, 0)
    asm.label("_tob_out_b")
    asm.ldr_d_reg_lsl3(0, 10, 12)
    asm.fmul_d(0, 0, 2)  # beta_j
    asm.str_d_reg_lsl3(0, 24, 12)
    asm.fmul_d(0, 0, 4)  # ame_j
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_tob_out_b")

    # Compute OIM SEs if requested
    asm.ldr(9, SP, 32)
    asm.cbz(9, "_tob_ok")

    asm.mov(0, 20)
    asm.movz(1, 0)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.movz(5, 0)
    _ws_addr(asm, 6, WS_H)
    asm.ldr(7, SP, 48)  # P
    asm.bl("_neon_accum_gH")

    _ws_addr(asm, 10, WS_H)
    asm.ldr(11, SP, 48)  # P
    asm.madd(12, 23, 11, 23)
    asm.faddp_d(0, 10)
    asm.str_d_reg_lsl3(0, 10, 12)

    asm.movz(12, 0)
    asm.label("_tob_fhk_j")
    asm.cmp(12, 23)
    asm.b_cond("hs", "_tob_fhk_done")
    asm.mul(13, 12, 22)
    asm.add(13, 20, 13, shift_lsl=3)
    asm.mov(14, 19)
    asm.mov(15, 21)
    asm.mov(17, 22)
    asm.eor_v16b(0, 0, 0)
    asm.label("_tob_fhk_i")
    asm.ldr_q_post(1, 14, 16)
    asm.ldr_q_post(2, 15, 16)
    asm.ldr_q_post(3, 13, 16)
    asm.fmul_2d(1, 1, 2)
    asm.fmla_2d(0, 1, 3)
    asm.subs_imm(17, 17, 2)
    asm.b_cond("ne", "_tob_fhk_i")
    asm.faddp_d(0, 0)
    asm.fneg_d(0, 0)
    asm.madd(13, 12, 11, 23)
    asm.str_d_reg_lsl3(0, 10, 13)
    asm.madd(13, 23, 11, 12)
    asm.str_d_reg_lsl3(0, 10, 13)
    asm.add_imm(12, 12, 1)
    asm.b("_tob_fhk_j")

    asm.label("_tob_fhk_done")
    asm.ldr(26, SP, 48)  # P
    _ws_addr(asm, 0, WS_VTH)
    asm.mul(1, 26, 26)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")
    _ws_addr(asm, 9, WS_VTH)
    asm.ldr_d_lit(0, "c_one")
    asm.movz(10, 0)
    asm.label("_tob_eye")
    asm.madd(11, 10, 26, 10)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 26)
    asm.b_cond("lo", "_tob_eye")
    _ws_addr(asm, 0, WS_H)
    _ws_addr(asm, 1, WS_VTH)
    asm.mov(2, 26)
    asm.mov(3, 26)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_tob_fail9")

    # Delta-method SEs: vj = sig^2 * (Vth[j,j] - 2*bj*Vth[j,K] + bj^2*Vth[K,K])
    _ws_addr(asm, 9, WS_VTH)
    _ws_addr(asm, 10, WS_AUX)
    _ws_addr(asm, 11, WS_BTRY)  # se_beta_out
    asm.ldr_d(2, 10, 0)  # sig
    asm.fmul_d(3, 2, 2)  # sig^2
    asm.madd(12, 23, 26, 23)
    asm.ldr_d_reg_lsl3(4, 9, 12)  # v_hh
    _emit_branch_if_nonfinite(asm, 4, 13, "_tob_fail9")
    asm.fcmp_d_zero(4)
    asm.b_cond("le", "_tob_fail9")
    asm.ldr_d_lit(6, "c_two")

    asm.movz(12, 0)
    asm.label("_tob_se_loop")
    asm.ldr_d_reg_lsl3(0, 24, 12)  # bj
    asm.madd(13, 12, 26, 12)
    asm.ldr_d_reg_lsl3(1, 9, 13)  # V[j,j]
    asm.madd(13, 12, 26, 23)
    asm.ldr_d_reg_lsl3(5, 9, 13)  # V[j,K]
    asm.fmul_d(5, 5, 6)  # 2*V[j,K]
    asm.fmsub_d(1, 0, 5, 1)  # V[j,j] - 2*bj*V[j,K]
    asm.fmul_d(0, 0, 0)
    asm.fmadd_d(1, 0, 4, 1)  # + bj^2*v_hh
    asm.fmul_d(1, 1, 3)  # * sig^2
    _emit_branch_if_nonfinite(asm, 1, 13, "_tob_fail9")
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_tob_fail9")
    asm.fsqrt_d(1, 1)
    asm.str_d_reg_lsl3(1, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_tob_se_loop")

    asm.fsqrt_d(4, 4)
    asm.fmul_d(4, 4, 3)  # se_sigma = sig^2 * sqrt(v_hh)
    asm.str_d(4, 10, 8)
    asm.fmul_d(4, 4, 2)
    asm.fmul_d(4, 4, 6)  # se_var = 2 * sig * se_sigma
    asm.str_d(4, 10, 24)

    asm.label("_tob_ok")
    asm.ldr_d(0, SP, 0)
    asm.mov(1, 25)
    asm.movz(0, 0)
    asm.b("_tob_ret")
    asm.label("_tob_fail9")
    asm.movz(0, 9)
    asm.b("_tob_ret")
    asm.label("_tob_fail10")
    asm.movz(0, 10)

    asm.label("_tob_ret")
    asm.ldp_q(10, 11, SP, 96)
    asm.ldp_q(8, 9, SP, 64)
    asm.add_imm(SP, SP, 128)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_fit_heckman_2step(asm: Arm64Asm) -> None:
    """Mode 3: Heckman 2-Step with exact Heckman (1979) / Greene (1981) asymptotic SEs.

    Args: x0=wt_pad, x1=max_iter, x2=compute_se (0 or 1), x3=th2_out (K1+1), x4=gamma_out (K2)
    Reads s_pad, y_pad, X_pad, Z_pad, N_pad, K1, K2 from WS.
    Writes:
      th2_out[0..K1] (beta, lambda), gamma_out[0..K2-1]
      WS_AUX[0]=rho, WS_AUX[8]=sigma, WS_AUX[16]=lambda
      If compute_se != 0: WS_BTRY[0..K1]=se_th2, WS_EST[0..K2-1]=se_gamma
    Returns: x0=rc, x1=iters (Stage-1 Probit iters).
    """
    asm.label("_fit_heckman_2step")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 96)
    asm.stp_q(8, 9, SP, 64)
    # [SP+0]=compute_se, [SP+8]=iters, [SP+16]=n1_w, [SP+24]=sum_del, [SP+32]=sig2, [SP+40]=rho2, [SP+48]=M2(=K1+1)

    asm.mov(19, 0)  # wt_pad
    asm.mov(20, 1)  # max_iter
    asm.str(2, SP, 0)  # compute_se
    asm.mov(21, 3)  # th2_out
    asm.mov(22, 4)  # gamma_out
    asm.ldr(23, WS, WS_NPAD)
    asm.ldr(24, WS, WS_K1)
    asm.ldr(25, WS, WS_K2)
    asm.add_imm(26, 24, 1)  # M2 = K1 + 1
    asm.str(26, SP, 48)

    # Stage 1: Probit(s on Z) -> gamma_out, Vg (WS_VG if compute_se else 0); leaves zg = Z*gamma in WS_ETA
    asm.ldr(0, WS, WS_S_PAD)
    asm.ldr(1, WS, WS_Z_PAD)
    asm.mov(2, 19)
    asm.mov(3, 23)
    asm.mov(4, 25)
    asm.mov(5, 20)
    asm.mov(6, 22)
    asm.ldr(9, SP, 0)
    asm.movz(7, 0)
    asm.cbz(9, "_h2s_no_vg")
    _ws_addr(asm, 7, WS_VG)
    asm.label("_h2s_no_vg")
    asm.bl("_fit_probit")
    asm.cbnz(0, "_h2s_ret")
    asm.str(1, SP, 8)  # iters

    # Save se_gamma = sqrt(diag(WS_VG)) -> WS_EST if compute_se
    asm.ldr(9, SP, 0)
    asm.cbz(9, "_h2s_stage2")
    _ws_addr(asm, 10, WS_VG)
    _ws_addr(asm, 11, WS_EST)
    asm.movz(12, 0)
    asm.label("_h2s_seg")
    asm.madd(13, 12, 25, 12)
    asm.ldr_d_reg_lsl3(0, 10, 13)
    _emit_branch_if_nonfinite(asm, 0, 14, "_h2s_fail9")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_h2s_fail9")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 25)
    asm.b_cond("lo", "_h2s_seg")

    asm.label("_h2s_stage2")
    # Copy X_pad (K1 * N_pad doubles) -> W_mat
    asm.ldr(0, WS, WS_W_MAT)
    asm.ldr(1, WS, WS_X_PAD)
    asm.mul(2, 24, 23)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")

    # Fill W_mat[:, K1] = lam, lam_buf, del_buf, h_vec = ws, r_vec = ws * y; sum n1_w & del_acc
    # Note: _neon_norm_stats_2d clobbers x9, x10, x11 and preserves x0..x8, x12..x17, x19..x28!
    asm.ldr(4, WS, WS_W_MAT)
    asm.mul(9, 24, 23)
    asm.add(4, 4, 9, shift_lsl=3)  # x4 = lam_col cursor
    asm.ldr(5, WS, WS_ETA)  # x5 = zg cursor
    asm.ldr(12, WS, WS_S_PAD)
    asm.mov(13, 19)  # wt
    asm.ldr(14, WS, WS_Y_PAD)
    asm.ldr(15, WS, WS_RVEC)
    asm.ldr(17, WS, WS_HVEC)
    asm.ldr(6, WS, WS_LAM_BUF)
    asm.ldr(7, WS, WS_DEL_BUF)
    asm.mov(27, 23)
    asm.eor_v16b(8, 8, 8)  # n1_acc
    asm.eor_v16b(9, 9, 9)  # del_acc
    asm.label("_h2s_imr_loop")
    asm.ldr_q(0, 5, 0)  # zg
    asm.bl("_neon_norm_stats_2d")  # v3 = lam
    asm.ldr_q_post(16, 5, 16)  # zg
    asm.ldr_q_post(17, 12, 16)  # s
    asm.ldr_q_post(18, 13, 16)  # wt
    asm.ldr_q_post(19, 14, 16)  # y
    asm.ldr_q_lit(20, "c_half_2d")
    asm.fcmgt_2d(21, 17, 20)  # sel = (s > 0.5)
    asm.eor_v16b(22, 22, 22)
    asm.orr_v16b(23, 21, 21)
    asm.bsl_v16b(23, 18, 22)  # ws = sel ? wt : 0
    asm.fadd_2d(24, 3, 16)
    asm.fmul_2d(24, 3, 24)  # del = lam*(lam + zg)
    asm.orr_v16b(25, 21, 21)
    asm.bsl_v16b(25, 3, 22)  # masked lam
    asm.orr_v16b(26, 21, 21)
    asm.bsl_v16b(26, 24, 22)  # masked del
    asm.str_q_post(25, 4, 16)
    asm.str_q_post(25, 6, 16)
    asm.str_q_post(26, 7, 16)
    asm.str_q_post(23, 17, 16)  # h_vec = ws
    asm.fmul_2d(27, 23, 19)
    asm.str_q_post(27, 15, 16)  # r_vec = ws * y
    asm.fadd_2d(8, 8, 23)
    asm.fmla_2d(9, 23, 26)
    asm.subs_imm(27, 27, 2)
    asm.b_cond("ne", "_h2s_imr_loop")

    asm.faddp_d(0, 8)  # n1_w
    asm.str_d(0, SP, 16)
    asm.faddp_d(1, 9)  # sum_del
    asm.str_d(1, SP, 24)
    asm.scvtf_d_x(2, 26)  # (double)M2
    asm.fcmp_d(0, 2)
    asm.b_cond("ls", "_h2s_fail9")  # n1_w <= M2

    # Wty -> WS_WTY, WtW -> WS_H; invert WtW -> WS_A_MAT
    asm.ldr(0, WS, WS_W_MAT)
    asm.ldr(1, WS, WS_RVEC)
    asm.ldr(2, WS, WS_HVEC)
    asm.mov(3, 23)
    asm.mov(4, 26)
    _ws_addr(asm, 5, WS_WTY)
    _ws_addr(asm, 6, WS_H)
    asm.mov(7, 26)
    asm.bl("_neon_accum_gH")

    _ws_addr(asm, 0, WS_A_MAT)
    asm.mul(1, 26, 26)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")
    _ws_addr(asm, 9, WS_A_MAT)
    asm.ldr_d_lit(0, "c_one")
    asm.movz(10, 0)
    asm.label("_h2s_eye")
    asm.madd(11, 10, 26, 10)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 26)
    asm.b_cond("lo", "_h2s_eye")

    _ws_addr(asm, 0, WS_H)
    _ws_addr(asm, 1, WS_A_MAT)
    asm.mov(2, 26)
    asm.mov(3, 26)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_h2s_fail9")

    # th2 = A * Wty
    _ws_addr(asm, 9, WS_A_MAT)
    _ws_addr(asm, 10, WS_WTY)
    asm.movz(11, 0)
    asm.label("_h2s_th_j")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(12, 0)
    asm.label("_h2s_th_l")
    asm.madd(13, 11, 26, 12)
    asm.ldr_d_reg_lsl3(1, 9, 13)
    asm.ldr_d_reg_lsl3(2, 10, 12)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 26)
    asm.b_cond("lo", "_h2s_th_l")
    asm.str_d_reg_lsl3(0, 21, 11)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 26)
    asm.b_cond("lo", "_h2s_th_j")

    # Residuals -> rss -> sig2, sig, rho
    asm.ldr(0, WS, WS_W_MAT)
    asm.mov(1, 21)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 23)
    asm.mov(4, 26)
    asm.bl("_neon_matvec")

    asm.ldr(10, WS, WS_Y_PAD)
    asm.ldr(11, WS, WS_ETA)
    asm.ldr(12, WS, WS_HVEC)  # ws
    asm.mov(13, 23)
    asm.eor_v16b(0, 0, 0)
    asm.label("_h2s_rss")
    asm.ldr_q_post(1, 10, 16)
    asm.ldr_q_post(2, 11, 16)
    asm.ldr_q_post(3, 12, 16)
    asm.fsub_2d(1, 1, 2)
    asm.fmul_2d(1, 1, 1)
    asm.fmla_2d(0, 3, 1)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("ne", "_h2s_rss")
    asm.faddp_d(0, 0)  # rss
    asm.ldr_d(1, SP, 16)  # n1_w
    asm.fdiv_d(0, 0, 1)  # rss / n1_w
    asm.ldr_d(2, SP, 24)  # sum_del
    asm.fdiv_d(2, 2, 1)  # mean_del
    asm.ldr_d_reg_lsl3(3, 21, 24)  # blam = th2[K1]
    asm.fmul_d(4, 3, 3)
    asm.fmadd_d(0, 2, 4, 0)  # sig2
    asm.str_d(0, SP, 32)
    asm.ldr_d_lit(1, "c_1e18m")
    asm.fmax_d(1, 0, 1)
    asm.fsqrt_d(1, 1)  # sig
    asm.fdiv_d(2, 3, 1)  # rho = blam / sig
    _ws_addr(asm, 9, WS_AUX)
    asm.str_d(2, 9, 0)  # rho
    asm.str_d(1, 9, 8)  # sigma
    asm.str_d(3, 9, 16)  # lambda

    asm.ldr(9, SP, 0)
    asm.cbz(9, "_h2s_ok")

    # Exact Heckman-Greene 2-step covariance: V = sig2 * A * (C + rho_c^2 * M * Vg * M') * A
    asm.ldr_d_lit(4, "c_negone")
    asm.ldr_d_lit(5, "c_one")
    asm.fmax_d(2, 2, 4)
    asm.fmin_d(2, 2, 5)  # rho_c
    asm.fmul_d(2, 2, 2)  # rho2
    asm.str_d(2, SP, 40)
    asm.dup_2d_elem0(0, 2)  # vrho2
    asm.ldr_q_lit(1, "c_one_2d")

    asm.ldr(10, WS, WS_HVEC)  # ws
    asm.ldr(11, WS, WS_DEL_BUF)  # del
    asm.ldr(12, WS, WS_RVEC)  # di_vec = ws*(1 - rho2*del)
    asm.mov(13, 23)
    asm.label("_h2s_di_loop")
    asm.ldr_q_post(2, 10, 16)  # ws
    asm.ldr_q(3, 11, 0)  # del
    asm.orr_v16b(4, 1, 1)
    asm.fmls_2d(4, 0, 3)  # 1 - rho2*del
    asm.fmul_2d(4, 2, 4)
    asm.str_q_post(4, 12, 16)
    asm.fmul_2d(3, 2, 3)  # ws * del -> del_buf
    asm.str_q_post(3, 11, 16)
    asm.subs_imm(13, 13, 2)
    asm.b_cond("ne", "_h2s_di_loop")

    # C = W' diag(r_vec) W -> WS_C_MAT (M2 x M2)
    asm.ldr(0, WS, WS_W_MAT)
    asm.movz(1, 0)
    asm.ldr(2, WS, WS_RVEC)
    asm.mov(3, 23)
    asm.mov(4, 26)
    asm.movz(5, 0)
    _ws_addr(asm, 6, WS_C_MAT)
    asm.mov(7, 26)
    asm.bl("_neon_accum_gH")

    # M[j, k] = sum_i del_buf[i] * W[j, i] * Z[k, i] -> WS_M_MAT (M2 x K2)
    _ws_addr(asm, 9, WS_M_MAT)
    asm.ldr(10, WS, WS_W_MAT)
    asm.ldr(11, WS, WS_Z_PAD)
    asm.movz(12, 0)  # j
    asm.label("_h2s_m_j")
    asm.mul(13, 12, 23)
    asm.add(13, 10, 13, shift_lsl=3)  # wj
    asm.movz(14, 0)  # k
    asm.label("_h2s_m_k")
    asm.mul(15, 14, 23)
    asm.add(15, 11, 15, shift_lsl=3)  # zk
    asm.ldr(6, WS, WS_DEL_BUF)
    asm.mov(7, 13)
    asm.mov(17, 23)
    asm.eor_v16b(0, 0, 0)
    asm.label("_h2s_m_i")
    asm.ldr_q_post(1, 6, 16)
    asm.ldr_q_post(2, 7, 16)
    asm.ldr_q_post(3, 15, 16)
    asm.fmul_2d(1, 1, 2)
    asm.fmla_2d(0, 1, 3)
    asm.subs_imm(17, 17, 2)
    asm.b_cond("ne", "_h2s_m_i")
    asm.faddp_d(0, 0)
    asm.madd(17, 12, 25, 14)
    asm.str_d_reg_lsl3(0, 9, 17)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 25)
    asm.b_cond("lo", "_h2s_m_k")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 26)
    asm.b_cond("lo", "_h2s_m_j")

    # MV = M * Vg (M2 x K2) -> WS_MV_MAT
    _ws_addr(asm, 9, WS_M_MAT)
    _ws_addr(asm, 10, WS_VG)
    _ws_addr(asm, 11, WS_MV_MAT)
    asm.movz(12, 0)  # j
    asm.label("_h2s_mv_j")
    asm.movz(13, 0)  # k
    asm.label("_h2s_mv_k")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(14, 0)  # r
    asm.label("_h2s_mv_r")
    asm.madd(15, 12, 25, 14)
    asm.ldr_d_reg_lsl3(1, 9, 15)
    asm.madd(15, 14, 25, 13)
    asm.ldr_d_reg_lsl3(2, 10, 15)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 25)
    asm.b_cond("lo", "_h2s_mv_r")
    asm.madd(15, 12, 25, 13)
    asm.str_d_reg_lsl3(0, 11, 15)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 25)
    asm.b_cond("lo", "_h2s_mv_k")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 26)
    asm.b_cond("lo", "_h2s_mv_j")

    # C += rho2 * MV * M'
    _ws_addr(asm, 10, WS_C_MAT)
    asm.ldr_d(3, SP, 40)  # rho2
    asm.movz(12, 0)
    asm.label("_h2s_q_j")
    asm.movz(13, 0)
    asm.label("_h2s_q_l")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(14, 0)
    asm.label("_h2s_q_k")
    asm.madd(15, 12, 25, 14)
    asm.ldr_d_reg_lsl3(1, 11, 15)
    asm.madd(15, 13, 25, 14)
    asm.ldr_d_reg_lsl3(2, 9, 15)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 25)
    asm.b_cond("lo", "_h2s_q_k")
    asm.madd(15, 12, 26, 13)
    asm.ldr_d_reg_lsl3(4, 10, 15)
    asm.fmadd_d(4, 3, 0, 4)
    asm.str_d_reg_lsl3(4, 10, 15)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 26)
    asm.b_cond("lo", "_h2s_q_l")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 26)
    asm.b_cond("lo", "_h2s_q_j")

    # AC = A * C -> WS_AC_MAT; se_th2[j] = sqrt(max(sig2 * dot(AC[j,:], A[:,j]), 0)) -> WS_BTRY
    _ws_addr(asm, 9, WS_A_MAT)
    _ws_addr(asm, 11, WS_AC_MAT)
    asm.movz(12, 0)
    asm.label("_h2s_ac_j")
    asm.movz(13, 0)
    asm.label("_h2s_ac_l")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(14, 0)
    asm.label("_h2s_ac_r")
    asm.madd(15, 12, 26, 14)
    asm.ldr_d_reg_lsl3(1, 9, 15)
    asm.madd(15, 14, 26, 13)
    asm.ldr_d_reg_lsl3(2, 10, 15)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 26)
    asm.b_cond("lo", "_h2s_ac_r")
    asm.madd(15, 12, 26, 13)
    asm.str_d_reg_lsl3(0, 11, 15)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 26)
    asm.b_cond("lo", "_h2s_ac_l")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 26)
    asm.b_cond("lo", "_h2s_ac_j")

    _ws_addr(asm, 10, WS_BTRY)
    asm.ldr_d(3, SP, 32)  # sig2
    asm.ldr_d_lit(4, "c_zero")
    asm.movz(12, 0)
    asm.label("_h2s_se_j")
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(14, 0)
    asm.label("_h2s_se_r")
    asm.madd(15, 12, 26, 14)
    asm.ldr_d_reg_lsl3(1, 11, 15)
    asm.madd(15, 14, 26, 12)
    asm.ldr_d_reg_lsl3(2, 9, 15)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 26)
    asm.b_cond("lo", "_h2s_se_r")
    asm.fmul_d(0, 0, 3)
    _emit_branch_if_nonfinite(asm, 0, 15, "_h2s_fail9")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_h2s_fail9")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 10, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 26)
    asm.b_cond("lo", "_h2s_se_j")

    asm.label("_h2s_ok")
    asm.ldr(1, SP, 8)
    asm.movz(0, 0)
    asm.b("_h2s_ret")
    asm.label("_h2s_fail9")
    asm.movz(0, 9)

    asm.label("_h2s_ret")
    asm.ldp_q(8, 9, SP, 64)
    asm.add_imm(SP, SP, 96)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_heckman_mle(asm: Arm64Asm) -> None:
    """Mode 4: Heckman Full MLE (Exact Analytical Gradient + Exact Analytical Hessian).

    Subroutine 1: _heckman_mle_eval(x0=psi, x1=grad_or_0, x2=negH_or_0) -> d0=ll
    Subroutine 2: _fit_heckman_mle(x0=psi_out, x1=se_out, x2=max_iter) -> x0=rc, x1=iters, d0=ll
    """
    # ---- _heckman_mle_eval ----
    asm.label("_heckman_mle_eval")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 256)
    asm.stp_q(8, 9, SP, 192)
    asm.stp_q(10, 11, SP, 224)
    # Stack slots:
    # [SP+0]=a, [SP+8]=c, [SP+16]=h, [SP+24]=c0(-0.5*log2pi - tau), [SP+32]=P, [SP+40]=idx_a, [SP+48]=idx_t
    # [SP+64..159] = 6x16B lane arrays: s[2], w[2], zg[2], u[2], ww[2], r[2]

    asm.mov(19, 0)  # psi
    asm.mov(20, 1)  # grad
    asm.mov(21, 2)  # negH
    asm.ldr(22, WS, WS_NPAD)
    asm.ldr(23, WS, WS_K1)
    asm.ldr(24, WS, WS_K2)
    asm.add(9, 23, 24)  # idx_a
    asm.str(9, SP, 40)
    asm.add_imm(10, 9, 1)  # idx_t
    asm.str(10, SP, 48)
    asm.add_imm(25, 9, 2)  # P = K1 + K2 + 2
    asm.str(25, SP, 32)

    # Compute a=sinh(alpha), c=cosh(alpha), h=exp(-tau) using ONE _neon_exp_2d call!
    asm.ldr_d_reg_lsl3(0, 19, 9)  # alpha
    asm.fneg_d(1, 0)
    asm.ins_d_from_d0(0, 1, 1)  # v0 = [alpha, -alpha]
    asm.bl("_neon_exp_2d")
    asm.dup_d_elem1(1, 0)  # ema
    asm.fsub_d(2, 0, 1)
    asm.ldr_d_lit(3, "c_half")
    asm.fmul_d(2, 2, 3)  # a = sinh(alpha)
    asm.str_d(2, SP, 0)
    asm.fadd_d(4, 0, 1)
    asm.fmul_d(4, 4, 3)  # c = cosh(alpha)
    asm.str_d(4, SP, 8)

    asm.ldr(10, SP, 48)
    asm.ldr_d_reg_lsl3(0, 19, 10)  # tau
    asm.ldr_d_lit(1, "c_nhalf_log2pi")
    asm.fsub_d(1, 1, 0)  # c0 = -0.5*log2pi - tau
    asm.str_d(1, SP, 24)
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_neon_exp_2d")
    asm.str_d(0, SP, 16)  # h = exp(-tau)

    # zg_buf (WS_ETA) = Z * gamma; xb_buf (WS_RVEC) = X * beta
    asm.ldr(0, WS, WS_Z_PAD)
    asm.add(1, 19, 23, shift_lsl=3)
    asm.ldr(2, WS, WS_ETA)
    asm.mov(3, 22)
    asm.mov(4, 24)
    asm.bl("_neon_matvec")

    asm.ldr(0, WS, WS_X_PAD)
    asm.mov(1, 19)
    asm.ldr(2, WS, WS_RVEC)
    asm.mov(3, 22)
    asm.mov(4, 23)
    asm.bl("_neon_matvec")

    asm.cbz(20, "_hm_no_zg")
    asm.mov(0, 20)
    asm.lsl_imm(1, 25, 3)
    asm.bl("_zero_mem")
    asm.label("_hm_no_zg")
    asm.cbz(21, "_hm_no_zh")
    asm.mov(0, 21)
    asm.mul(1, 25, 25)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")
    asm.label("_hm_no_zh")

    # 2-wide NEON loop over i = 0, 2, ..., N_pad - 2
    asm.eor_v16b(8, 8, 8)  # ll_acc
    asm.ldr_d(0, SP, 0)
    asm.dup_2d_elem0(9, 0)  # va
    asm.ldr_d(0, SP, 8)
    asm.dup_2d_elem0(10, 0)  # vc
    asm.ldr_d(0, SP, 16)
    asm.dup_2d_elem0(11, 0)  # vh

    asm.movz(26, 0)  # i = 0
    asm.label("_hm_i_loop")
    asm.cmp(26, 22)
    asm.b_cond("hs", "_hm_i_done")

    asm.lsl_imm(12, 26, 3)  # byte offset i*8
    asm.ldr(13, WS, WS_S_PAD)
    asm.add(13, 13, 12)
    asm.ldr_q(16, 13, 0)  # si
    asm.ldr(13, WS, WS_WT_UNIT)
    asm.add(13, 13, 12)
    asm.ldr_q(17, 13, 0)  # wi
    asm.ldr(13, WS, WS_ETA)
    asm.add(13, 13, 12)
    asm.ldr_q(18, 13, 0)  # zg
    asm.ldr(13, WS, WS_Y_PAD)
    asm.add(13, 13, 12)
    asm.ldr_q(19, 13, 0)  # yi
    asm.ldr(13, WS, WS_RVEC)
    asm.add(13, 13, 12)
    asm.ldr_q(20, 13, 0)  # xb

    # u = h * (y - xb); w = c*zg + a*u; arg = sel ? w : -zg
    asm.fsub_2d(21, 19, 20)
    asm.fmul_2d(21, 11, 21)  # u
    asm.fmul_2d(22, 10, 18)
    asm.fmla_2d(22, 9, 21)  # w
    asm.ldr_q_lit(23, "c_half_2d")
    asm.fcmgt_2d(24, 16, 23)  # sel
    asm.fneg_2d(25, 18)
    asm.orr_v16b(0, 24, 24)
    asm.bsl_v16b(0, 22, 25)  # arg

    # Save si, wi, zg, u, w onto stack [SP+64..143] before calling _neon_norm_stats_2d!
    asm.stp_q(16, 17, SP, 64)
    asm.stp_q(18, 21, SP, 96)
    asm.str_q(22, SP, 128)
    asm.bl("_neon_norm_stats_2d")  # v2=lp, v3=r
    asm.str_q(3, SP, 144)

    asm.ldp_q(16, 17, SP, 64)  # si, wi
    asm.ldr_q(21, SP, 112)  # u
    asm.ldr_q_lit(23, "c_half_2d")
    asm.fcmgt_2d(24, 16, 23)  # sel
    asm.ldr_d(4, SP, 24)
    asm.dup_2d_elem0(4, 4)  # c0
    asm.ldr_q_lit(5, "c_nhalf_2d")
    asm.fmul_2d(6, 21, 21)
    asm.fmla_2d(4, 5, 6)
    asm.fadd_2d(4, 4, 2)  # ll1
    asm.bsl_v16b(24, 4, 2)
    asm.fmla_2d(8, 17, 24)

    # Skip grad/negH if both NULL
    asm.orr_reg(9, 20, 21)
    asm.cbz(9, "_hm_i_next")

    # Process lane 0 and lane 1
    asm.movz(27, 0)  # lane = 0
    asm.label("_hm_lane")
    asm.add_imm(9, SP, 80)  # wi array
    asm.ldr_d_reg_lsl3(0, 9, 27)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_hm_lane_next")

    asm.add(10, 26, 27)  # idx = i + lane
    asm.add_imm(9, SP, 64)
    asm.ldr_d_reg_lsl3(0, 9, 27)  # s_l
    asm.ldr_d_lit(1, "c_half")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_hm_lane_sel")

    # Censored lane (s == 0): grad[K1+k] -= r0*Z[k,idx]; negH[K1+k,K1+m] += d0*Z[k]*Z[m]
    asm.add_imm(9, SP, 144)
    asm.ldr_d_reg_lsl3(2, 9, 27)  # d2 = r0
    asm.add_imm(9, SP, 96)
    asm.ldr_d_reg_lsl3(3, 9, 27)  # d3 = zg
    asm.ldr(11, WS, WS_Z_PAD)

    asm.cbz(20, "_hm_c_nog")
    asm.movz(12, 0)
    asm.label("_hm_c_g")
    asm.madd(13, 12, 22, 10)
    asm.ldr_d_reg_lsl3(4, 11, 13)
    asm.add(14, 23, 12)
    asm.ldr_d_reg_lsl3(5, 20, 14)
    asm.fmsub_d(5, 2, 4, 5)
    asm.str_d_reg_lsl3(5, 20, 14)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 24)
    asm.b_cond("lo", "_hm_c_g")

    asm.label("_hm_c_nog")
    asm.cbz(21, "_hm_lane_next")
    asm.fsub_d(3, 2, 3)
    asm.fmul_d(3, 2, 3)  # d3 = d0 = r0*(r0 - zg)
    asm.movz(12, 0)
    asm.label("_hm_c_hk")
    asm.madd(13, 12, 22, 10)
    asm.ldr_d_reg_lsl3(4, 11, 13)
    asm.fmul_d(4, 3, 4)  # d0 * Zk
    asm.add(14, 23, 12)  # K1 + k
    asm.mov(15, 12)
    asm.label("_hm_c_hm")
    asm.madd(13, 15, 22, 10)
    asm.ldr_d_reg_lsl3(5, 11, 13)
    asm.add(17, 23, 15)  # K1 + m
    asm.madd(13, 14, 25, 17)
    asm.ldr_d_reg_lsl3(6, 21, 13)
    asm.fmadd_d(6, 4, 5, 6)
    asm.str_d_reg_lsl3(6, 21, 13)
    asm.add_imm(15, 15, 1)
    asm.cmp(15, 24)
    asm.b_cond("lo", "_hm_c_hm")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 24)
    asm.b_cond("lo", "_hm_c_hk")
    asm.b("_hm_lane_next")

    # Uncensored lane (s == 1)
    asm.label("_hm_lane_sel")
    # Load scalar lane values into d16..d23:
    # d16=zg, d17=u, d18=w, d19=r1, d20=a, d21=c, d22=h, d23=dw_da, d24=hu_ar
    asm.add_imm(9, SP, 96)
    asm.ldr_d_reg_lsl3(16, 9, 27)  # zg
    asm.add_imm(9, SP, 112)
    asm.ldr_d_reg_lsl3(17, 9, 27)  # u
    asm.add_imm(9, SP, 128)
    asm.ldr_d_reg_lsl3(18, 9, 27)  # w
    asm.add_imm(9, SP, 144)
    asm.ldr_d_reg_lsl3(19, 9, 27)  # r1
    asm.ldr_d(20, SP, 0)  # a
    asm.ldr_d(21, SP, 8)  # c
    asm.ldr_d(22, SP, 16)  # h
    asm.fmul_d(23, 20, 16)
    asm.fmadd_d(23, 21, 17, 23)  # dw_da = a*zg + c*u
    asm.fmsub_d(24, 20, 19, 17)  # u - a*r1
    asm.fmul_d(24, 22, 24)  # hu_ar = h*(u - a*r1)

    asm.ldr(11, WS, WS_X_PAD)
    asm.ldr(6, WS, WS_Z_PAD)

    asm.cbz(20, "_hm_u_nog")
    # grad[:K1] += hu_ar * Xj
    asm.movz(12, 0)
    asm.label("_hm_u_gb")
    asm.madd(13, 12, 22, 10)
    asm.ldr_d_reg_lsl3(0, 11, 13)
    asm.ldr_d_reg_lsl3(1, 20, 12)
    asm.fmadd_d(1, 24, 0, 1)
    asm.str_d_reg_lsl3(1, 20, 12)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_hm_u_gb")
    # grad[K1:K1+K2] += (c*r1) * Zk
    asm.fmul_d(2, 21, 19)
    asm.movz(12, 0)
    asm.label("_hm_u_gg")
    asm.madd(13, 12, 22, 10)
    asm.ldr_d_reg_lsl3(0, 6, 13)
    asm.add(14, 23, 12)
    asm.ldr_d_reg_lsl3(1, 20, 14)
    asm.fmadd_d(1, 2, 0, 1)
    asm.str_d_reg_lsl3(1, 20, 14)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 24)
    asm.b_cond("lo", "_hm_u_gg")
    # grad[idx_a] += r1*dw_da; grad[idx_t] += -1 + u^2 - a*r1*u
    asm.ldr(14, SP, 40)
    asm.ldr_d_reg_lsl3(0, 20, 14)
    asm.fmadd_d(0, 19, 23, 0)
    asm.str_d_reg_lsl3(0, 20, 14)
    asm.ldr(15, SP, 48)
    asm.ldr_d_reg_lsl3(0, 20, 15)
    asm.ldr_d_lit(1, "c_negone")
    asm.fmadd_d(1, 17, 17, 1)  # -1 + u^2
    asm.fmul_d(2, 20, 19)  # a*r1
    asm.fmsub_d(1, 2, 17, 1)  # -1 + u^2 - a*r1*u
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 20, 15)

    asm.label("_hm_u_nog")
    asm.cbz(21, "_hm_lane_next")
    # Exact analytical negative Hessian coefficients in d25..d31 & d0..d3:
    # d1 = r1*(r1 + w) -> d25
    asm.fadd_d(25, 19, 18)
    asm.fmul_d(25, 19, 25)
    # jw_b = -a*h -> d26; jw_t = -a*u -> d27
    asm.fmul_d(26, 20, 22)
    asm.fneg_d(26, 26)
    asm.fmul_d(27, 20, 17)
    asm.fneg_d(27, 27)
    # bb_c = h^2 + d1*jw_b^2 -> d28
    asm.fmul_d(28, 22, 22)
    asm.fmul_d(0, 26, 26)
    asm.fmadd_d(28, 25, 0, 28)
    # bg_c = d1*jw_b*c -> d29
    asm.fmul_d(29, 25, 26)
    asm.fmul_d(29, 29, 21)
    # ba_c = d1*jw_b*dw_da + c*h*r1 -> d30
    asm.fmul_d(30, 21, 22)
    asm.fmul_d(30, 30, 19)
    asm.fmul_d(0, 25, 26)
    asm.fmadd_d(30, 0, 23, 30)
    # bt_c = h*u + d1*jw_b*jw_t + hu_ar -> d31
    asm.fmadd_d(31, 22, 17, 24)
    asm.fmul_d(0, 25, 26)
    asm.fmadd_d(31, 0, 27, 31)

    asm.ldr(14, SP, 40)  # idx_a
    asm.ldr(15, SP, 48)  # idx_t

    # Beta block rows j=0..K1-1
    asm.movz(12, 0)
    asm.label("_hm_h_bj")
    asm.madd(13, 12, 22, 10)
    asm.ldr_d_reg_lsl3(0, 11, 13)  # xj
    asm.fmul_d(1, 28, 0)  # bb_c * xj
    asm.mov(17, 12)
    asm.label("_hm_h_bl")
    asm.madd(13, 17, 22, 10)
    asm.ldr_d_reg_lsl3(2, 11, 13)
    asm.madd(13, 12, 25, 17)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 1, 2, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.add_imm(17, 17, 1)
    asm.cmp(17, 23)
    asm.b_cond("lo", "_hm_h_bl")

    asm.fmul_d(1, 29, 0)  # bg_c * xj
    asm.movz(17, 0)
    asm.label("_hm_h_bg")
    asm.madd(13, 17, 22, 10)
    asm.ldr_d_reg_lsl3(2, 6, 13)
    asm.add(7, 23, 17)
    asm.madd(13, 12, 25, 7)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 1, 2, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.add_imm(17, 17, 1)
    asm.cmp(17, 24)
    asm.b_cond("lo", "_hm_h_bg")

    asm.madd(13, 12, 25, 14)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 30, 0, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.madd(13, 12, 25, 15)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 31, 0, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_hm_h_bj")

    # Gamma block: gg_c = d1*c^2 -> d28, ga_c = d1*c*dw_da - a*r1 -> d29, gt_c = d1*c*jw_t -> d30
    asm.fmul_d(28, 21, 21)
    asm.fmul_d(28, 25, 28)
    asm.fmul_d(29, 25, 21)
    asm.fmul_d(29, 29, 23)
    asm.fmsub_d(29, 20, 19, 29)
    asm.fmul_d(30, 25, 21)
    asm.fmul_d(30, 30, 27)

    asm.movz(12, 0)
    asm.label("_hm_h_gk")
    asm.madd(13, 12, 22, 10)
    asm.ldr_d_reg_lsl3(0, 6, 13)  # zk
    asm.fmul_d(1, 28, 0)
    asm.add(7, 23, 12)  # K1 + k
    asm.mov(17, 12)
    asm.label("_hm_h_gm")
    asm.madd(13, 17, 22, 10)
    asm.ldr_d_reg_lsl3(2, 6, 13)
    asm.add(9, 23, 17)
    asm.madd(13, 7, 25, 9)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 1, 2, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.add_imm(17, 17, 1)
    asm.cmp(17, 24)
    asm.b_cond("lo", "_hm_h_gm")

    asm.madd(13, 7, 25, 14)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 29, 0, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.madd(13, 7, 25, 15)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmadd_d(3, 30, 0, 3)
    asm.str_d_reg_lsl3(3, 21, 13)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 24)
    asm.b_cond("lo", "_hm_h_gk")

    # (a,a), (a,t), (t,t) scalars
    asm.madd(13, 14, 25, 14)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmul_d(0, 23, 23)
    asm.fmadd_d(3, 25, 0, 3)
    asm.fmsub_d(3, 19, 18, 3)
    asm.str_d_reg_lsl3(3, 21, 13)

    asm.madd(13, 14, 25, 15)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmul_d(0, 23, 27)
    asm.fmadd_d(3, 25, 0, 3)
    asm.fmul_d(1, 21, 19)
    asm.fmadd_d(3, 1, 17, 3)
    asm.str_d_reg_lsl3(3, 21, 13)

    asm.madd(13, 15, 25, 15)
    asm.ldr_d_reg_lsl3(3, 21, 13)
    asm.fmul_d(0, 17, 17)  # u^2
    asm.fadd_d(3, 3, 0)  # + ju_t^2
    asm.fadd_d(3, 3, 0)  # + u^2
    asm.fmul_d(1, 27, 27)
    asm.fmadd_d(3, 25, 1, 3)  # + d1*jw_t^2
    asm.fmul_d(2, 20, 19)
    asm.fmsub_d(3, 2, 17, 3)  # - a*r1*u
    asm.str_d_reg_lsl3(3, 21, 13)

    asm.label("_hm_lane_next")
    asm.add_imm(27, 27, 1)
    asm.cmp_imm(27, 2)
    asm.b_cond("lo", "_hm_lane")

    asm.label("_hm_i_next")
    asm.add_imm(26, 26, 2)
    asm.b("_hm_i_loop")

    asm.label("_hm_i_done")
    # Symmetrize negH if non-NULL
    asm.cbz(21, "_hm_eval_ret")
    asm.movz(12, 0)
    asm.label("_hm_sym_j")
    asm.add_imm(13, 12, 1)
    asm.label("_hm_sym_l")
    asm.cmp(13, 25)
    asm.b_cond("hs", "_hm_sym_j_next")
    asm.madd(14, 12, 25, 13)
    asm.madd(15, 13, 25, 12)
    asm.ldr_d_reg_lsl3(0, 21, 14)
    asm.str_d_reg_lsl3(0, 21, 15)
    asm.add_imm(13, 13, 1)
    asm.b("_hm_sym_l")
    asm.label("_hm_sym_j_next")
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 25)
    asm.b_cond("lo", "_hm_sym_j")

    asm.label("_hm_eval_ret")
    asm.faddp_d(0, 8)
    asm.ldp_q(10, 11, SP, 224)
    asm.ldp_q(8, 9, SP, 192)
    asm.add_imm(SP, SP, 256)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ---- _fit_heckman_mle(x0=psi_out, x1=se_out, x2=max_iter) -> x0=rc, x1=iters, d0=ll ----
    asm.label("_fit_heckman_mle")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 48)
    # [SP+0]=ll, [SP+8]=alpha, [SP+16]=lam_lm, [SP+24]=max_iter, [SP+32]=idx_a, [SP+40]=idx_t

    asm.mov(19, 0)  # psi_out
    asm.mov(20, 1)  # se_out
    asm.str(2, SP, 24)
    asm.ldr(21, WS, WS_K1)
    asm.ldr(22, WS, WS_K2)
    asm.add(9, 21, 22)
    asm.str(9, SP, 32)
    asm.add_imm(10, 9, 1)
    asm.str(10, SP, 40)
    asm.add_imm(23, 9, 2)  # P

    # Warm-start from Heckman 2-Step (compute_se = 0)
    asm.ldr(0, WS, WS_WT_UNIT)
    asm.ldr(1, SP, 24)
    asm.movz(2, 0)
    _ws_addr(asm, 3, WS_TH2)
    _ws_addr(asm, 4, WS_GAMMA1)
    asm.bl("_fit_heckman_2step")
    asm.cbnz(0, "_hml_ret")

    # Copy th2[0..K1-1] -> psi[0..K1-1], gamma1[0..K2-1] -> psi[K1..K1+K2-1]
    asm.mov(0, 19)
    _ws_addr(asm, 1, WS_TH2)
    asm.lsl_imm(2, 21, 3)
    asm.bl("_copy_mem")
    asm.add(0, 19, 21, shift_lsl=3)
    _ws_addr(asm, 1, WS_GAMMA1)
    asm.lsl_imm(2, 22, 3)
    asm.bl("_copy_mem")

    # psi[idx_a] = 0.5 * ln((1 + clip(rho,-0.95,0.95))/(1 - clip)), psi[idx_t] = ln(max(sig, 1e-6))
    _ws_addr(asm, 9, WS_AUX)
    asm.ldr_d(0, 9, 0)  # rho
    asm.ldr_d_lit(1, "c_n095")
    asm.ldr_d_lit(2, "c_095")
    asm.fmax_d(0, 0, 1)
    asm.fmin_d(0, 0, 2)
    asm.ldr_d_lit(3, "c_one")
    asm.fadd_d(1, 3, 0)
    asm.fsub_d(2, 3, 0)
    asm.fdiv_d(0, 1, 2)  # (1+rc)/(1-rc)
    asm.ldr_d(1, 9, 8)  # sig
    asm.ldr_d_lit(2, "c_1e6m")
    asm.fmax_d(1, 1, 2)
    asm.ins_d_from_d0(0, 1, 1)  # v0 = [(1+rc)/(1-rc), max(sig,1e-6)]
    asm.bl("_neon_log_2d")
    asm.ldr_d_lit(2, "c_half")
    asm.fmul_d(3, 0, 2)  # atanh(rc)
    asm.dup_d_elem1(4, 0)  # ln(sig)
    asm.ldr(9, SP, 32)
    asm.str_d_reg_lsl3(3, 19, 9)
    asm.ldr(10, SP, 40)
    asm.str_d_reg_lsl3(4, 19, 10)

    # Damped Newton-Raphson + Levenberg-Marquardt fallback
    asm.movz(24, 1)  # it = 1
    asm.label("_hml_it")
    asm.mov(0, 19)
    _ws_addr(asm, 1, WS_G)
    _ws_addr(asm, 2, WS_H)
    asm.bl("_heckman_mle_eval")
    asm.str_d(0, SP, 0)  # ll

    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_H)
    asm.mul(2, 23, 23)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_STEP)
    _ws_addr(asm, 1, WS_G)
    asm.lsl_imm(2, 23, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_STEP)
    asm.mov(2, 23)
    asm.movz(3, 1)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_hml_lm_start")

    # Check ascent direction dir = dot(grad, step) > 0
    _ws_addr(asm, 9, WS_G)
    _ws_addr(asm, 10, WS_STEP)
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(11, 0)
    asm.label("_hml_dir")
    asm.ldr_d_reg_lsl3(1, 9, 11)
    asm.ldr_d_reg_lsl3(2, 10, 11)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 23)
    asm.b_cond("lo", "_hml_dir")
    _emit_branch_if_nonfinite(asm, 0, 11, "_hml_lm_start")
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_hml_ls_start")

    # LM damping loop
    asm.label("_hml_lm_start")
    asm.ldr_d_lit(0, "c_1e3m")
    asm.str_d(0, SP, 16)
    asm.movz(25, 0)
    asm.label("_hml_lm_loop")
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_H)
    asm.mul(2, 23, 23)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 9, WS_HWORK)
    asm.ldr_d(0, SP, 16)
    asm.movz(10, 0)
    asm.label("_hml_lm_diag")
    asm.madd(11, 10, 23, 10)
    asm.ldr_d_reg_lsl3(1, 9, 11)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_hml_lm_diag")
    _ws_addr(asm, 0, WS_STEP)
    _ws_addr(asm, 1, WS_G)
    asm.lsl_imm(2, 23, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_STEP)
    asm.mov(2, 23)
    asm.movz(3, 1)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_hml_lm_next")
    _ws_addr(asm, 9, WS_G)
    _ws_addr(asm, 10, WS_STEP)
    asm.ldr_d_lit(0, "c_zero")
    asm.movz(11, 0)
    asm.label("_hml_lm_dir")
    asm.ldr_d_reg_lsl3(1, 9, 11)
    asm.ldr_d_reg_lsl3(2, 10, 11)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 23)
    asm.b_cond("lo", "_hml_lm_dir")
    _emit_branch_if_nonfinite(asm, 0, 11, "_hml_lm_next")
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_hml_ls_start")
    asm.label("_hml_lm_next")
    asm.ldr_d(0, SP, 16)
    asm.ldr_d_lit(1, "c_10")
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 16)
    asm.add_imm(25, 25, 1)
    asm.cmp_imm(25, 10)
    asm.b_cond("lo", "_hml_lm_loop")
    asm.b("_hml_fail9")

    # Line search
    asm.label("_hml_ls_start")
    asm.ldr_d_lit(0, "c_one")
    asm.str_d(0, SP, 8)
    asm.movz(25, 0)
    asm.label("_hml_ls")
    asm.ldr_d(0, SP, 8)
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_BTRY)
    asm.movz(11, 0)
    asm.label("_hml_ptry")
    asm.ldr_d_reg_lsl3(1, 19, 11)
    asm.ldr_d_reg_lsl3(2, 9, 11)
    asm.fmadd_d(1, 0, 2, 1)
    asm.str_d_reg_lsl3(1, 10, 11)
    asm.add_imm(11, 11, 1)
    asm.cmp(11, 23)
    asm.b_cond("lo", "_hml_ptry")

    # Guard |athrho| <= 8.0 and |lnsigma| <= 20.0
    asm.ldr(11, SP, 32)
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.fabs_d(1, 1)
    asm.ldr_d_lit(2, "c_8")
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_hml_ls_halve")
    _emit_branch_if_nonfinite(asm, 1, 12, "_hml_ls_halve")
    asm.ldr(11, SP, 40)
    asm.ldr_d_reg_lsl3(1, 10, 11)
    asm.fabs_d(1, 1)
    asm.ldr_d_lit(2, "c_20")
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_hml_ls_halve")
    _emit_branch_if_nonfinite(asm, 1, 12, "_hml_ls_halve")

    _ws_addr(asm, 0, WS_BTRY)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.bl("_heckman_mle_eval")
    _emit_branch_if_nonfinite(asm, 0, 9, "_hml_ls_halve")
    asm.ldr_d(1, SP, 0)
    asm.ldr_d_lit(2, "c_1e12m")
    asm.fsub_d(1, 1, 2)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hml_ls_ok")

    asm.label("_hml_ls_halve")
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.str_d(0, SP, 8)
    asm.add_imm(25, 25, 1)
    asm.cmp_imm(25, 30)
    asm.b_cond("lo", "_hml_ls")
    asm.b("_hml_fail9")

    asm.label("_hml_ls_ok")
    asm.ldr_d(0, SP, 8)
    asm.ldr_d_lit(5, "c_zero")  # max_step
    asm.ldr_d_lit(6, "c_zero")  # max_p
    asm.ldr_d_lit(7, "c_zero")  # max_g
    _ws_addr(asm, 9, WS_STEP)
    _ws_addr(asm, 10, WS_BTRY)
    _ws_addr(asm, 11, WS_G)
    asm.movz(12, 0)
    asm.label("_hml_upd")
    asm.ldr_d_reg_lsl3(1, 9, 12)
    asm.fmul_d(1, 1, 0)
    asm.fabs_d(1, 1)
    asm.fmax_d(5, 5, 1)
    asm.ldr_d_reg_lsl3(2, 10, 12)
    asm.str_d_reg_lsl3(2, 19, 12)
    asm.fabs_d(2, 2)
    asm.fmax_d(6, 6, 2)
    asm.ldr_d_reg_lsl3(3, 11, 12)
    asm.fabs_d(3, 3)
    asm.fmax_d(7, 7, 3)
    asm.add_imm(12, 12, 1)
    asm.cmp(12, 23)
    asm.b_cond("lo", "_hml_upd")

    _emit_branch_if_nonfinite(asm, 6, 9, "_hml_fail9")
    asm.ldr_d_lit(1, "c_1e4")
    asm.fcmp_d(6, 1)
    asm.b_cond("gt", "_hml_fail9")
    _emit_branch_if_nonfinite(asm, 5, 9, "_hml_fail9")
    _emit_branch_if_nonfinite(asm, 7, 9, "_hml_fail9")
    asm.ldr_d_lit(1, "c_1e12m")
    asm.fcmp_d(5, 1)
    asm.b_cond("ge", "_hml_next_it")
    asm.ldr_d_lit(1, "c_1e9m")
    asm.fcmp_d(7, 1)
    asm.b_cond("mi", "_hml_conv")

    asm.label("_hml_next_it")
    asm.ldr(9, SP, 24)
    asm.cmp(24, 9)
    asm.b_cond("hs", "_hml_fail10")
    asm.add_imm(24, 24, 1)
    asm.b("_hml_it")

    asm.label("_hml_conv")
    asm.mov(0, 19)
    _ws_addr(asm, 1, WS_G)
    _ws_addr(asm, 2, WS_H)
    asm.bl("_heckman_mle_eval")
    asm.str_d(0, SP, 0)

    # Verify negH is symmetric positive definite via Cholesky before inverting -> WS_V -> se_out
    _ws_addr(asm, 0, WS_HWORK)
    _ws_addr(asm, 1, WS_H)
    asm.mul(2, 23, 23)
    asm.lsl_imm(2, 2, 3)
    asm.bl("_copy_mem")
    _ws_addr(asm, 0, WS_HWORK)
    asm.mov(1, 23)
    asm.bl("_is_spd")
    asm.cbnz(0, "_hml_fail9")

    _ws_addr(asm, 0, WS_V)
    asm.mul(1, 23, 23)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")
    _ws_addr(asm, 9, WS_V)
    asm.ldr_d_lit(0, "c_one")
    asm.movz(10, 0)
    asm.label("_hml_eye")
    asm.madd(11, 10, 23, 10)
    asm.str_d_reg_lsl3(0, 9, 11)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_hml_eye")
    _ws_addr(asm, 0, WS_H)
    _ws_addr(asm, 1, WS_V)
    asm.mov(2, 23)
    asm.mov(3, 23)
    asm.bl("_lin_solve")
    asm.cbnz(0, "_hml_fail9")

    _ws_addr(asm, 9, WS_V)
    asm.movz(10, 0)
    asm.label("_hml_se")
    asm.madd(11, 10, 23, 10)
    asm.ldr_d_reg_lsl3(0, 9, 11)
    _emit_branch_if_nonfinite(asm, 0, 12, "_hml_fail9")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_hml_fail9")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 20, 10)
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 23)
    asm.b_cond("lo", "_hml_se")

    asm.ldr_d(0, SP, 0)
    asm.mov(1, 24)
    asm.movz(0, 0)
    asm.b("_hml_ret")
    asm.label("_hml_fail9")
    asm.movz(0, 9)
    asm.b("_hml_ret")
    asm.label("_hml_fail10")
    asm.movz(0, 10)

    asm.label("_hml_ret")
    asm.add_imm(SP, SP, 48)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ==============================================================================
# PART E: ENTRY POINT (_start), VALIDATION, WORKSPACE SETUP, MODE 0..7 DISPATCH
# ==============================================================================


def _emit_copy_pad_cols(asm: Arm64Asm) -> None:
    """Copy `ncols` columns of length `N` from `src` into `dst` with stride `N_pad` (zero padded).

    Args: x0=dst, x1=src, x2=N, x3=N_pad, x4=ncols. Preserves x19..x28.
    """
    asm.label("_copy_pad_cols")
    asm.movz(9, 0)  # j = 0
    asm.label("_cpc_j")
    asm.cmp(9, 4)
    asm.b_cond("hs", "_cpc_done")
    asm.mul(10, 9, 3)
    asm.add(10, 0, 10, shift_lsl=3)  # dst_j
    asm.mul(11, 9, 2)
    asm.add(11, 1, 11, shift_lsl=3)  # src_j
    asm.movz(12, 0)
    asm.label("_cpc_i")
    asm.cmp(12, 2)
    asm.b_cond("hs", "_cpc_next")
    asm.ldr(13, 11, 0)
    asm.str(13, 10, 0)
    asm.add_imm(11, 11, 8)
    asm.add_imm(10, 10, 8)
    asm.add_imm(12, 12, 1)
    asm.b("_cpc_i")
    asm.label("_cpc_next")
    asm.add_imm(9, 9, 1)
    asm.b("_cpc_j")
    asm.label("_cpc_done")
    asm.ret()


def _emit_start(asm: Arm64Asm) -> None:
    asm.label("_start")
    # LC_MAIN entry: x0 = argc, x1 = argv
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr(19, 1, 8)  # x19 = argv[1] (in_path)
    asm.ldr(20, 1, 16)  # x20 = argv[2] (out_path)

    # Open + lseek + mmap RO input file (min_size = 64)
    asm.mov(0, 19)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # x21 = in_map
    asm.mov(22, 1)  # x22 = file_size

    # Validate magic & header bounds (overflow-checked before any payload access!)
    asm.ldr(9, 21, 0)
    asm.mov_imm64(10, MAGIC_IN)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_bad_hdr")

    asm.ldr(23, 21, 8)  # mode
    asm.ldr(24, 21, 16)  # N
    asm.ldr(25, 21, 24)  # K1
    asm.ldr(26, 21, 32)  # K2
    asm.ldr(27, 21, 40)  # flags
    # n_reps = [21, 48], seed = [21, 56]

    asm.cmp_imm(23, 7)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbz(24, "_bad_hdr")
    asm.mov_imm64(9, MAX_N)
    asm.cmp(24, 9)
    asm.b_cond("hi", "_bad_hdr")

    # K1 check (1..24 for mode != 7)
    asm.cmp_imm(23, 7)
    asm.b_cond("eq", "_chk_dims_m7")
    asm.cbz(25, "_bad_hdr")
    asm.cmp_imm(25, MAX_K)
    asm.b_cond("hi", "_bad_hdr")

    # Mode-specific bounds & expected_bytes -> x13; n_out_f64 -> x14
    asm.ldr(11, 21, 48)  # n_reps
    asm.cmp_imm(23, 3)
    asm.b_cond("lo", "_val_m012")
    asm.cmp_imm(23, 4)
    asm.b_cond("ls", "_val_m34")
    asm.cmp_imm(23, 5)
    asm.b_cond("eq", "_val_m5")
    # Mode 6: K2 == 0, flags <= 2, 1 <= n_reps <= MAX_SPECS
    asm.cbnz(26, "_bad_hdr")
    asm.cmp_imm(27, 2)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbz(11, "_bad_hdr")
    asm.mov_imm64(9, MAX_SPECS)
    asm.cmp(11, 9)
    asm.b_cond("hi", "_bad_hdr")
    asm.add_imm(9, 25, 1)  # 1 + K1
    asm.mul(13, 24, 9)
    asm.add(13, 13, 11)  # + n_specs masks
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, 64)
    asm.lsl_imm(14, 11, 2)  # 4 * n_specs
    asm.b("_chk_fsize")

    asm.label("_val_m012")
    asm.cbnz(26, "_bad_hdr")
    asm.add_imm(9, 25, 1)
    asm.mul(13, 24, 9)
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, 64)
    asm.movz(14, 3)
    asm.mul(14, 14, 25)
    asm.cmp_imm(23, 2)
    asm.b_cond("ne", "_chk_maxit")
    asm.add_imm(14, 14, 4)
    asm.b("_chk_maxit")

    asm.label("_val_m34")
    asm.cbz(26, "_bad_hdr")
    asm.cmp_imm(26, MAX_K)
    asm.b_cond("hi", "_bad_hdr")
    asm.add(9, 25, 26)
    asm.add_imm(9, 9, 2)  # 2 + K1 + K2
    asm.mul(13, 24, 9)
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, 64)
    asm.cmp_imm(23, 3)
    asm.b_cond("ne", "_val_m4_out")
    # Mode 3: 2*(K1+1) + 2*K2 + 3 = 2*(K1+K2) + 5
    asm.add(14, 25, 26)
    asm.lsl_imm(14, 14, 1)
    asm.add_imm(14, 14, 5)
    asm.b("_chk_maxit")
    asm.label("_val_m4_out")
    # Mode 4: 2*(K1+K2+2) + 3 = 2*(K1+K2) + 7
    asm.add(14, 25, 26)
    asm.lsl_imm(14, 14, 1)
    asm.add_imm(14, 14, 7)

    asm.label("_chk_maxit")
    asm.cbz(11, "_chk_fsize")
    asm.cmp_imm(11, 500)
    asm.b_cond("hi", "_bad_hdr")
    asm.b("_chk_fsize")

    asm.label("_val_m5")
    asm.cmp_imm(27, 3)
    asm.b_cond("hi", "_bad_hdr")
    asm.cbz(11, "_bad_hdr")
    asm.mov_imm64(9, MAX_BOOT)
    asm.cmp(11, 9)
    asm.b_cond("hi", "_bad_hdr")
    asm.cmp_imm(27, 3)
    asm.b_cond("eq", "_val_m5_h")
    asm.cbnz(26, "_bad_hdr")
    asm.add_imm(9, 25, 1)
    asm.mul(13, 24, 9)
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, 64)
    asm.b("_val_m5_out")
    asm.label("_val_m5_h")
    asm.cbz(26, "_bad_hdr")
    asm.cmp_imm(26, MAX_K)
    asm.b_cond("hi", "_bad_hdr")
    asm.add(9, 25, 26)
    asm.add_imm(9, 9, 2)
    asm.mul(13, 24, 9)
    asm.lsl_imm(13, 13, 3)
    asm.add_imm(13, 13, 64)
    asm.label("_val_m5_out")
    # pout = (flags <= 1) ? K1 : (K1 + 1); n_out = (2 + n_reps) * pout
    asm.mov(9, 25)
    asm.cmp_imm(27, 1)
    asm.b_cond("ls", "_val_m5_p")
    asm.add_imm(9, 9, 1)
    asm.label("_val_m5_p")
    asm.add_imm(10, 11, 2)
    asm.mul(14, 10, 9)
    asm.b("_chk_fsize")

    asm.label("_chk_dims_m7")
    asm.cbnz(25, "_bad_hdr")
    asm.cbnz(26, "_bad_hdr")
    asm.lsl_imm(13, 24, 3)
    asm.add_imm(13, 13, 64)
    asm.movz(14, 6)
    asm.mul(14, 14, 24)

    asm.label("_chk_fsize")
    asm.cmp(22, 13)
    asm.b_cond("hs", "_fsize_ok")
    asm.label("_bad_hdr")
    emit_exit(asm, 3)

    # Validate finite payload values + binary/non-negative domain constraints (exit 8)
    asm.label("_fsize_ok")
    asm.add_imm(9, 21, 64)  # payload ptr
    # Count float elements to check -> x10
    asm.cmp_imm(23, 7)
    asm.b_cond("eq", "_vf_m7")
    asm.cmp_imm(23, 3)
    asm.b_cond("eq", "_vf_h")
    asm.cmp_imm(23, 4)
    asm.b_cond("eq", "_vf_h")
    asm.cmp_imm(23, 5)
    asm.b_cond("ne", "_vf_s")
    asm.cmp_imm(27, 3)
    asm.b_cond("eq", "_vf_h")
    asm.label("_vf_s")
    asm.add_imm(10, 25, 1)
    asm.mul(10, 24, 10)
    asm.b("_vf_loop")
    asm.label("_vf_h")
    asm.add(10, 25, 26)
    asm.add_imm(10, 10, 2)
    asm.mul(10, 24, 10)
    asm.b("_vf_loop")
    asm.label("_vf_m7")
    asm.mov(10, 24)

    asm.label("_vf_loop")
    asm.ldr_d_post(0, 9, 8)
    _emit_branch_if_nonfinite(asm, 0, 11, "_bad_val")
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_vf_loop")

    # Domain check on first N values (binary {0,1} for logit/probit/heckman; >=0 for tobit)
    asm.cmp_imm(23, 7)
    asm.b_cond("eq", "_dom_ok")
    asm.mov(11, 23)  # effective model type
    asm.cmp_imm(23, 5)
    asm.b_cond("eq", "_dom_sub")
    asm.cmp_imm(23, 6)
    asm.b_cond("ne", "_dom_chk")
    asm.label("_dom_sub")
    asm.mov(11, 27)
    asm.label("_dom_chk")
    asm.add_imm(9, 21, 64)
    asm.mov(10, 24)
    asm.ldr_d_lit(1, "c_zero")
    asm.ldr_d_lit(2, "c_one")
    asm.cmp_imm(11, 2)
    asm.b_cond("eq", "_dom_tob")
    # Binary {0.0, 1.0}
    asm.label("_dom_bin")
    asm.ldr_d_post(0, 9, 8)
    asm.fcmp_d(0, 1)
    asm.b_cond("eq", "_dom_bin_ok")
    asm.fcmp_d(0, 2)
    asm.b_cond("ne", "_bad_val")
    asm.label("_dom_bin_ok")
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_dom_bin")
    asm.b("_dom_ok")

    asm.label("_dom_tob")
    asm.ldr_d_post(0, 9, 8)
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_bad_val")
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_dom_tob")
    asm.b("_dom_ok")

    asm.label("_bad_val")
    emit_exit(asm, 8)

    # Allocate ONE anonymous RW arena via SYS_mmap (overflow-checked + carry check -> exit 6):
    # Static WS_STATIC_SIZE + dynamic N_pad buffers + out_bytes!
    asm.label("_dom_ok")
    # For Mode 6, validate every covariate mask: must be non-zero and < (1 << K1)
    asm.cmp_imm(23, 6)
    asm.b_cond("ne", "_masks_ok")
    asm.add_imm(9, 21, 64)
    asm.add_imm(10, 25, 1)
    asm.mul(10, 24, 10)
    asm.add(9, 9, 10, shift_lsl=3)  # masks ptr
    asm.ldr(10, 21, 48)  # n_specs
    asm.label("_val_masks_loop")
    asm.ldr(11, 9, 0)
    asm.cbz(11, "_bad_hdr")
    asm.lsrv(12, 11, 25)  # mask >> K1 must be 0
    asm.cbnz(12, "_bad_hdr")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_val_masks_loop")

    asm.label("_masks_ok")
    asm.add_imm(15, 24, 1)
    asm.lsr_imm(15, 15, 1)
    asm.lsl_imm(15, 15, 1)  # x15 = N_pad = (N + 1) & ~1
    # Total N_pad columns needed:
    # 1(s) + 1(y) + K1(X) + K2(Z) + 7(wt_unit,wt_buf,eta,r,h,lam,del) + (K1+1)(W_mat) = 10 + 2*K1 + K2
    # Bounds guaranteed above: N_pad <= 1_000_000, K1 <= 24, K2 <= 24 -> max total < 710 MiB.
    # Enforce explicit 2 GiB cap against any arithmetic wraparound before SYS_mmap.
    asm.lsl_imm(9, 25, 1)
    asm.add(9, 9, 26)
    asm.add_imm(9, 9, 10)
    asm.mul(9, 9, 15)
    asm.lsl_imm(9, 9, 3)  # dynamic vector bytes
    asm.lsl_imm(10, 14, 3)
    asm.add_imm(10, 10, 64)  # x10 = out_bytes
    asm.mov_imm64(11, WS_STATIC_SIZE)
    asm.add(11, 11, 9)
    asm.add(11, 11, 10)  # total mmap size
    asm.mov_imm64(12, 0x80000000)
    asm.cmp(11, 12)
    asm.b_cond("hi", "_bad_hdr")
    # Save x10(out_bytes), x14(n_out_f64), x15(N_pad) on stack across mmap syscall
    asm.stp_pre(10, 14, SP, -16)
    asm.stp_pre(15, 19, SP, -16)
    emit_mmap_anon(asm, 11, WS, err_code=6)
    asm.ldp_post(15, 19, SP, 16)
    asm.ldp_post(10, 14, SP, 16)

    # Populate WS metadata
    asm.str(21, WS, WS_IN_MAP)
    asm.str(22, WS, WS_FILE_SIZE)
    asm.str(23, WS, WS_MODE)
    asm.str(24, WS, WS_N)
    asm.str(25, WS, WS_K1)
    asm.str(26, WS, WS_K2)
    asm.str(27, WS, WS_FLAGS)
    asm.ldr(9, 21, 48)
    asm.str(9, WS, WS_NREPS)
    asm.ldr(11, 21, 56)
    asm.str(11, WS, WS_SEED)
    asm.str(15, WS, WS_NPAD)
    asm.str(10, WS, WS_OUT_BYTES)
    asm.str(14, WS, WS_NOUT_F64)
    asm.str(20, WS, WS_OUT_PATH)

    # max_iter = (mode <= 4 && n_reps != 0) ? n_reps : 100
    asm.movz(12, 100)
    asm.cmp_imm(23, 4)
    asm.b_cond("hi", "_mi_store")
    asm.cbz(9, "_mi_store")
    asm.mov(12, 9)
    asm.label("_mi_store")
    asm.str(12, WS, WS_MAXITER)

    # Carve dynamic pointers starting at WS + WS_STATIC_SIZE
    _ws_addr(asm, 9, WS_STATIC_SIZE)
    asm.lsl_imm(10, 15, 3)  # col_bytes = N_pad * 8

    for off_slot in (WS_S_PAD, WS_Y_PAD, WS_WT_UNIT, WS_WT_BUF, WS_ETA, WS_RVEC, WS_HVEC, WS_LAM_BUF, WS_DEL_BUF):
        asm.str(9, WS, off_slot)
        asm.add(9, 9, 10)
    asm.str(9, WS, WS_X_PAD)
    asm.mul(11, 25, 10)
    asm.add(9, 9, 11)
    asm.str(9, WS, WS_Z_PAD)
    asm.mul(11, 26, 10)
    asm.add(9, 9, 11)
    asm.str(9, WS, WS_W_MAT)
    asm.add_imm(11, 25, 1)
    asm.mul(11, 11, 10)
    asm.add(9, 9, 11)
    asm.str(9, WS, WS_OUT_BUF)

    # Initialize wt_unit[0..N-1] = 1.0 (wt_unit[N] stays 0.0 from zero-filled mmap!)
    asm.ldr(9, WS, WS_WT_UNIT)
    asm.ldr_d_lit(0, "c_one")
    asm.mov(10, 24)
    asm.label("_init_wt")
    asm.str_d_post(0, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_init_wt")

    # Copy & pad payload columns into WS buffers BEFORE compute timer starts!
    asm.add_imm(19, 21, 64)  # payload ptr
    asm.cmp_imm(23, 7)
    asm.b_cond("eq", "_pad_m7")
    asm.cmp_imm(23, 3)
    asm.b_cond("eq", "_pad_heck")
    asm.cmp_imm(23, 4)
    asm.b_cond("eq", "_pad_heck")
    asm.cmp_imm(23, 5)
    asm.b_cond("ne", "_pad_single")
    asm.cmp_imm(27, 3)
    asm.b_cond("eq", "_pad_heck")

    asm.label("_pad_single")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.movz(4, 1)
    asm.bl("_copy_pad_cols")
    asm.ldr(0, WS, WS_X_PAD)
    asm.add(1, 19, 24, shift_lsl=3)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.mov(4, 25)
    asm.bl("_copy_pad_cols")
    asm.b("_timer_start")

    asm.label("_pad_heck")
    asm.ldr(0, WS, WS_S_PAD)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.movz(4, 1)
    asm.bl("_copy_pad_cols")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.add(1, 19, 24, shift_lsl=3)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.movz(4, 1)
    asm.bl("_copy_pad_cols")
    asm.ldr(0, WS, WS_X_PAD)
    asm.lsl_imm(9, 24, 1)
    asm.add(1, 19, 9, shift_lsl=3)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.mov(4, 25)
    asm.bl("_copy_pad_cols")
    asm.ldr(0, WS, WS_Z_PAD)
    asm.add_imm(9, 25, 2)
    asm.mul(9, 9, 24)
    asm.add(1, 19, 9, shift_lsl=3)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.mov(4, 26)
    asm.bl("_copy_pad_cols")
    asm.b("_timer_start")

    asm.label("_pad_m7")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.mov(1, 19)
    asm.mov(2, 24)
    asm.mov(3, 15)
    asm.movz(4, 1)
    asm.bl("_copy_pad_cols")

    # ---- START COMPUTE-ONLY HARDWARE TIMER ----
    asm.label("_timer_start")
    asm.mrs_cntfrq(9)
    asm.str(9, WS, WS_CNTFRQ)
    asm.mrs_cntvct(9)
    asm.str(9, WS, WS_T0)

    asm.ldr_d_lit(0, "c_zero")
    asm.str_d(0, WS, WS_LL_TMP)
    asm.movz(9, 0)
    asm.str(9, WS, WS_ITERS_TMP)

    # Dispatch mode 0..7
    asm.ldr(23, WS, WS_MODE)
    asm.cbz(23, "_run_m0")
    asm.cmp_imm(23, 1)
    asm.b_cond("eq", "_run_m1")
    asm.cmp_imm(23, 2)
    asm.b_cond("eq", "_run_m2")
    asm.cmp_imm(23, 3)
    asm.b_cond("eq", "_run_m3")
    asm.cmp_imm(23, 4)
    asm.b_cond("eq", "_run_m4")
    asm.cmp_imm(23, 5)
    asm.b_cond("eq", "_run_m5")
    asm.cmp_imm(23, 6)
    asm.b_cond("eq", "_run_m6")
    asm.b("_run_m7")

    # ---- Mode 0: Logit MLE ----
    asm.label("_run_m0")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_X_PAD)
    asm.ldr(2, WS, WS_WT_UNIT)
    asm.ldr(3, WS, WS_NPAD)
    asm.ldr(4, WS, WS_K1)
    asm.ldr(5, WS, WS_MAXITER)
    asm.ldr(6, WS, WS_OUT_BUF)
    asm.add_imm(6, 6, 64)  # out_f
    _ws_addr(asm, 7, WS_V)
    asm.bl("_fit_logit")
    asm.cbnz(0, "_fail_rc")
    asm.str_d(0, WS, WS_LL_TMP)
    asm.str(1, WS, WS_ITERS_TMP)
    asm.b("_copy_se_ame_01")

    # ---- Mode 1: Probit MLE ----
    asm.label("_run_m1")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_X_PAD)
    asm.ldr(2, WS, WS_WT_UNIT)
    asm.ldr(3, WS, WS_NPAD)
    asm.ldr(4, WS, WS_K1)
    asm.ldr(5, WS, WS_MAXITER)
    asm.ldr(6, WS, WS_OUT_BUF)
    asm.add_imm(6, 6, 64)
    _ws_addr(asm, 7, WS_V)
    asm.bl("_fit_probit")
    asm.cbnz(0, "_fail_rc")
    asm.str_d(0, WS, WS_LL_TMP)
    asm.str(1, WS, WS_ITERS_TMP)

    asm.label("_copy_se_ame_01")
    asm.ldr(9, WS, WS_OUT_BUF)
    asm.add_imm(9, 9, 64)
    asm.ldr(10, WS, WS_K1)
    _ws_addr(asm, 11, WS_V)
    _ws_addr(asm, 12, WS_EST)
    asm.movz(13, 0)
    asm.label("_cp01_loop")
    asm.madd(14, 13, 10, 13)
    asm.ldr_d_reg_lsl3(0, 11, 14)
    _emit_branch_if_nonfinite(asm, 0, 15, "_fail_9")
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_fail_9")
    asm.fsqrt_d(0, 0)
    asm.add(14, 10, 13)
    asm.str_d_reg_lsl3(0, 9, 14)  # se
    asm.ldr_d_reg_lsl3(2, 12, 13)
    asm.add(14, 14, 10)
    asm.str_d_reg_lsl3(2, 9, 14)  # ame
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 10)
    asm.b_cond("lo", "_cp01_loop")
    asm.b("_finish_ok")

    # ---- Mode 2: Tobit MLE ----
    asm.label("_run_m2")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_X_PAD)
    asm.ldr(2, WS, WS_WT_UNIT)
    asm.ldr(3, WS, WS_NPAD)
    asm.ldr(4, WS, WS_K1)
    asm.ldr(5, WS, WS_MAXITER)
    asm.ldr(6, WS, WS_OUT_BUF)
    asm.add_imm(6, 6, 64)
    asm.movz(7, 1)  # compute_se = 1
    asm.bl("_fit_tobit")
    asm.cbnz(0, "_fail_rc")
    asm.str_d(0, WS, WS_LL_TMP)
    asm.str(1, WS, WS_ITERS_TMP)
    # Copy se_beta (WS_BTRY) -> out_f[K1..2K1-1], ame (WS_EST) -> out_f[2K1..3K1-1], aux[0..3] -> out_f[3K1..3K1+3]
    asm.ldr(19, WS, WS_OUT_BUF)
    asm.add_imm(19, 19, 64)
    asm.ldr(20, WS, WS_K1)
    asm.add(0, 19, 20, shift_lsl=3)
    _ws_addr(asm, 1, WS_BTRY)
    asm.lsl_imm(2, 20, 3)
    asm.bl("_copy_mem")
    asm.lsl_imm(11, 20, 1)
    asm.add(0, 19, 11, shift_lsl=3)
    _ws_addr(asm, 1, WS_EST)
    asm.lsl_imm(2, 20, 3)
    asm.bl("_copy_mem")
    asm.movz(11, 3)
    asm.mul(11, 11, 20)
    asm.add(0, 19, 11, shift_lsl=3)
    _ws_addr(asm, 1, WS_AUX)
    asm.movz(2, 32)
    asm.bl("_copy_mem")
    asm.b("_finish_ok")

    # ---- Mode 3: Heckman 2-Step ----
    asm.label("_run_m3")
    asm.ldr(19, WS, WS_OUT_BUF)
    asm.add_imm(19, 19, 64)  # out_f
    asm.ldr(24, WS, WS_K1)
    asm.ldr(25, WS, WS_K2)
    asm.add_imm(26, 24, 1)  # M2 = K1 + 1

    asm.ldr(0, WS, WS_WT_UNIT)
    asm.ldr(1, WS, WS_MAXITER)
    asm.movz(2, 1)  # compute_se = 1
    asm.mov(3, 19)  # th2_out -> out_f[0..M2-1]
    asm.lsl_imm(9, 26, 1)
    asm.add(4, 19, 9, shift_lsl=3)  # gamma_out -> out_f[2*M2 .. 2*M2+K2-1]
    asm.bl("_fit_heckman_2step")
    asm.cbnz(0, "_fail_rc")
    asm.str(1, WS, WS_ITERS_TMP)
    # Copy se_th2 (WS_BTRY) -> out_f[M2..2M2-1]
    asm.add(0, 19, 26, shift_lsl=3)
    _ws_addr(asm, 1, WS_BTRY)
    asm.lsl_imm(2, 26, 3)
    asm.bl("_copy_mem")
    # Copy se_gamma (WS_EST) -> out_f[2M2+K2..2M2+2K2-1]
    asm.lsl_imm(27, 26, 1)
    asm.add(27, 27, 25)
    asm.add(0, 19, 27, shift_lsl=3)
    _ws_addr(asm, 1, WS_EST)
    asm.lsl_imm(2, 25, 3)
    asm.bl("_copy_mem")
    # Copy rho, sigma, lambda (WS_AUX) -> out_f[2M2+2K2..+2]
    asm.add(27, 27, 25)
    asm.add(0, 19, 27, shift_lsl=3)
    _ws_addr(asm, 1, WS_AUX)
    asm.movz(2, 24)
    asm.bl("_copy_mem")
    asm.b("_finish_ok")

    # ---- Mode 4: Heckman Full MLE ----
    asm.label("_run_m4")
    asm.ldr(19, WS, WS_OUT_BUF)
    asm.add_imm(19, 19, 64)
    asm.ldr(24, WS, WS_K1)
    asm.ldr(25, WS, WS_K2)
    asm.add(26, 24, 25)
    asm.add_imm(26, 26, 2)  # P = K1 + K2 + 2
    asm.mov(0, 19)
    asm.add(1, 19, 26, shift_lsl=3)
    asm.ldr(2, WS, WS_MAXITER)
    asm.bl("_fit_heckman_mle")
    asm.cbnz(0, "_fail_rc")
    asm.str_d(0, WS, WS_LL_TMP)
    asm.str(1, WS, WS_ITERS_TMP)
    # Compute rho = tanh(athrho) = (e^{2a}-1)/(e^{2a}+1), sigma = exp(lnsigma), lambda = rho*sigma
    asm.add(9, 24, 25)  # idx_a
    asm.ldr_d_reg_lsl3(0, 19, 9)
    asm.fadd_d(0, 0, 0)  # 2*athrho
    asm.add_imm(10, 9, 1)
    asm.ldr_d_reg_lsl3(1, 19, 10)  # lnsigma
    asm.ins_d_from_d0(0, 1, 1)  # v0 = [2*athrho, lnsigma]
    asm.bl("_neon_exp_2d")
    asm.ldr_d_lit(2, "c_one")
    asm.fsub_d(3, 0, 2)
    asm.fadd_d(4, 0, 2)
    asm.fdiv_d(3, 3, 4)  # rho = tanh(athrho)
    asm.dup_d_elem1(4, 0)  # sigma = exp(lnsigma)
    asm.fmul_d(5, 3, 4)  # lambda = rho*sigma
    asm.lsl_imm(11, 26, 1)
    asm.add(11, 19, 11, shift_lsl=3)
    asm.str_d(3, 11, 0)
    asm.str_d(4, 11, 8)
    asm.str_d(5, 11, 16)
    asm.b("_finish_ok")

    # ---- Mode 5: Deterministic Pairs Bootstrap ----
    asm.label("_run_m5")
    asm.ldr(9, WS, WS_SEED)
    asm.cbnz(9, "_m5_seed_ok")
    asm.mov_imm64(9, 20261224)
    asm.label("_m5_seed_ok")
    asm.str(9, WS, WS_RNG_STATE)

    asm.ldr(24, WS, WS_K1)
    asm.ldr(27, WS, WS_FLAGS)
    asm.mov(25, 24)  # pout = K1 (flags<=1) else K1+1
    asm.cmp_imm(27, 1)
    asm.b_cond("ls", "_m5_pout_ok")
    asm.add_imm(25, 25, 1)
    asm.label("_m5_pout_ok")

    _ws_addr(asm, 0, WS_BSUM)
    asm.lsl_imm(1, 25, 3)
    asm.bl("_zero_mem")
    _ws_addr(asm, 0, WS_BSUM2)
    asm.lsl_imm(1, 25, 3)
    asm.bl("_zero_mem")

    asm.movz(19, 0)  # b = 0
    asm.movz(20, 0)  # ok = 0
    asm.ldr(21, WS, WS_NREPS)
    asm.ldr(22, WS, WS_OUT_BUF)
    asm.add_imm(22, 22, 64)
    asm.lsl_imm(9, 25, 1)
    asm.add(22, 22, 9, shift_lsl=3)  # x22 = draws ptr

    asm.label("_m5_loop")
    asm.cmp(19, 21)
    asm.b_cond("hs", "_m5_done")

    # Generate splitmix64 integer multiplicity weights in wt_buf[0..N_pad-1]
    asm.ldr(0, WS, WS_WT_BUF)
    asm.ldr(1, WS, WS_NPAD)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_mem")

    asm.ldr(23, WS, WS_N)
    asm.ldr(26, WS, WS_WT_BUF)
    asm.mov(14, 23)  # i = N down to 1
    asm.label("_m5_rng")
    asm.add_imm(0, WS, WS_RNG_STATE)
    asm.bl("_splitmix64")
    asm.udiv(9, 0, 23)
    asm.msub(9, 9, 23, 0)  # idx = r % N
    asm.ldr_d_reg_lsl3(0, 26, 9)
    asm.ldr_d_lit(1, "c_one")
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 26, 9)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_m5_rng")

    # Fit subtype 0/1/2/3 into WS_TH2
    asm.cmp_imm(27, 0)
    asm.b_cond("eq", "_m5_s0")
    asm.cmp_imm(27, 1)
    asm.b_cond("eq", "_m5_s1")
    asm.cmp_imm(27, 2)
    asm.b_cond("eq", "_m5_s2")
    # Subtype 3: Heckman 2-Step
    asm.ldr(0, WS, WS_WT_BUF)
    asm.movz(1, 60)
    asm.movz(2, 0)
    _ws_addr(asm, 3, WS_TH2)
    _ws_addr(asm, 4, WS_GAMMA1)
    asm.bl("_fit_heckman_2step")
    asm.b("_m5_after_fit")

    asm.label("_m5_s0")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_X_PAD)
    asm.ldr(2, WS, WS_WT_BUF)
    asm.ldr(3, WS, WS_NPAD)
    asm.mov(4, 24)
    asm.movz(5, 60)
    _ws_addr(asm, 6, WS_TH2)
    asm.movz(7, 0)
    asm.bl("_fit_logit")
    asm.b("_m5_after_fit")

    asm.label("_m5_s1")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_X_PAD)
    asm.ldr(2, WS, WS_WT_BUF)
    asm.ldr(3, WS, WS_NPAD)
    asm.mov(4, 24)
    asm.movz(5, 60)
    _ws_addr(asm, 6, WS_TH2)
    asm.movz(7, 0)
    asm.bl("_fit_probit")
    asm.b("_m5_after_fit")

    asm.label("_m5_s2")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_X_PAD)
    asm.ldr(2, WS, WS_WT_BUF)
    asm.ldr(3, WS, WS_NPAD)
    asm.mov(4, 24)
    asm.movz(5, 60)
    _ws_addr(asm, 6, WS_TH2)
    asm.movz(7, 0)
    asm.bl("_fit_tobit")
    asm.cbnz(0, "_m5_after_fit")
    # est[K1] = sigma (from WS_AUX[0])
    _ws_addr(asm, 9, WS_AUX)
    asm.ldr_d(1, 9, 0)
    _ws_addr(asm, 10, WS_TH2)
    asm.str_d_reg_lsl3(1, 10, 24)

    asm.label("_m5_after_fit")
    asm.mul(9, 19, 25)
    asm.add(9, 22, 9, shift_lsl=3)  # draws[b]
    asm.cbnz(0, "_m5_draw_nan")
    _ws_addr(asm, 10, WS_TH2)
    _ws_addr(asm, 11, WS_BSUM)
    _ws_addr(asm, 12, WS_BSUM2)
    asm.movz(13, 0)
    asm.label("_m5_acc")
    asm.ldr_d_reg_lsl3(0, 10, 13)
    asm.str_d_reg_lsl3(0, 9, 13)
    asm.ldr_d_reg_lsl3(1, 11, 13)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 11, 13)
    asm.ldr_d_reg_lsl3(2, 12, 13)
    asm.fmadd_d(2, 0, 0, 2)
    asm.str_d_reg_lsl3(2, 12, 13)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 25)
    asm.b_cond("lo", "_m5_acc")
    asm.add_imm(20, 20, 1)
    asm.b("_m5_next")

    asm.label("_m5_draw_nan")
    asm.ldr_d_lit(0, "c_nan")
    asm.movz(13, 0)
    asm.label("_m5_nan_loop")
    asm.str_d_reg_lsl3(0, 9, 13)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 25)
    asm.b_cond("lo", "_m5_nan_loop")

    asm.label("_m5_next")
    asm.add_imm(19, 19, 1)
    asm.b("_m5_loop")

    asm.label("_m5_done")
    asm.str(20, WS, WS_ITERS_TMP)
    asm.cmp_imm(20, 2)
    asm.b_cond("lo", "_fail_9")
    asm.scvtf_d_x(5, 20)  # fn
    asm.ldr_d_lit(6, "c_one")
    asm.fsub_d(6, 5, 6)  # fn - 1
    asm.ldr_d_lit(7, "c_zero")
    asm.ldr(9, WS, WS_OUT_BUF)
    asm.add_imm(9, 9, 64)
    _ws_addr(asm, 11, WS_BSUM)
    _ws_addr(asm, 12, WS_BSUM2)
    asm.movz(13, 0)
    asm.label("_m5_stats")
    asm.ldr_d_reg_lsl3(0, 11, 13)
    asm.fdiv_d(0, 0, 5)  # mean
    asm.str_d_reg_lsl3(0, 9, 13)
    asm.ldr_d_reg_lsl3(1, 12, 13)  # sum2
    asm.fmul_d(2, 0, 0)
    asm.fmsub_d(1, 5, 2, 1)  # sum2 - fn * mean^2
    asm.fdiv_d(1, 1, 6)
    asm.fmax_d(1, 1, 7)
    asm.fsqrt_d(1, 1)  # sd
    asm.add(14, 25, 13)
    asm.str_d_reg_lsl3(1, 9, 14)
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 25)
    asm.b_cond("lo", "_m5_stats")
    asm.b("_finish_ok")

    # ---- Mode 6: Multi-Specification Sweep ----
    asm.label("_run_m6")
    asm.ldr(19, WS, WS_NREPS)  # n_specs
    asm.ldr(24, WS, WS_K1)
    asm.ldr(27, WS, WS_FLAGS)
    # lnN = ln((double)N) -> saved in dedicated WS_LNN slot (never clobbered by _fit_tobit WS_AUX!)
    asm.ldr(9, WS, WS_N)
    asm.scvtf_d_x(0, 9)
    asm.dup_2d_elem0(0, 0)
    asm.bl("_neon_log_2d")
    asm.str_d(0, WS, WS_LNN)  # lnN

    # masks pointer = in_map + 64 + 8*N*(1+K1)
    asm.ldr(20, WS, WS_IN_MAP)
    asm.add_imm(20, 20, 64)
    asm.ldr(9, WS, WS_N)
    asm.add_imm(10, 24, 1)
    asm.mul(9, 9, 10)
    asm.add(20, 20, 9, shift_lsl=3)  # x20 = masks ptr

    asm.ldr(21, WS, WS_OUT_BUF)
    asm.add_imm(21, 21, 64)  # out_f
    asm.movz(22, 0)  # sp = 0
    asm.label("_m6_loop")
    asm.cmp(22, 19)
    asm.b_cond("hs", "_m6_done")
    asm.ldr_reg_lsl3(23, 20, 22)  # mask
    # Gather active columns into W_mat
    asm.movz(25, 0)  # ks = 0
    asm.movz(26, 0)  # j = 0
    asm.label("_m6_gather")
    asm.cmp(26, 24)
    asm.b_cond("hs", "_m6_gdone")
    asm.movz(9, 1)
    # test (mask >> j) & 1: use lsr_imm? j is variable; instead shift mask right by 1 each iteration!
    asm.tbz(23, 0, "_m6_gskip")
    asm.ldr(10, WS, WS_NPAD)
    asm.ldr(0, WS, WS_W_MAT)
    asm.mul(11, 25, 10)
    asm.add(0, 0, 11, shift_lsl=3)
    asm.ldr(1, WS, WS_X_PAD)
    asm.mul(11, 26, 10)
    asm.add(1, 1, 11, shift_lsl=3)
    asm.lsl_imm(2, 10, 3)
    asm.bl("_copy_mem")
    asm.add_imm(25, 25, 1)
    asm.label("_m6_gskip")
    asm.lsr_imm(23, 23, 1)
    asm.add_imm(26, 26, 1)
    asm.b("_m6_gather")

    asm.label("_m6_gdone")
    asm.cbz(25, "_fail_3")
    asm.cmp_imm(27, 0)
    asm.b_cond("eq", "_m6_s0")
    asm.cmp_imm(27, 1)
    asm.b_cond("eq", "_m6_s1")
    # Subtype 2: Tobit
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_W_MAT)
    asm.ldr(2, WS, WS_WT_UNIT)
    asm.ldr(3, WS, WS_NPAD)
    asm.mov(4, 25)
    asm.movz(5, 100)
    _ws_addr(asm, 6, WS_TH2)
    asm.movz(7, 0)
    asm.bl("_fit_tobit")
    asm.b("_m6_after")

    asm.label("_m6_s0")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_W_MAT)
    asm.ldr(2, WS, WS_WT_UNIT)
    asm.ldr(3, WS, WS_NPAD)
    asm.mov(4, 25)
    asm.movz(5, 100)
    _ws_addr(asm, 6, WS_TH2)
    asm.movz(7, 0)
    asm.bl("_fit_logit")
    asm.b("_m6_after")

    asm.label("_m6_s1")
    asm.ldr(0, WS, WS_Y_PAD)
    asm.ldr(1, WS, WS_W_MAT)
    asm.ldr(2, WS, WS_WT_UNIT)
    asm.ldr(3, WS, WS_NPAD)
    asm.mov(4, 25)
    asm.movz(5, 100)
    _ws_addr(asm, 6, WS_TH2)
    asm.movz(7, 0)
    asm.bl("_fit_probit")

    asm.label("_m6_after")
    asm.cbnz(0, "_fail_rc")
    # d0 = sll; store [sll, -2*sll + 2*kpar, -2*sll + lnN*kpar, (double)ks]
    asm.mov(9, 25)
    asm.cmp_imm(27, 2)
    asm.b_cond("ne", "_m6_kpar")
    asm.add_imm(9, 9, 1)
    asm.label("_m6_kpar")
    asm.scvtf_d_x(1, 9)  # kpar
    asm.scvtf_d_x(2, 25)  # ks
    asm.ldr_d_lit(3, "c_negtwo")
    asm.fmul_d(4, 3, 0)  # -2*sll
    asm.ldr_d_lit(5, "c_two")
    asm.fmadd_d(5, 5, 1, 4)  # AIC
    asm.ldr_d(6, WS, WS_LNN)  # lnN
    asm.fmadd_d(6, 6, 1, 4)  # BIC
    asm.lsl_imm(10, 22, 2)  # sp * 4
    asm.add(10, 21, 10, shift_lsl=3)
    asm.str_d(0, 10, 0)
    asm.str_d(5, 10, 8)
    asm.str_d(6, 10, 16)
    asm.str_d(2, 10, 24)
    asm.add_imm(22, 22, 1)
    asm.b("_m6_loop")

    asm.label("_m6_done")
    asm.str(22, WS, WS_ITERS_TMP)
    asm.b("_finish_ok")

    # ---- Mode 7: Transcendental & Deep-Tail Accuracy Probe ----
    asm.label("_run_m7")
    asm.ldr(19, WS, WS_Y_PAD)  # z_pad
    asm.ldr(20, WS, WS_OUT_BUF)
    asm.add_imm(20, 20, 64)
    asm.ldr(21, WS, WS_N)
    asm.ldr(22, WS, WS_NPAD)
    asm.movz(23, 0)  # i = 0
    asm.label("_m7_loop")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_finish_ok")
    asm.add(10, 19, 23, shift_lsl=3)
    asm.ldr_q(8, 10, 0)  # v8 = z (saved across calls!)
    asm.orr_v16b(0, 8, 8)
    asm.bl("_neon_exp_2d")
    asm.orr_v16b(9, 0, 0)  # v9 = exp(z)
    asm.fabs_2d(0, 8)
    asm.ldr_q_lit(1, "c_1e6m_2d")
    asm.fadd_2d(0, 0, 1)
    asm.bl("_neon_log_2d")
    asm.orr_v16b(10, 0, 0)  # v10 = ln(|z| + 1e-6)
    asm.orr_v16b(0, 8, 8)
    asm.bl("_neon_norm_stats_2d")  # v0=phi, v1=Phi, v2=logPhi, v3=imr

    # Store lane 0
    asm.movz(11, 6)
    asm.mul(12, 23, 11)
    asm.add(12, 20, 12, shift_lsl=3)
    asm.str_d(9, 12, 0)
    asm.str_d(10, 12, 8)
    asm.str_d(0, 12, 16)
    asm.str_d(1, 12, 24)
    asm.str_d(2, 12, 32)
    asm.str_d(3, 12, 40)

    # Store lane 1 if (i + 1) < N
    asm.add_imm(13, 23, 1)
    asm.cmp(13, 21)
    asm.b_cond("hs", "_m7_next")
    asm.add_imm(12, 12, 48)
    asm.dup_d_elem1(4, 9)
    asm.str_d(4, 12, 0)
    asm.dup_d_elem1(4, 10)
    asm.str_d(4, 12, 8)
    asm.dup_d_elem1(4, 0)
    asm.str_d(4, 12, 16)
    asm.dup_d_elem1(4, 1)
    asm.str_d(4, 12, 24)
    asm.dup_d_elem1(4, 2)
    asm.str_d(4, 12, 32)
    asm.dup_d_elem1(4, 3)
    asm.str_d(4, 12, 40)

    asm.label("_m7_next")
    asm.add_imm(23, 23, 2)
    asm.b("_m7_loop")

    # ---- Finish & Write Output File ----
    asm.label("_finish_ok")
    asm.mrs_cntvct(9)
    asm.ldr(10, WS, WS_T0)
    asm.sub(9, 9, 10)  # elapsed ticks

    asm.ldr(11, WS, WS_OUT_BUF)
    asm.mov_imm64(12, MAGIC_OUT)
    asm.str(12, 11, 0)
    asm.ldr(12, WS, WS_MODE)
    asm.str(12, 11, 8)
    asm.movz(12, 0)
    asm.str(12, 11, 16)  # status = 0
    asm.ldr(12, WS, WS_ITERS_TMP)
    asm.str(12, 11, 24)
    asm.str(9, 11, 32)  # ticks
    asm.ldr(12, WS, WS_CNTFRQ)
    asm.str(12, 11, 40)
    asm.ldr(12, WS, WS_LL_TMP)
    asm.str(12, 11, 48)
    asm.ldr(12, WS, WS_NOUT_F64)
    asm.str(12, 11, 56)

    asm.ldr(0, WS, WS_OUT_PATH)
    asm.mov(1, 11)
    asm.ldr(2, WS, WS_OUT_BYTES)
    asm.bl("_write_file")
    emit_exit(asm, 0)

    asm.label("_fail_3")
    emit_exit(asm, 3)
    asm.label("_fail_9")
    emit_exit(asm, 9)
    asm.label("_fail_rc")
    # Exit with return code in x0
    asm.movz(16, 1)  # SYS_EXIT
    asm.svc(0x80)


def build_limdep(out_path: pathlib.Path | None = None) -> dict:
    root = pathlib.Path(__file__).resolve().parent.parent
    target = out_path or (root / "dist" / "limdep_arm64")

    asm = Arm64Asm()
    _add_rodata_constants(asm)

    # Entry point MUST be at offset 0 of __text!
    _emit_start(asm)
    emit_open_lseek_mmap_ro_subroutine(asm, "_open_mmap_ro")
    emit_write_file_subroutine(asm, "_write_file")
    _emit_copy_pad_cols(asm)
    _emit_utils(asm)
    _emit_neon_exp_2d(asm)
    _emit_neon_log_2d(asm)
    _emit_neon_norm_stats_2d(asm)
    _emit_lin_solve(asm)
    _emit_fit_logit(asm)
    _emit_fit_probit(asm)
    _emit_fit_tobit(asm)
    _emit_fit_heckman_2step(asm)
    _emit_heckman_mle(asm)

    machine_bytes, code_len = asm.assemble()
    if target.exists():
        target.unlink()  # Fresh inode avoids macOS Apple Silicon stale CS vnode cache
    info = emit_macho_arm64(machine_bytes, code_len, target, identifier="limdep_arm64")
    return info


if __name__ == "__main__":
    meta = build_limdep()
    print(
        f"Emitted {meta['binary']}: {meta['total_bytes']} B "
        f"({meta['instruction_count']} instructions, {meta['rodata_bytes']} B rodata, "
        f"sha256={meta['sha256'][:16]}...)"
    )
