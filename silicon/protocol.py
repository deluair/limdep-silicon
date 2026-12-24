"""Shared binary wire protocol helpers for limdep-silicon (ARM64, NEON-C, Scalar-C)."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAGIC_IN = 0x314D444C494C534E
MAGIC_OUT = 0x314F444C494C534E

MODE_LOGIT = 0
MODE_PROBIT = 1
MODE_TOBIT = 2
MODE_HECKMAN_2STEP = 3
MODE_HECKMAN_MLE = 4
MODE_BOOTSTRAP = 5
MODE_MULTISPEC = 6
MODE_PROBE = 7

MROZ_X_COLS = ["nwifeinc", "educ", "exper", "expersq", "age", "kidslt6", "kidsge6"]
MROZ_HECK_X_COLS = ["educ", "exper", "expersq"]
MROZ_HECK_Z_COLS = ["educ", "exper", "expersq", "nwifeinc", "age", "kidslt6", "kidsge6"]


@dataclass
class LimdepResult:
    mode: int
    status: int
    iters: int
    ticks: int
    cntfrq: int
    ll: float
    values: np.ndarray

    @property
    def compute_ms(self) -> float:
        return (self.ticks / self.cntfrq) * 1000.0 if self.cntfrq else 0.0


def load_mroz(csv_path: pathlib.Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def design_matrix(df: pd.DataFrame, cols: list[str], add_const: bool = True) -> np.ndarray:
    """Return N x K FP64 design matrix (constant column last)."""
    arrs = [df[c].to_numpy(dtype=np.float64) for c in cols]
    if add_const:
        arrs.append(np.ones(len(df), dtype=np.float64))
    return np.column_stack(arrs)


def pack_single(
    mode: int,
    y: np.ndarray,
    X: np.ndarray,
    *,
    flags: int = 0,
    n_reps: int = 100,
    seed: int = 0,
) -> bytes:
    """Pack Modes 0/1/2 or Mode 5 (subtypes 0/1/2). X is (N, K) -> stored column-major."""
    y64 = np.ascontiguousarray(y, dtype="<f8")
    X64 = np.asfortranarray(X, dtype="<f8")  # column-major contiguous
    N, K1 = X64.shape
    hdr = struct.pack("<8Q", MAGIC_IN, mode, N, K1, 0, flags, n_reps, seed)
    return hdr + y64.tobytes() + X64.tobytes(order="F")


def pack_heckman(
    mode: int,
    s: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    *,
    flags: int = 0,
    n_reps: int = 100,
    seed: int = 0,
) -> bytes:
    """Pack Modes 3/4 or Mode 5 (subtype 3)."""
    s64 = np.ascontiguousarray(s, dtype="<f8")
    y64 = np.ascontiguousarray(y, dtype="<f8")
    X64 = np.asfortranarray(X, dtype="<f8")
    Z64 = np.asfortranarray(Z, dtype="<f8")
    N, K1 = X64.shape
    _, K2 = Z64.shape
    hdr = struct.pack("<8Q", MAGIC_IN, mode, N, K1, K2, flags, n_reps, seed)
    return hdr + s64.tobytes() + y64.tobytes() + X64.tobytes(order="F") + Z64.tobytes(order="F")


def pack_multispec(
    y: np.ndarray,
    X: np.ndarray,
    masks: list[int],
    *,
    subtype: int = 1,
) -> bytes:
    """Pack Mode 6 (multi-specification covariate bitmask sweep)."""
    y64 = np.ascontiguousarray(y, dtype="<f8")
    X64 = np.asfortranarray(X, dtype="<f8")
    N, K1 = X64.shape
    m_arr = np.asarray(masks, dtype="<u8")
    hdr = struct.pack("<8Q", MAGIC_IN, MODE_MULTISPEC, N, K1, 0, subtype, len(masks), 0)
    return hdr + y64.tobytes() + X64.tobytes(order="F") + m_arr.tobytes()


def pack_probe(z: np.ndarray) -> bytes:
    """Pack Mode 7 (transcendental & deep-tail accuracy probe)."""
    z64 = np.ascontiguousarray(z, dtype="<f8")
    hdr = struct.pack("<8Q", MAGIC_IN, MODE_PROBE, len(z64), 0, 0, 0, 0, 0)
    return hdr + z64.tobytes()


def unpack_output(raw: bytes) -> LimdepResult:
    if len(raw) < 64:
        raise ValueError(f"Output too short: {len(raw)} bytes")
    magic, mode, status, iters, ticks, cntfrq, ll, n_out = struct.unpack("<6QdQ", raw[:64])
    if magic != MAGIC_OUT:
        raise ValueError(f"Bad output magic: {magic:#x}")
    expected = 64 + 8 * n_out
    if len(raw) != expected:
        raise ValueError(f"Output byte length {len(raw)} != expected {expected}")
    vals = np.frombuffer(raw[64:], dtype="<f8").copy()
    return LimdepResult(
        mode=mode,
        status=status,
        iters=iters,
        ticks=ticks,
        cntfrq=cntfrq,
        ll=ll,
        values=vals,
    )


def run_binary(binary: pathlib.Path, payload: bytes) -> LimdepResult:
    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "in.bin"
        out_p = pathlib.Path(td) / "out.bin"
        in_p.write_bytes(payload)
        proc = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{binary.name} exited with rc={proc.returncode}")
        return unpack_output(out_p.read_bytes())
