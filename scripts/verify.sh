#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1: Read-Only Manifest SHA-256 Verification ==="
python3 - <<'EOF'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    p = pathlib.Path(entry["file"])
    if not p.is_file():
        print(f"ERROR: Missing manifest file {p}", file=sys.stderr)
        sys.exit(1)
    raw = p.read_bytes()
    if len(raw) != entry["size_bytes"]:
        print(f"ERROR: Size mismatch for {p}", file=sys.stderr)
        sys.exit(1)
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        print(f"ERROR: SHA-256 mismatch for {p}", file=sys.stderr)
        sys.exit(1)
    if b"\r\n" in raw:
        print(f"ERROR: CRLF line ending in {p}", file=sys.stderr)
        sys.exit(1)
print(f"Verified {len(manifest['files'])} pinned manifest SHA-256 receipts (read-only).")
EOF

echo "=== Gate 2: Rebuild Raw ARM64+NEON Mach-O & Both Fair C Baselines (Strict IEEE-754) ==="
PYTHONPATH="$ROOT" python3 silicon/build_limdep.py
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/limdep_c.c -o baselines/c/limdep_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/limdep_c_simd.c -o baselines/c/limdep_c_simd -lm
echo "Built Fair-C baselines with strict IEEE-754 (-O3 -mcpu=native, zero -ffast-math): limdep_c=$(stat -f%z baselines/c/limdep_c) B, limdep_c_simd=$(stat -f%z baselines/c/limdep_c_simd) B"

echo "=== Gate 3: Binary Hygiene (<= 64 KiB, nm -u empty, codesign -vvv, reg-31 & NEON scan) ==="
SIZE=$(stat -f%z dist/limdep_arm64)
echo "dist/limdep_arm64 size: ${SIZE} bytes"
test "$SIZE" -le 65536
codesign -vvv dist/limdep_arm64
NM_OUT=$(nm -u dist/limdep_arm64 2>/dev/null)
test -z "$NM_OUT"
NEON_COUNT=$(otool -tvj dist/limdep_arm64 | grep -c '\.2d\|\.16b' || true)
echo "NEON SIMD instruction count: ${NEON_COUNT}"
test "$NEON_COUNT" -ge 250
MOV_SP=$(otool -tvj dist/limdep_arm64 | grep -cE '\bmov\s+x[0-9]+,\s*sp\b' || true)
ANY_XZR=$(otool -tvj dist/limdep_arm64 | grep -cE '\b[xw]zr\b' || true)
BAD_SP=$(otool -tvj dist/limdep_arm64 | grep -E '\bsp\b' | grep -cvE '\b(add|sub)[[:space:]]+sp,[[:space:]]*sp,[[:space:]]*#|\badd[[:space:]]+x[0-9]+,[[:space:]]*sp,[[:space:]]*#0x[1-9a-f]|\[sp(,|\])' || true)
echo "Reg-31 audit: mov x*,sp=${MOV_SP}, any xzr/wzr=${ANY_XZR}, unexpected sp=${BAD_SP}"
test "$MOV_SP" -eq 0
test "$ANY_XZR" -eq 0
test "$BAD_SP" -eq 0

echo "=== Gate 4: Full Parity, Deep-Tail & Safety Pytest Suite ==="
PYTHONPATH="$ROOT" uv run --with pytest --with numpy --with pandas --with scipy --with statsmodels pytest -v tests/

echo "=== Gate 4b: Live Fair-C (-O3 -mcpu=native) 5-Rep Parity & Ratio Receipt ==="
PYTHONPATH="$ROOT" uv run --with numpy --with pandas python3 - <<'EOF'
import pathlib, statistics, subprocess, tempfile
import numpy as np
from silicon.protocol import (
    MODE_HECKMAN_2STEP, MODE_HECKMAN_MLE, MODE_LOGIT, MODE_PROBIT, MODE_TOBIT,
    MROZ_HECK_X_COLS, MROZ_HECK_Z_COLS, MROZ_X_COLS,
    design_matrix, load_mroz, pack_heckman, pack_single, unpack_output,
)
root = pathlib.Path(".")
arm, simd = root / "dist/limdep_arm64", root / "baselines/c/limdep_c_simd"
df = load_mroz(root / "data/mroz.csv")
X = design_matrix(df, MROZ_X_COLS)
y_inlf = df["inlf"].to_numpy(dtype=np.float64)
y_hours = df["hours"].to_numpy(dtype=np.float64)
Xh = design_matrix(df, MROZ_HECK_X_COLS)
Zh = design_matrix(df, MROZ_HECK_Z_COLS)
y_w = df["lwage"].fillna(0.0).to_numpy(dtype=np.float64)
cases = [
    ("logit", pack_single(MODE_LOGIT, y_inlf, X)),
    ("probit", pack_single(MODE_PROBIT, y_inlf, X)),
    ("tobit", pack_single(MODE_TOBIT, y_hours, X)),
    ("heckman_2step", pack_heckman(MODE_HECKMAN_2STEP, y_inlf, y_w, Xh, Zh)),
    ("heckman_mle", pack_heckman(MODE_HECKMAN_MLE, y_inlf, y_w, Xh, Zh)),
]
for name, payload in cases:
    ta, tc = [], []
    with tempfile.TemporaryDirectory() as td:
        inp, outp = pathlib.Path(td) / "in.bin", pathlib.Path(td) / "out.bin"
        inp.write_bytes(payload)
        subprocess.run([str(arm), str(inp), str(outp)], check=True)
        ra0 = unpack_output(outp.read_bytes())
        subprocess.run([str(simd), str(inp), str(outp)], check=True)
        rc0 = unpack_output(outp.read_bytes())
        for rep in range(5):
            pair = ((arm, ta), (simd, tc)) if rep % 2 == 0 else ((simd, tc), (arm, ta))
            for b, dst in pair:
                subprocess.run([str(b), str(inp), str(outp)], check=True)
                dst.append(unpack_output(outp.read_bytes()).compute_ms)
    ma, mc = statistics.median(ta), statistics.median(tc)
    diff = np.abs(ra0.values - rc0.values)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / np.maximum(np.abs(rc0.values), 1.0)))
    assert max_rel < 1e-12, f"{name} FP64 parity exceeded 1e-12: {max_rel:.2e}"
    print(f"  {name:14s}: ARM64={ma:.3f}ms | Fair-C={mc:.3f}ms | ratio={mc/ma:.2f}x | max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
EOF

echo "=== Gate 5: Static Lint (ruff) ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check silicon/ scripts/ tests/
else
    uvx ruff check silicon/ scripts/ tests/
fi

echo "=== Gate 6: Local-Only CI Guard (Zero Hosted GitHub Actions) ==="
test ! -d "$ROOT/.github/workflows"
test -z "$(find "$ROOT" -maxdepth 3 -path '*/.github/workflows/*' 2>/dev/null || true)"

echo "ALL 6 GATES PASSED!"
