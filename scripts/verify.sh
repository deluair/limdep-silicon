#!/usr/bin/env bash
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

echo "=== Gate 2: Rebuild Raw ARM64+NEON Mach-O & Both Matched C Baselines ==="
PYTHONPATH="$ROOT" python3 silicon/build_limdep.py
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/limdep_c.c -o baselines/c/limdep_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/limdep_c_simd.c -o baselines/c/limdep_c_simd -lm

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
