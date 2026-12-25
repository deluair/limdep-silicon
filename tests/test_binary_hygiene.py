"""Gate 1 & Gate 2: Manifest SHA-256, binary hygiene, full-disassembly reg-31 scan, and zero leaks."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "limdep_arm64"
MANIFEST = ROOT / "data" / "manifest.json"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|dotfiles/bin/")
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(?:gmail\.com|utk\.edu|yahoo\.com|outlook\.com|icloud\.com)"
)
PRIVATE_HOST_RE = re.compile(r"\b(?:mm4|macmini|dulalm[45]|agentbox[23]?)\b")
VALID_SP_LINE_RE = re.compile(
    r"\b(?:add|sub)\s+sp,\s*sp,\s*#|\badd\s+x\d+,\s*sp,\s*#0x[1-9a-f]|\[sp(?:,|\])"
)
TEXT_EXTS = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".csv", ".do"}
REQUIRED_NEON_OPCODES = (
    "fmla.2d",
    "fmls.2d",
    "fadd.2d",
    "fsub.2d",
    "fmul.2d",
    "fdiv.2d",
    "fmax.2d",
    "fmin.2d",
    "fcmgt.2d",
    "fcmge.2d",
    "fcmle.2d",
    "bsl.16b",
    "sshr.2d",
    "shl.2d",
    "scvtf.2d",
    "fcvtns.2d",
    "frintn.2d",
)


def test_manifest_sha256_readonly() -> None:
    assert MANIFEST.is_file(), f"Missing manifest: {MANIFEST}"
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["n_obs"] == 753
    assert data["n_working"] == 428
    assert data["n_censored_hours_zero"] == 325
    assert len(data["files"]) >= 2
    for entry in data["files"]:
        p = ROOT / entry["file"]
        assert p.is_file(), f"Missing manifest file: {p}"
        raw = p.read_bytes()
        assert len(raw) == entry["size_bytes"], f"Size mismatch for {entry['file']}"
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], f"SHA-256 mismatch for {entry['file']}"
        assert b"\r\n" not in raw, f"CRLF found in LF-pinned file {entry['file']}"


def test_binary_exists_and_under_64kib() -> None:
    assert ARM_BIN.is_file(), f"Missing binary: {ARM_BIN}"
    size = ARM_BIN.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B exceeds 65536 B budget"


def test_zero_undefined_external_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM_BIN)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"nm -u failed with rc={proc.returncode}:\n{proc.stderr}"
    assert proc.stdout.strip() == "", f"Unexpected external symbols in nm -u:\n{proc.stdout}"


def test_valid_adhoc_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM_BIN)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stderr}"
    assert "valid on disk" in proc.stderr


def test_full_disassembly_neon_and_reg31_hygiene() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    for op in REQUIRED_NEON_OPCODES:
        assert op in disasm, f"Required NEON FP64 opcode `{op}` missing from disassembly"

    neon_count = sum(1 for line in disasm.splitlines() if ".2d" in line or ".16b" in line)
    assert neon_count >= 250, f"Expected >= 250 NEON instructions, got {neon_count}"

    bad_mov_sp = [line for line in disasm.splitlines() if re.search(r"\bmov\s+x\d+,\s*sp\b", line)]
    assert not bad_mov_sp, f"Forbidden `mov x*, sp` found in disassembly:\n{bad_mov_sp[:5]}"

    any_xzr = [line for line in disasm.splitlines() if re.search(r"\b[xw]zr\b", line)]
    assert not any_xzr, f"Unexpected `xzr`/`wzr` operand found in disassembly:\n{any_xzr[:5]}"

    bad_sp = [
        line
        for line in disasm.splitlines()
        if re.search(r"\bsp\b", line) and not VALID_SP_LINE_RE.search(line)
    ]
    assert not bad_sp, f"Unexpected `sp` usage outside stack-frame ops:\n{bad_sp[:5]}"

    bad_long = [line for line in disasm.splitlines() if "\t.long\t" in line]
    assert not bad_long, f"Invalid/unallocated instruction words found:\n{bad_long[:5]}"


def test_zero_private_paths_emails_and_hosted_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), "Hosted GitHub Actions workflows are forbidden (CI is local-only)"

    offenders: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"} for part in rel.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTS:
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if rel.as_posix() == "tests/test_binary_hygiene.py" and (
                "PRIVATE_PATH_RE" in line or "PERSONAL_EMAIL_RE" in line or "PRIVATE_HOST_RE" in line
            ):
                continue
            if PRIVATE_PATH_RE.search(line) or PERSONAL_EMAIL_RE.search(line) or PRIVATE_HOST_RE.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, "Private local paths or personal emails found:\n" + "\n".join(offenders)
