#!/usr/bin/env python3
"""Fetch and verify canonical Mroz (1987, Econometrica) Married Women's Labor Supply dataset.

Primary source: Boston College Economics / Wooldridge archive (`mroz.dta`),
originally compiled by Thomas A. Mroz (1987), "The Sensitivity of an Empirical
Model of Married Women's Hours of Work to Economic and Statistical Assumptions",
Econometrica, 55(4), 765-799.

Verifies the downloaded raw `.dta` and generated LF-only `data/mroz.csv` against
pinned SHA-256 checksums in `data/manifest.json` (preserving all other manifest
entries such as `data/stata_oracle.json`). Pass `--update-manifest` only when
intentionally refreshing pins.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tempfile
import urllib.request

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MROZ_URL = "http://fmwww.bc.edu/ec-p/data/wooldridge/mroz.dta"
PINNED_RAW_DTA_SHA256 = "ce65a5ac986c4cbbca2a2ca77d799999750fbd68194992a4743fbc941b7bd4c2"

KEEP_COLS = [
    "inlf",
    "hours",
    "kidslt6",
    "kidsge6",
    "age",
    "educ",
    "wage",
    "repwage",
    "hushrs",
    "husage",
    "huseduc",
    "huswage",
    "faminc",
    "mtr",
    "motheduc",
    "fatheduc",
    "unem",
    "city",
    "exper",
    "nwifeinc",
    "lwage",
    "expersq",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and verify Mroz (1987) dataset against manifest pins.")
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Refresh data/mroz.csv entry in data/manifest.json (preserving all other file pins).",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / "manifest.json"
    existing_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    )
    expected_raw_sha = (
        existing_manifest.get("raw_dta_sha256", PINNED_RAW_DTA_SHA256)
        if existing_manifest
        else PINNED_RAW_DTA_SHA256
    )

    req = urllib.request.Request(MROZ_URL, headers={"User-Agent": "limdep-silicon/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_dta = resp.read()
    raw_sha = sha256_bytes(raw_dta)
    if not args.update_manifest and raw_sha != expected_raw_sha:
        raise RuntimeError(
            f"Downloaded mroz.dta SHA-256 mismatch: got {raw_sha}, expected {expected_raw_sha}"
        )

    with tempfile.NamedTemporaryFile(suffix=".dta") as tmp:
        tmp.write(raw_dta)
        tmp.flush()
        df = pd.read_stata(tmp.name)

    missing_cols = [c for c in KEEP_COLS if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"Missing expected Mroz columns: {missing_cols}")

    df = df[KEEP_COLS].copy()
    n_obs = len(df)
    n_work = int((df["inlf"] == 1).sum())
    n_cens = int((df["hours"] == 0).sum())
    if n_obs != 753 or n_work != 428 or n_cens != 325:
        raise RuntimeError(f"Unexpected Mroz counts: N={n_obs}, work={n_work}, cens={n_cens}")

    # Verify lwage == log(wage) for working women and NaN for non-working women
    work_mask = df["inlf"] == 1
    assert np.all(df.loc[work_mask, "hours"] > 0)
    assert np.all(df.loc[~work_mask, "hours"] == 0)
    assert np.all(np.isfinite(df.loc[work_mask, "lwage"]))
    assert np.all(df.loc[~work_mask, "lwage"].isna())

    csv_path = DATA_DIR / "mroz.csv"
    csv_text = df.to_csv(index=False, lineterminator="\n", float_format="%.17g")
    csv_bytes = csv_text.encode("utf-8")
    csv_sha = sha256_bytes(csv_bytes)

    if existing_manifest and not args.update_manifest:
        pinned_csv = next((e for e in existing_manifest.get("files", []) if e["file"] == "data/mroz.csv"), None)
        if pinned_csv and csv_sha != pinned_csv["sha256"]:
            raise RuntimeError(
                f"Generated mroz.csv SHA-256 mismatch: got {csv_sha}, expected {pinned_csv['sha256']}"
            )

    csv_path.write_bytes(csv_bytes)

    csv_entry = {
        "file": "data/mroz.csv",
        "size_bytes": len(csv_bytes),
        "sha256": csv_sha,
        "rows": n_obs,
        "columns": len(KEEP_COLS),
    }

    if args.update_manifest or existing_manifest is None:
        preserved_other = [
            e for e in (existing_manifest or {}).get("files", []) if e.get("file") != "data/mroz.csv"
        ]
        manifest = {
            "dataset": "Mroz (1987, Econometrica) Married Women's Labor Supply",
            "primary_source_url": MROZ_URL,
            "raw_dta_size_bytes": len(raw_dta),
            "raw_dta_sha256": raw_sha,
            "n_obs": n_obs,
            "n_working": n_work,
            "n_censored_hours_zero": n_cens,
            "citations": [
                "Mroz, T. A. (1987). The Sensitivity of an Empirical Model of Married Women's Hours of Work to Economic and Statistical Assumptions. Econometrica, 55(4), 765-799.",
                "Tobin, J. (1958). Estimation of Relationships for Limited Dependent Variables. Econometrica, 26(1), 24-36.",
                "Heckman, J. J. (1979). Sample Selection Bias as a Specification Error. Econometrica, 47(1), 153-161.",
                "Greene, W. H. (1981). Sample Selection Bias as a Specification Error: Comment. Econometrica, 49(3), 795-798.",
                "Wooldridge, J. M. (2010). Econometric Analysis of Cross Section and Panel Data (2nd ed.). MIT Press.",
            ],
            "files": [csv_entry, *preserved_other],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {manifest_path} (preserved {len(preserved_other)} additional file pin(s))")
    print(f"Verified and wrote {csv_path} ({len(csv_bytes)} B, sha256={csv_sha[:16]}...)")


if __name__ == "__main__":
    main()
