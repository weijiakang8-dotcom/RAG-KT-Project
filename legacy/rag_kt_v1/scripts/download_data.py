"""Download the ASSISTments 2009-2010 Skill Builder dataset and verify its SHA256.

The canonical dataset is published by the ASSISTments Data project:
https://sites.google.com/site/assistmentsdata/home/assistment-2009-2010-data

The official site requires a manual download flow, so this script first tries a
byte-identical public mirror and allows overriding the URL with ``--url``.
The mirror below was verified against the official file (same 82,676,405 bytes
and same SHA256 as the file used for the experiments in this repository).

Usage:
    uv run python scripts/download_data.py [--dest data/ASSIST2009] [--verify-only]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

EXPECTED_SHA256 = "408698925fc3488672431e4c19b9b16808b6a25760f8e41ad4d3d6257ad0832a"
PRIMARY_URL = (
    "https://raw.githubusercontent.com/WalidAlsafadi/"
    "SkillMap-AI-Student-Support-Prediction/main/data/raw/skill_builder_data.csv"
)
OFFICIAL_PAGE = "https://sites.google.com/site/assistmentsdata/home/assistment-2009-2010-data"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        print(f"[1/3] Downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            copied = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                copied += len(chunk)
                if total:
                    pct = copied / total * 100
                    print(f"      {copied / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.0f}%)", end="\r")
        print("\n[2/3] Verifying SHA256 ...")
        actual = sha256_of(tmp)
        if actual != EXPECTED_SHA256:
            raise RuntimeError(
                f"SHA256 mismatch: expected {EXPECTED_SHA256}, got {actual}. "
                "Do NOT use this file; report the source or use --url to point at "
                "a byte-identical copy."
            )
        tmp.replace(dest)
        print(f"[3/3] OK -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/ASSIST2009/skill_builder_data.csv"))
    parser.add_argument("--url", default=PRIMARY_URL, help="Override the download URL.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only check the local file's SHA256, do not download.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        if not args.dest.exists():
            print(f"File not found: {args.dest}", file=sys.stderr)
            return 1
        actual = sha256_of(args.dest)
        ok = actual == EXPECTED_SHA256
        print(f"actual   : {actual}")
        print(f"expected : {EXPECTED_SHA256}")
        print("VERIFIED" if ok else "MISMATCH", file=sys.stdout)
        return 0 if ok else 1

    if args.dest.exists() and sha256_of(args.dest) == EXPECTED_SHA256:
        print(f"Already present and verified: {args.dest}")
        return 0

    download(args.url, args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
