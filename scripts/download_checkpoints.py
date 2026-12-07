#!/usr/bin/env python3
"""Download and SHA-256-verify all required DTD backbones and checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys

ARTIFACTS: tuple[dict[str, str], ...] = (
    {
        "name": "vph_imagenet.pt",
        "relpath": "vph_imagenet.pt",
        "gdrive_id": "1t1dzZvIZSHk9lQo0pEl87CZk7gdOfSXN",
        "sha256": "f4e99cbcbd5f17a0004278a57e3ff199a0de7189345d7e6924e104710d602898",
    },
    {
        "name": "swin_imagenet.pt",
        "relpath": "swin_imagenet.pt",
        "gdrive_id": "11RFruGlabokfgqteNleKotNLwopnt-GE",
        "sha256": "1436a2d793dbbb74c9578a68e52d0e7deaa3f305560a34d287a8e4edc866b245",
    },
    {
        "name": "dtd_doctamper.pth",
        "relpath": "dtd_doctamper.pth",
        "gdrive_id": "1xfnkjdxtUwP_tpfALcLSIVqXNaLjwX3m",
        "sha256": "81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1",
    },
    {
        "name": "run_01_dtd_cltd_weighted/best.pth",
        "relpath": "dtd/run_01_dtd_cltd_weighted/best.pth",
        "gdrive_id": "1TEUe20j_ks3hkPndOOK_1NM7UZVofjcQ",
        "sha256": "e431e5711eead01cc95032912882746d93a886fe033a27d774ea0e8bb67f7c25",
    },
)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_checkpoints(checkpoints_dir: Path, force: bool = False) -> int:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    missing_or_bad: list[dict[str, str]] = []

    for item in ARTIFACTS:
        dest = checkpoints_dir / item["relpath"]
        if not force and dest.is_file():
            actual = sha256_file(dest)
            if actual == item["sha256"]:
                print(f"[OK] {item['relpath']} (SHA-256 verified: {actual[:12]}...)")
                continue
            print(
                f"[WARN] {item['relpath']} SHA-256 mismatch "
                f"(got {actual[:12]}..., expected {item['sha256'][:12]}...); re-downloading."
            )
        missing_or_bad.append(item)

    if not missing_or_bad:
        print("[READY] All 4 DTD weight files are present and verified.")
        return 0

    try:
        import gdown  # type: ignore
    except ImportError:
        print("[ERROR] gdown is required to download checkpoints (pip install gdown).", file=sys.stderr)
        return 1

    for item in missing_or_bad:
        dest = checkpoints_dir / item["relpath"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        if tmp_dest.exists():
            tmp_dest.unlink()

        print(f"[DOWNLOAD] {item['relpath']} (Google Drive ID: {item['gdrive_id']})...")
        out = gdown.download(id=item["gdrive_id"], output=str(tmp_dest), quiet=False)
        if not out or not tmp_dest.is_file():
            print(f"[ERROR] Failed to download {item['relpath']}", file=sys.stderr)
            return 1

        actual = sha256_file(tmp_dest)
        if actual != item["sha256"]:
            tmp_dest.unlink(missing_ok=True)
            print(
                f"[ERROR] Downloaded {item['relpath']} failed SHA-256 check "
                f"(got {actual}, expected {item['sha256']})",
                file=sys.stderr,
            )
            return 1

        os.chmod(tmp_dest, 0o644)
        tmp_dest.replace(dest)
        print(f"[OK] Saved & verified {item['relpath']} ({actual[:12]}...)")

    print("[READY] All 4 DTD weight files are present and verified.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify official DTD checkpoints.")
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path(os.environ.get("DOCTAMPER_CHECKPOINTS_DIR", "checkpoints")),
        help="Target checkpoints directory (default: $DOCTAMPER_CHECKPOINTS_DIR or ./checkpoints)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download all files even if verified.")
    args = parser.parse_args()
    return ensure_checkpoints(args.checkpoints_dir, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
