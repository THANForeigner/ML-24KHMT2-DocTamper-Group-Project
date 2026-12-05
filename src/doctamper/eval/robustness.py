"""Step 7: Generate shared, independently re-compressed JPEG robustness test sets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import pandas as pd

from .dataset_audit import sha256_file

DEFAULT_QUALITIES = (90, 80, 75)
ENCODER_SPEC = "cv2.imwrite:IMWRITE_JPEG_QUALITY"


def generate_jpeg_robustness_sets(
    manifest_csv: Path,
    data_dir: Path,
    out_dir: Path,
    qualities: Sequence[int] = DEFAULT_QUALITIES,
    split: str = "test",
) -> Path:
    """Re-compress each tampered test image independently at each QF (never chained)."""
    manifest_csv = Path(manifest_csv)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_csv)
    df_split = df[df["split"] == split].sort_values("sample_key").reset_index(drop=True)
    if df_split.empty:
        raise ValueError(f"No rows found for split='{split}' in {manifest_csv}")

    rows: List[dict] = []
    for _, row in df_split.iterrows():
        src_path = data_dir / row["tampered_path"]
        img_bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read tampered image: {src_path}")

        src_sha = row.get("tampered_sha256") or sha256_file(src_path)
        for qf in qualities:
            qf_int = int(qf)
            dst_path = out_dir / f"QF{qf_int}" / row["tamper_type"] / f"{row['sample_id']}.jpg"
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            ok = cv2.imwrite(str(dst_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), qf_int])
            if not ok:
                raise RuntimeError(f"cv2.imwrite failed for {dst_path}")
            rows.append(
                {
                    "sample_key": row["sample_key"],
                    "tamper_type": row["tamper_type"],
                    "qf": qf_int,
                    "path": str(dst_path.relative_to(out_dir)),
                    "sha256": sha256_file(dst_path),
                    "source_sha256": src_sha,
                    "encoder": ENCODER_SPEC,
                }
            )

    out_manifest = out_dir / "jpeg_robustness_manifest.csv"
    pd.DataFrame(rows).to_csv(out_manifest, index=False)
    return out_manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Step 7: Generate shared JPEG robustness test sets.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to vietnam_v02_manifest.csv.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root of Vietnam V02 dataset.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for QF90/QF80/QF75.")
    parser.add_argument(
        "--qualities",
        type=int,
        nargs="+",
        default=list(DEFAULT_QUALITIES),
        help="JPEG quality factors (default: 90 80 75).",
    )
    args = parser.parse_args(argv)

    out_manifest = generate_jpeg_robustness_sets(
        manifest_csv=args.manifest,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        qualities=args.qualities,
    )
    print(f"[OK] Generated JPEG robustness manifest: {out_manifest}")


if __name__ == "__main__":
    main()
