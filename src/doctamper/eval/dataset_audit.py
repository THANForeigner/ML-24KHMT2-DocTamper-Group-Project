"""Step 1: Dataset integrity audit, manifest, representative_ids, and benchmark_ids."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from .metrics import DEFAULT_MASK_THRESHOLD, TAMPER_CATEGORIES

SPLITS = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 2973, "val": 819, "test": 815}
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_source_document_id(sample_id: str) -> str:
    """Best-effort source document ID from filename stem (strips trailing _crop/_patch index)."""
    m = re.match(r"^(.+?)(?:[_-](?:crop|patch|aug|tamp)\d*)$", sample_id, flags=re.IGNORECASE)
    return m.group(1) if m else sample_id


def _find_matching_file(directory: Path, stem: str, preferred_name: str) -> Optional[Path]:
    direct = directory / preferred_name
    if direct.exists():
        return direct
    for ext in IMAGE_EXTS:
        cand = directory / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def audit_dataset(
    data_dir: Path,
    out_dir: Path,
    expected_size: Tuple[int, int] = (512, 512),
    rep_per_type: int = 4,
    benchmark_n: int = 100,
    seed: int = 42,
) -> Dict[str, Path]:
    """Run Step 1 dataset audit and write fixed manifests and sample ID lists."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[dict] = []
    audit_stats = {
        s: {
            "Expected": EXPECTED_COUNTS.get(s, 0),
            "Valid": 0,
            "Missing/corrupt": 0,
            "Invalid size": 0,
            "Empty masks": 0,
            "Cross-split overlap": 0,
        }
        for s in SPLITS
    }
    dist_counts = {s: {t: 0 for t in TAMPER_CATEGORIES} for s in SPLITS}

    for split in SPLITS:
        for t_type in TAMPER_CATEGORIES:
            tamp_dir = data_dir / split / t_type / "tampered"
            orig_dir = data_dir / split / t_type / "originals"
            mask_dir = data_dir / split / t_type / "roi_mask"
            if not tamp_dir.exists():
                continue

            tamp_files = sorted(
                p for p in tamp_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            for tamp_path in tamp_files:
                stem = tamp_path.stem
                orig_path = _find_matching_file(orig_dir, stem, tamp_path.name)
                mask_path = _find_matching_file(mask_dir, stem, tamp_path.name)

                if orig_path is None or mask_path is None:
                    audit_stats[split]["Missing/corrupt"] += 1
                    continue

                tamp_img = cv2.imread(str(tamp_path), cv2.IMREAD_COLOR)
                orig_img = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
                mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if tamp_img is None or orig_img is None or mask_img is None:
                    audit_stats[split]["Missing/corrupt"] += 1
                    continue

                h, w = tamp_img.shape[:2]
                if (
                    (h, w) != expected_size
                    or orig_img.shape[:2] != expected_size
                    or mask_img.shape[:2] != expected_size
                ):
                    audit_stats[split]["Invalid size"] += 1
                    continue

                if int(np.count_nonzero(mask_img > DEFAULT_MASK_THRESHOLD)) == 0:
                    audit_stats[split]["Empty masks"] += 1

                sample_key = f"{split}/{t_type}/{stem}"
                manifest_rows.append(
                    {
                        "sample_key": sample_key,
                        "sample_id": stem,
                        "source_document_id": infer_source_document_id(stem),
                        "split": split,
                        "tamper_type": t_type,
                        "original_path": str(orig_path.relative_to(data_dir)),
                        "tampered_path": str(tamp_path.relative_to(data_dir)),
                        "mask_path": str(mask_path.relative_to(data_dir)),
                        "original_sha256": sha256_file(orig_path),
                        "tampered_sha256": sha256_file(tamp_path),
                        "mask_sha256": sha256_file(mask_path),
                    }
                )
                audit_stats[split]["Valid"] += 1
                dist_counts[split][t_type] += 1

    df_manifest = pd.DataFrame(manifest_rows)

    # Check cross-split hash overlap on original_sha256 and tampered_sha256
    if not df_manifest.empty:
        orig_splits = df_manifest.groupby("original_sha256")["split"].nunique()
        tamp_splits = df_manifest.groupby("tampered_sha256")["split"].nunique()
        leaked_orig = set(orig_splits[orig_splits > 1].index)
        leaked_tamp = set(tamp_splits[tamp_splits > 1].index)
        df_manifest["cross_split_overlap"] = (
            df_manifest["original_sha256"].isin(leaked_orig)
            | df_manifest["tampered_sha256"].isin(leaked_tamp)
        )
        for split in SPLITS:
            sub = df_manifest[df_manifest["split"] == split]
            audit_stats[split]["Cross-split overlap"] = int(sub["cross_split_overlap"].sum())

    # Build dataset_audit.csv
    audit_rows = []
    for split in SPLITS:
        row = {"Split": split.capitalize(), **audit_stats[split]}
        audit_rows.append(row)
    all_audit = {"Split": "All"}
    for col in (
        "Expected",
        "Valid",
        "Missing/corrupt",
        "Invalid size",
        "Empty masks",
        "Cross-split overlap",
    ):
        all_audit[col] = sum(r[col] for r in audit_rows)
    audit_rows.append(all_audit)
    df_audit = pd.DataFrame(audit_rows)

    # Build dataset_distribution.csv
    dist_rows = []
    for split in SPLITS:
        counts = dist_counts[split]
        dist_rows.append(
            {
                "Split": split.capitalize(),
                **counts,
                "Total": sum(counts.values()),
            }
        )
    all_dist = {"Split": "All"}
    for t in TAMPER_CATEGORIES:
        all_dist[t] = sum(r[t] for r in dist_rows)
    all_dist["Total"] = sum(r["Total"] for r in dist_rows)
    dist_rows.append(all_dist)
    df_dist = pd.DataFrame(dist_rows)

    # Deterministic representative_ids.csv & benchmark_ids.csv from test split
    rng = np.random.default_rng(seed)
    df_test = (
        df_manifest[df_manifest["split"] == "test"].sort_values("sample_key").reset_index(drop=True)
        if not df_manifest.empty
        else pd.DataFrame(columns=["sample_key", "tamper_type"])
    )

    rep_frames: List[pd.DataFrame] = []
    for t_type in TAMPER_CATEGORIES:
        sub = df_test[df_test["tamper_type"] == t_type]
        if len(sub) > 0:
            k = min(rep_per_type, len(sub))
            idx = sorted(rng.choice(len(sub), size=k, replace=False).tolist())
            rep_frames.append(sub.iloc[idx][["sample_key", "tamper_type"]])
    df_rep = (
        pd.concat(rep_frames, ignore_index=True)
        if rep_frames
        else pd.DataFrame(columns=["sample_key", "tamper_type"])
    )

    bench_k = min(benchmark_n, len(df_test))
    if bench_k > 0:
        bench_idx = sorted(rng.choice(len(df_test), size=bench_k, replace=False).tolist())
        df_bench = df_test.iloc[bench_idx][["sample_key", "tamper_type", "tampered_path"]].reset_index(
            drop=True
        )
    else:
        df_bench = pd.DataFrame(columns=["sample_key", "tamper_type", "tampered_path"])

    paths = {
        "audit": out_dir / "dataset_audit.csv",
        "distribution": out_dir / "dataset_distribution.csv",
        "manifest": out_dir / "vietnam_v02_manifest.csv",
        "representative_ids": out_dir / "representative_ids.csv",
        "benchmark_ids": out_dir / "benchmark_ids.csv",
    }
    df_audit.to_csv(paths["audit"], index=False)
    df_dist.to_csv(paths["distribution"], index=False)
    df_manifest.to_csv(paths["manifest"], index=False)
    df_rep.to_csv(paths["representative_ids"], index=False)
    df_bench.to_csv(paths["benchmark_ids"], index=False)
    return paths


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Step 1: Audit Vietnam V02 dataset and build manifests.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root of Vietnam V02 dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Output directory for CSVs.")
    parser.add_argument("--rep-per-type", type=int, default=4, help="Representative test IDs per tamper type.")
    parser.add_argument("--benchmark-n", type=int, default=100, help="Number of fixed test IDs for benchmark.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for fixed ID selection.")
    args = parser.parse_args(argv)

    paths = audit_dataset(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        rep_per_type=args.rep_per_type,
        benchmark_n=args.benchmark_n,
        seed=args.seed,
    )
    for name, p in paths.items():
        print(f"[OK] {name}: {p}")


if __name__ == "__main__":
    main()
