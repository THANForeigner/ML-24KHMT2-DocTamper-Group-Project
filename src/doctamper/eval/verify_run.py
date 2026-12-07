"""Automated verification of a submitted model run directory against experiment_protocol.md."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics import TAMPER_CATEGORIES, PixelConfusion, compute_robustness_delta

REQUIRED_SUMMARY_COLS = ("Category", "IoU", "Precision", "Recall", "F1-score")
REQUIRED_SAMPLE_COLS = (
    "sample_key",
    "source_document_id",
    "tamper_type",
    "tp",
    "fp",
    "fn",
    "tn",
    "iou",
    "precision",
    "recall",
    "f1",
    "gt_area_pct",
    "pred_area_pct",
)


@dataclass
class VerificationReport:
    run_dir: Path
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def verify_run(
    run_dir: Path,
    expected_test_samples: int = 815,
    expected_pixels_per_image: int = 512 * 512,
    max_npy_files: int = 30,
    tol: float = 1e-6,
    require_provenance: bool = True,
) -> VerificationReport:
    """Verify schema, counts, micro-average consistency, robustness math, and artifact hygiene."""
    run_dir = Path(run_dir)
    report = VerificationReport(run_dir=run_dir)
    metrics_dir = run_dir / "metrics"

    # 1. Provenance files
    if require_provenance:
        for fname in ("README.md", "model_config.json", "environment.json"):
            if not (run_dir / fname).exists():
                report.errors.append(f"Missing required provenance file: {fname}")

    # 2. Primary metrics & per-sample consistency
    summary_path = metrics_dir / "exp2_finetuned_metrics.csv"
    sample_path = metrics_dir / "test_per_sample_iou.csv"
    if not summary_path.exists():
        report.errors.append(f"Missing {summary_path.relative_to(run_dir)}")
        return report
    if not sample_path.exists():
        report.errors.append(f"Missing {sample_path.relative_to(run_dir)}")
        return report

    df_sum = pd.read_csv(summary_path)
    df_smp = pd.read_csv(sample_path)

    for col in REQUIRED_SUMMARY_COLS:
        if col not in df_sum.columns:
            report.errors.append(f"exp2_finetuned_metrics.csv missing column: {col}")
    for col in REQUIRED_SAMPLE_COLS:
        if col not in df_smp.columns:
            report.errors.append(f"test_per_sample_iou.csv missing column: {col}")
    if report.errors:
        return report

    if len(df_smp) != expected_test_samples:
        report.errors.append(
            f"test_per_sample_iou.csv has {len(df_smp)} rows, expected {expected_test_samples}"
        )

    dup_keys = df_smp["sample_key"][df_smp["sample_key"].duplicated()].tolist()
    if dup_keys:
        report.errors.append(f"Duplicate sample_key(s) in test_per_sample_iou.csv: {dup_keys[:5]}")

    pixel_sums = df_smp["tp"] + df_smp["fp"] + df_smp["fn"] + df_smp["tn"]
    bad_pixels = df_smp[pixel_sums != expected_pixels_per_image]
    if len(bad_pixels) > 0:
        report.errors.append(
            f"{len(bad_pixels)} sample(s) fail tp+fp+fn+tn == {expected_pixels_per_image}"
        )

    # Recompute micro-average metrics from per-sample TP/FP/FN/TN
    sum_by_cat = df_sum.set_index("Category")
    for cat in ("All", *TAMPER_CATEGORIES):
        if cat not in sum_by_cat.index:
            report.errors.append(f"exp2_finetuned_metrics.csv missing category row: {cat}")
            continue
        sub = df_smp if cat == "All" else df_smp[df_smp["tamper_type"] == cat]
        conf = PixelConfusion(
            tp=int(sub["tp"].sum()),
            fp=int(sub["fp"].sum()),
            fn=int(sub["fn"].sum()),
            tn=int(sub["tn"].sum()),
        )
        expected_metrics = conf.to_metrics_dict()
        for m_name, exp_val in expected_metrics.items():
            got_val = float(sum_by_cat.loc[cat, m_name])
            if not np.isclose(got_val, exp_val, atol=tol, rtol=0.0):
                report.errors.append(
                    f"Micro-average mismatch for [{cat}] {m_name}: "
                    f"reported={got_val:.6f}, recomputed={exp_val:.6f}"
                )

    # 3. Robustness consistency (if present)
    rob_path = metrics_dir / "robustness_jpeg.csv"
    delta_path = metrics_dir / "robustness_delta.csv"
    if rob_path.exists():
        df_rob = pd.read_csv(rob_path)
        if "Original" not in set(df_rob["JPEG_Quality"]):
            report.errors.append("robustness_jpeg.csv missing 'Original' row")
        else:
            rob_orig_f1 = float(df_rob.loc[df_rob["JPEG_Quality"] == "Original", "F1-score"].iloc[0])
            exp2_all_f1 = float(sum_by_cat.loc["All", "F1-score"])
            if not np.isclose(rob_orig_f1, exp2_all_f1, atol=tol, rtol=0.0):
                report.errors.append(
                    f"robustness_jpeg.csv Original F1 ({rob_orig_f1:.6f}) != "
                    f"exp2_finetuned_metrics.csv All F1 ({exp2_all_f1:.6f})"
                )
            if delta_path.exists():
                df_delta = pd.read_csv(delta_path)
                rob_by_q = df_rob.set_index("JPEG_Quality")
                for _, d_row in df_delta.iterrows():
                    q_label = str(d_row["JPEG_Quality"])
                    if q_label not in rob_by_q.index:
                        report.errors.append(f"robustness_delta.csv unknown JPEG_Quality: {q_label}")
                        continue
                    f1_q = float(rob_by_q.loc[q_label, "F1-score"])
                    exp_d = compute_robustness_delta(rob_orig_f1, f1_q)
                    if not np.isclose(float(d_row["F1_drop"]), exp_d["F1_drop"], atol=tol):
                        report.errors.append(
                            f"robustness_delta.csv {q_label} F1_drop mismatch: "
                            f"reported={d_row['F1_drop']}, expected={exp_d['F1_drop']:.6f}"
                        )
                    if exp_d["F1_retention"] is not None:
                        if not np.isclose(
                            float(d_row["F1_retention"]), exp_d["F1_retention"], atol=tol
                        ):
                            report.errors.append(
                                f"robustness_delta.csv {q_label} F1_retention mismatch"
                            )

    # 4. Prevent accidental bulk .npy commits in predictions/
    preds_dir = run_dir / "predictions"
    if preds_dir.exists():
        npy_files = list(preds_dir.glob("*.npy"))
        if len(npy_files) > max_npy_files:
            report.errors.append(
                f"predictions/ contains {len(npy_files)} .npy files (max allowed {max_npy_files}); "
                "save .npy only for representative_ids."
            )

    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Verify a model run directory against experiment_protocol.md.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to results/vietnam/<model>/<run_id>.")
    parser.add_argument("--expected-samples", type=int, default=815)
    parser.add_argument("--expected-pixels", type=int, default=512 * 512)
    parser.add_argument("--no-provenance", action="store_true", help="Skip checking README/config/env JSON.")
    args = parser.parse_args(argv)

    rep = verify_run(
        run_dir=args.run_dir,
        expected_test_samples=args.expected_samples,
        expected_pixels_per_image=args.expected_pixels,
        require_provenance=not args.no_provenance,
    )
    if rep.warnings:
        for w in rep.warnings:
            print(f"[WARN] {w}")
    if rep.passed:
        print(f"[PASS] Run verified successfully: {rep.run_dir}")
        sys.exit(0)
    else:
        print(f"[FAIL] Run verification failed ({len(rep.errors)} issue(s)):")
        for err in rep.errors:
            print(f"  - {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
