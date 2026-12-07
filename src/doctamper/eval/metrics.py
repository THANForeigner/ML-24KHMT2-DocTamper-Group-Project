"""Protocol-compliant pixel-level metrics (micro-average) and robustness deltas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

DEFAULT_MASK_THRESHOLD = 127
DEFAULT_PIXEL_THRESHOLD = 0.5
TAMPER_CATEGORIES = ("Generation", "CopyMove", "Splicing")


def binarize_mask(mask: np.ndarray, threshold: int = DEFAULT_MASK_THRESHOLD) -> np.ndarray:
    """Convert grayscale ROI mask to binary uint8 using strict '>' comparison."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    return (arr > threshold).astype(np.uint8)


def binarize_prob(prob_map: np.ndarray, threshold: float = DEFAULT_PIXEL_THRESHOLD) -> np.ndarray:
    """Convert float32 probability map to binary uint8 using strict '>' comparison."""
    arr = np.asarray(prob_map)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {arr.shape}")
    return (arr > threshold).astype(np.uint8)


@dataclass
class PixelConfusion:
    """Accumulated pixel confusion counts for micro-average metrics."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def update(self, other: "PixelConfusion") -> None:
        self.tp += int(other.tp)
        self.fp += int(other.fp)
        self.fn += int(other.fn)
        self.tn += int(other.tn)

    @property
    def total_pixels(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return float(self.tp / denom) if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return float(self.tp / denom) if denom > 0 else 0.0

    @property
    def iou(self) -> float:
        denom = self.tp + self.fp + self.fn
        return float(self.tp / denom) if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return float(2 * self.tp / denom) if denom > 0 else 0.0

    @property
    def gt_area_pct(self) -> float:
        total = self.total_pixels
        return float((self.tp + self.fn) / total * 100.0) if total > 0 else 0.0

    @property
    def pred_area_pct(self) -> float:
        total = self.total_pixels
        return float((self.tp + self.fp) / total * 100.0) if total > 0 else 0.0

    def to_metrics_dict(self) -> Dict[str, float]:
        return {
            "IoU": self.iou,
            "Precision": self.precision,
            "Recall": self.recall,
            "F1-score": self.f1,
        }


def compute_pixel_confusion(
    gt_binary: np.ndarray,
    pred_binary: np.ndarray,
) -> PixelConfusion:
    """Compute exact TP, FP, FN, TN pixel counts between two binary (H, W) arrays."""
    gt = np.asarray(gt_binary)
    pred = np.asarray(pred_binary)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt={gt.shape}, pred={pred.shape}")
    if gt.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got ndim={gt.ndim}")

    gt_pos = gt.astype(bool)
    pred_pos = pred.astype(bool)

    tp = int(np.count_nonzero(gt_pos & pred_pos))
    fp = int(np.count_nonzero((~gt_pos) & pred_pos))
    fn = int(np.count_nonzero(gt_pos & (~pred_pos)))
    tn = int(np.count_nonzero((~gt_pos) & (~pred_pos)))
    return PixelConfusion(tp=tp, fp=fp, fn=fn, tn=tn)


def compute_robustness_delta(
    f1_original: float,
    f1_q: float,
) -> Dict[str, Optional[float]]:
    """Compute F1_drop and F1_retention per Step 7 of experiment_protocol.md."""
    f1_drop = float(f1_original - f1_q)
    f1_retention: Optional[float] = float(f1_q / f1_original) if f1_original > 0.0 else None
    return {
        "F1_drop": f1_drop,
        "F1_retention": f1_retention,
    }
