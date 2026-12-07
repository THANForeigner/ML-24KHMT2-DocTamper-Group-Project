"""Evaluation, robustness, audit, and verification utilities."""

from .metrics import (
    DEFAULT_MASK_THRESHOLD,
    DEFAULT_PIXEL_THRESHOLD,
    PixelConfusion,
    binarize_mask,
    binarize_prob,
    compute_pixel_confusion,
    compute_robustness_delta,
)

__all__ = [
    "DEFAULT_MASK_THRESHOLD",
    "DEFAULT_PIXEL_THRESHOLD",
    "PixelConfusion",
    "binarize_mask",
    "binarize_prob",
    "compute_pixel_confusion",
    "compute_robustness_delta",
]
