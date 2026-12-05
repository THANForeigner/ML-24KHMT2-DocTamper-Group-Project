"""Base adapter interface shared across all 5 forgery detection models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def validate_probability_map(
    prob_map: np.ndarray,
    expected_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Validate protocol output contract: float32, 2D (H, W), finite, in [0, 1]."""
    if not isinstance(prob_map, np.ndarray):
        raise TypeError(f"Expected np.ndarray, got {type(prob_map).__name__}")
    if prob_map.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) probability map, got shape {prob_map.shape}")
    if prob_map.dtype != np.float32:
        raise TypeError(f"Expected dtype float32, got {prob_map.dtype}")
    if expected_shape is not None and prob_map.shape != expected_shape:
        raise ValueError(
            f"Probability map shape {prob_map.shape} does not match expected {expected_shape}"
        )
    if not np.all(np.isfinite(prob_map)):
        raise ValueError("Probability map contains NaN or Inf values")
    min_val = float(prob_map.min())
    max_val = float(prob_map.max())
    if min_val < 0.0 or max_val > 1.0:
        raise ValueError(
            f"Probability map values must be in [0, 1], got [{min_val:.6f}, {max_val:.6f}]"
        )
    return prob_map


class ForgeryModelAdapter(ABC):
    """Minimal standalone adapter contract (independent of notebooks/trainers).

    Subclasses implement:
      - load(checkpoint_path, device)
      - predict_proba(image_bytes) -> np.ndarray[(H, W), float32] in [0, 1]
    """

    model_id: str = "base"

    @abstractmethod
    def load(self, checkpoint_path: str | Path, device: str = "cpu") -> "ForgeryModelAdapter":
        """Load model weights onto the target device and switch to eval mode."""

    @abstractmethod
    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        """Return tampered probability map (H, W), float32, finite, in [0, 1]."""

    def predict_with_warning(self, image_bytes: bytes) -> Tuple[np.ndarray, Optional[str]]:
        """Optional hook returning (prob_map, warning_message) for app UI (e.g., PNG->JPEG)."""
        return self.predict_proba(image_bytes), None
