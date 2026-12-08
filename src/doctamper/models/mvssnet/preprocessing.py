"""RGB image decoding (with EXIF orientation), normalization, and edge-target helpers."""

from __future__ import annotations

import io
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_rgb_image(image_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode JPG/PNG bytes into uint8 RGB (H, W, 3) with EXIF orientation applied."""
    if not image_bytes:
        raise ValueError("Invalid image bytes: empty payload.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            fmt = (pil_img.format or "UNKNOWN").upper()
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Invalid image bytes: failed to decode image ({exc}).") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {rgb.shape}")

    meta: Dict[str, Any] = {
        "input_format": fmt,
        "original_shape": (int(rgb.shape[0]), int(rgb.shape[1])),
        "warning": None,
    }
    return rgb, meta


def prepare_rgb_tensor(img_rgb: np.ndarray):
    """Convert uint8 RGB (H, W, 3) to normalized float32 tensor (1, 3, H, W)."""
    import torch  # type: ignore

    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def extract_edge_mask(binary_mask: np.ndarray, out_size: Tuple[int, int] = (128, 128)) -> np.ndarray:
    """Derive binary edge supervision target (H/4, W/4) from a binary ROI mask."""
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8) * 255
    pil_mask = Image.fromarray(mask_u8, mode="L")
    dilated = np.asarray(pil_mask.filter(ImageFilter.MaxFilter(size=3)), dtype=np.uint8)
    eroded = np.asarray(pil_mask.filter(ImageFilter.MinFilter(size=3)), dtype=np.uint8)
    edge = (dilated > eroded).astype(np.uint8) * 255
    if edge.shape != out_size:
        edge_pil = Image.fromarray(edge, mode="L").resize(
            (out_size[1], out_size[0]), resample=Image.Resampling.NEAREST
        )
        edge = np.asarray(edge_pil, dtype=np.uint8)
    return (edge > 0).astype(np.float32)
