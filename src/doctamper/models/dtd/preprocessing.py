"""Synchronized RGB + JPEG DCT + Q-table preprocessing for the DTD adapter.

Protocol policy (docs/experiment_protocol.md & run_01_dtd_cltd_weighted):
- Native RGB JPEG (with EXIF orientation == 1) is passed verbatim to jpegio so original
  DCT coefficients and quantization tables are preserved.
- Non-JPEG images (PNG/WEBP) or EXIF-rotated/non-RGB JPEGs are normalized with Pillow
  and re-encoded in-memory to JPEG QF=100, then decoded from that exact JPEG so RGB
  pixels remain 100% aligned with the 8x8 DCT block grid.
"""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DCT_CLIP_MAX = 20
NON_JPEG_REENCODE_QUALITY = 100

NON_JPEG_WARNING = (
    "Ảnh đầu vào không phải JPEG gốc chuẩn hóa; hệ thống đã mã hóa lại tạm sang JPEG QF=100 "
    "để trích xuất hệ số DCT/Q-table cho nhánh FPH, do đó dấu vết lịch sử nén gốc không còn nguyên vẹn."
)


def decode_and_extract_jpeg_features(
    image_bytes: bytes,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode raw image bytes and extract synchronized (img_rgb, dct, qtb, metadata)."""
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        raise ValueError("Invalid image bytes: empty or non-bytes input.")

    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            opened.load()
            source_format = (opened.format or "UNKNOWN").upper()
            exif = opened.getexif()
            orientation = exif.get(274, 1) if exif else 1
            mode = opened.mode
            img = opened.copy()
    except Exception as exc:
        raise ValueError(f"Invalid image bytes: failed to decode image ({exc}).") from exc

    import jpegio as jio  # type: ignore

    is_native_jpeg = source_format == "JPEG" and orientation == 1 and mode == "RGB"
    policy = "native_jpeg" if is_native_jpeg else "non_jpeg_reencoded_qf100"
    warning = None if is_native_jpeg else NON_JPEG_WARNING

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tmp_path = Path(tf.name)
        if is_native_jpeg:
            tf.write(image_bytes)
            rgb_img = img.convert("RGB")
        else:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            rgb_img.save(tf, format="JPEG", quality=NON_JPEG_REENCODE_QUALITY, subsampling=0)

    try:
        jpeg = jio.read(str(tmp_path))
        dct = np.clip(np.abs(jpeg.coef_arrays[0]), 0, DCT_CLIP_MAX).astype(np.int64)
        qtb = np.asarray(jpeg.quant_tables[0], dtype=np.int64)
        if is_native_jpeg:
            img_rgb = np.asarray(rgb_img, dtype=np.uint8)
        else:
            with Image.open(tmp_path) as decoded_jpg:
                img_rgb = np.asarray(decoded_jpg.convert("RGB"), dtype=np.uint8)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    h, w = img_rgb.shape[:2]
    dct = dct[:h, :w]
    if dct.shape != (h, w):
        pad_h = max(0, h - dct.shape[0])
        pad_w = max(0, w - dct.shape[1])
        dct = np.pad(dct, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)[:h, :w]

    meta = {
        "dct_policy": policy,
        "source_format": source_format,
        "orig_h": h,
        "orig_w": w,
        "warning": warning,
    }
    return img_rgb, dct, qtb, meta


def prepare_tile_tensors(
    img_rgb_tile: np.ndarray,
    dct_tile: np.ndarray,
    qtb: np.ndarray,
) -> tuple[Any, Any, Any]:
    """Convert RGB tile, DCT tile, and 8x8 Q-table to batched PyTorch tensors."""
    import torch  # type: ignore

    arr = img_rgb_tile.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    chw = np.transpose((arr - mean) / std, (2, 0, 1))

    img_t = torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0)
    dct_t = torch.from_numpy(np.ascontiguousarray(dct_tile)).long().unsqueeze(0)
    qtb_t = torch.from_numpy(np.ascontiguousarray(qtb)).long().unsqueeze(0).unsqueeze(0)
    return img_t, dct_t, qtb_t
