"""Input validation, JPEG/DCT extraction, and tiling consistent with DTD evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import tempfile
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

from .config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    DCT_CLIP_MAX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_DIMENSION,
    MAX_FILE_SIZE_BYTES,
    MIN_DIMENSION,
    TILE_SIZE,
    TILE_STRIDE,
)


class InputValidationError(ValueError):
    """Raised when an uploaded document violates format, size, or dimension rules."""


@dataclass
class PreparedDocument:
    """Validated document image with RGB array, DCT coefficients, and quantization table."""

    rgb: np.ndarray  # (H, W, 3) uint8
    dct: np.ndarray  # (H_dct, W_dct) int64 clipped to [0, 20]
    qtb: np.ndarray  # (8, 8) int64
    original_width: int
    original_height: int
    source_format: str
    dct_source: Literal["native_jpeg", "transcoded_jpeg_q95"]
    file_size_bytes: int


def validate_upload_metadata(
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
) -> None:
    """Validate uploaded file size, extension, and MIME type before decoding."""
    if not raw_bytes:
        raise InputValidationError("Tệp tải lên rỗng. Vui lòng chọn một ảnh tài liệu hợp lệ.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
        raise InputValidationError(
            f"Dung lượng tệp vượt quá giới hạn {max_mb:.0f} MB "
            f"({len(raw_bytes) / (1024 * 1024):.2f} MB)."
        )

    ext = Path(filename or "").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise InputValidationError(
            f"Định dạng '{ext}' không được hỗ trợ. Chỉ chấp nhận JPG, JPEG, PNG hoặc WEBP."
        )

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES:
        # Some clients send application/octet-stream; rely on extension + Pillow decode then.
        if content_type.lower() != "application/octet-stream":
            raise InputValidationError(
                f"Loại tệp '{content_type}' không được hỗ trợ. "
                "Chỉ chấp nhận image/jpeg, image/png, image/webp."
            )


def decode_and_validate_image(raw_bytes: bytes) -> tuple[Image.Image, str]:
    """Decode raw bytes with Pillow, normalize EXIF orientation, and verify dimensions."""
    try:
        img = Image.open(BytesIO(raw_bytes))
        img.load()
    except Exception as exc:  # pragma: no cover - defensive decode guard
        raise InputValidationError(
            "Không thể giải mã ảnh tải lên. Tệp có thể bị hỏng hoặc không phải định dạng ảnh hợp lệ."
        ) from exc

    source_format = (img.format or "UNKNOWN").upper()
    if source_format not in {"JPEG", "PNG", "WEBP"}:
        raise InputValidationError(
            f"Định dạng ảnh thực tế '{source_format}' không được hỗ trợ. "
            "Chỉ chấp nhận JPEG, PNG hoặc WEBP."
        )

    width, height = img.size
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise InputValidationError(
            f"Kích thước ảnh quá nhỏ ({width}×{height}). Tối thiểu {MIN_DIMENSION}×{MIN_DIMENSION} px."
        )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise InputValidationError(
            f"Kích thước ảnh quá lớn ({width}×{height}). "
            f"Giới hạn tối đa là {MAX_DIMENSION}×{MAX_DIMENSION} px."
        )

    return img, source_format


def extract_jpeg_dct_and_qtb(
    raw_bytes: bytes,
    img: Image.Image,
    source_format: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Literal["native_jpeg", "transcoded_jpeg_q95"]]:
    """Extract RGB, Y-channel DCT coefficients (clipped to [0, 20]), and luminance Q-table.

    Matches VNDocTamperDataset in notebooks/DTD_VN_Colab_Pipeline.ipynb:
      jpeg = jio.read(path)
      dct = np.clip(np.abs(jpeg.coef_arrays[0]), 0, 20).astype(np.int64)
      qtb = jpeg.quant_tables[0].astype(np.int64)
    """
    try:
        import jpegio as jio
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện 'jpegio' để trích xuất hệ số DCT và bảng lượng tử hóa JPEG. "
            "Cần cài libjpeg-dev và jpegio==0.2.8 trước khi chạy inference DTD."
        ) from exc

    # Check whether EXIF requires pixel rotation; if so, native JPEG DCT blocks would misalign.
    exif = img.getexif()
    orientation = exif.get(274, 1) if exif else 1
    can_use_native_jpeg = source_format == "JPEG" and orientation == 1 and img.mode == "RGB"

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        if can_use_native_jpeg:
            tmp.write(raw_bytes)
            dct_source: Literal["native_jpeg", "transcoded_jpeg_q95"] = "native_jpeg"
            rgb_img = img.convert("RGB")
        else:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            rgb_img.save(tmp, format="JPEG", quality=95, subsampling=0)
            dct_source = "transcoded_jpeg_q95"

    try:
        jpeg = jio.read(str(tmp_path))
        # Read back decoded JPEG RGB if transcoded so RGB pixels match DCT blocks exactly.
        if dct_source == "transcoded_jpeg_q95":
            with Image.open(tmp_path) as decoded_jpg:
                rgb_arr = np.asarray(decoded_jpg.convert("RGB"), dtype=np.uint8)
        else:
            rgb_arr = np.asarray(rgb_img, dtype=np.uint8)

        dct = np.clip(np.abs(jpeg.coef_arrays[0]), 0, DCT_CLIP_MAX).astype(np.int64)
        qtb = np.asarray(jpeg.quant_tables[0], dtype=np.int64)
    finally:
        tmp_path.unlink(missing_ok=True)

    return rgb_arr, dct, qtb, dct_source


def prepare_document(
    raw_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> PreparedDocument:
    """Validate and extract RGB, DCT, and quantization table for DTD inference."""
    validate_upload_metadata(filename, content_type, raw_bytes)
    img, source_format = decode_and_validate_image(raw_bytes)
    rgb, dct, qtb, dct_source = extract_jpeg_dct_and_qtb(raw_bytes, img, source_format)
    height, width = rgb.shape[:2]
    return PreparedDocument(
        rgb=rgb,
        dct=dct,
        qtb=qtb,
        original_width=width,
        original_height=height,
        source_format=source_format,
        dct_source=dct_source,
        file_size_bytes=len(raw_bytes),
    )


def normalize_rgb_chw(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 (H, W, 3) RGB array to float32 ImageNet-normalized (3, H, W)."""
    arr = rgb.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def compute_tile_origins(length: int, tile_size: int = TILE_SIZE, stride: int = TILE_STRIDE) -> list[int]:
    """Compute 1D tile start indices covering [0, length) with overlapping stride."""
    if length <= tile_size:
        return [0]
    origins = list(range(0, length - tile_size + 1, stride))
    if origins[-1] != length - tile_size:
        origins.append(length - tile_size)
    return origins


def pad_to_min_tile(rgb: np.ndarray, dct: np.ndarray, tile_size: int = TILE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Pad RGB and DCT arrays with edge/zero replication when smaller than tile_size."""
    h, w = rgb.shape[:2]
    # Align DCT shape to RGB shape (jpegio pads DCT coef_arrays to multiples of 8)
    dct_cropped = dct[:h, :w]
    if dct_cropped.shape != (h, w):
        pad_dh = max(0, h - dct_cropped.shape[0])
        pad_dw = max(0, w - dct_cropped.shape[1])
        dct_cropped = np.pad(dct_cropped, ((0, pad_dh), (0, pad_dw)), mode="constant")[:h, :w]

    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h == 0 and pad_w == 0:
        return rgb, dct_cropped

    rgb_padded = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    dct_padded = np.pad(dct_cropped, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    return rgb_padded, dct_padded
