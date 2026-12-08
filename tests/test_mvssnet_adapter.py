"""Unit tests for MVSS-Net standalone preprocessing and adapter contract."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from doctamper.models.mvssnet.adapter import MVSSNetAdapter
from doctamper.models.mvssnet.preprocessing import decode_rgb_image, extract_edge_mask


def _encode_image(width: int, height: int, fmt: str = "JPEG") -> bytes:
    arr = np.full((height, width, 3), 180, dtype=np.uint8)
    arr[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = 40
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def test_decode_rgb_jpg_png_and_corrupt():
    jpg_bytes = _encode_image(64, 48, fmt="JPEG")
    rgb_jpg, meta_jpg = decode_rgb_image(jpg_bytes)
    assert rgb_jpg.shape == (48, 64, 3)
    assert rgb_jpg.dtype == np.uint8
    assert meta_jpg["input_format"] == "JPEG"
    assert meta_jpg["warning"] is None

    png_bytes = _encode_image(64, 48, fmt="PNG")
    rgb_png, meta_png = decode_rgb_image(png_bytes)
    assert rgb_png.shape == (48, 64, 3)
    assert meta_png["input_format"] == "PNG"
    assert meta_png["warning"] is None

    with pytest.raises(ValueError):
        decode_rgb_image(b"")
    with pytest.raises(ValueError):
        decode_rgb_image(b"not-a-valid-image")


def test_extract_edge_mask_shape_and_binary():
    mask = np.zeros((512, 512), dtype=np.uint8)
    mask[100:200, 150:300] = 1
    edge = extract_edge_mask(mask, out_size=(128, 128))
    assert edge.shape == (128, 128)
    assert edge.dtype == np.float32
    assert set(np.unique(edge).tolist()).issubset({0.0, 1.0})
    assert edge.sum() > 0


def test_mvssnet_adapter_tiling_without_torch():
    class MockTileMVSSAdapter(MVSSNetAdapter):
        def _infer_tile(self, img_tile: np.ndarray) -> np.ndarray:
            return np.full(img_tile.shape[:2], 0.62, dtype=np.float32)

    adapter = MockTileMVSSAdapter(tile_size=512, stride=384)
    adapter.model = object()
    adapter.device = "cpu"

    prob_512, meta_512 = adapter.predict_with_metadata(_encode_image(512, 512, fmt="JPEG"))
    assert prob_512.shape == (512, 512)
    assert prob_512.dtype == np.float32
    assert meta_512["tiles_evaluated"] == 1
    assert np.allclose(prob_512, 0.62, atol=1e-6)

    prob_large, meta_large = adapter.predict_with_metadata(_encode_image(800, 640, fmt="PNG"))
    assert prob_large.shape == (640, 800)
    assert prob_large.dtype == np.float32
    assert meta_large["tiles_evaluated"] == 4
    assert meta_large["warning"] is None
    assert np.allclose(prob_large, 0.62, atol=1e-6)


def test_mvssnet_adapter_single_tile_and_sliding_window():
    torch = pytest.importorskip("torch")

    class FakeMVSSModel(torch.nn.Module):
        def forward(self, x):
            b, _, h, w = x.shape
            edge = torch.zeros((b, 1, h // 4, w // 4), dtype=x.dtype, device=x.device)
            seg = torch.full((b, 1, h, w), 0.5, dtype=x.dtype, device=x.device)
            return edge, seg

    adapter = MVSSNetAdapter(tile_size=512, stride=384)
    adapter.model = FakeMVSSModel().eval()
    adapter.device = torch.device("cpu")

    # 1. Exact 512x512 JPEG -> 1 tile
    prob_512, meta_512 = adapter.predict_with_metadata(_encode_image(512, 512, fmt="JPEG"))
    assert prob_512.shape == (512, 512)
    assert prob_512.dtype == np.float32
    assert meta_512["tiles_evaluated"] == 1
    assert np.allclose(prob_512, 1.0 / (1.0 + np.exp(-0.5)), atol=1e-5)

    # 2. Non-square large PNG 800x640 -> sliding window -> exact (640, 800) output
    prob_large, meta_large = adapter.predict_with_metadata(_encode_image(800, 640, fmt="PNG"))
    assert prob_large.shape == (640, 800)
    assert prob_large.dtype == np.float32
    assert meta_large["tiles_evaluated"] == 4
    assert meta_large["warning"] is None
