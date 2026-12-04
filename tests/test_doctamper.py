"""Tests for shared DocTamper preprocessing, diagnostics, and FastAPI endpoints."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.backend.main import create_app
from doctamper.config import MAX_FILE_SIZE_BYTES
from doctamper.experiments import EXPERIMENTS_DATA
from doctamper.inference import render_forensic_visuals
from doctamper.preprocessing import (
    InputValidationError,
    compute_tile_origins,
    decode_and_validate_image,
    normalize_rgb_chw,
    pad_to_min_tile,
    validate_upload_metadata,
)


def _make_image_bytes(width: int = 128, height: int = 128, fmt: str = "JPEG") -> bytes:
    img = Image.fromarray(np.full((height, width, 3), 200, dtype=np.uint8), mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_upload_metadata_rejects_empty_and_oversized() -> None:
    with pytest.raises(InputValidationError, match="rỗng"):
        validate_upload_metadata("doc.jpg", "image/jpeg", b"")

    with pytest.raises(InputValidationError, match="vượt quá giới hạn"):
        validate_upload_metadata("doc.jpg", "image/jpeg", b"x" * (MAX_FILE_SIZE_BYTES + 1))

    with pytest.raises(InputValidationError, match="Định dạng"):
        validate_upload_metadata("doc.pdf", "application/pdf", b"%PDF-1.7")


def test_decode_and_validate_image_dimensions() -> None:
    small = _make_image_bytes(16, 16, "PNG")
    with pytest.raises(InputValidationError, match="quá nhỏ"):
        decode_and_validate_image(small)

    valid = _make_image_bytes(256, 192, "JPEG")
    img, fmt = decode_and_validate_image(valid)
    assert fmt == "JPEG"
    assert img.size == (256, 192)


def test_tiling_and_padding_and_normalization() -> None:
    assert compute_tile_origins(512, tile_size=512, stride=384) == [0]
    assert compute_tile_origins(300, tile_size=512, stride=384) == [0]
    origins = compute_tile_origins(1000, tile_size=512, stride=384)
    assert origins[0] == 0
    assert origins[-1] == 1000 - 512

    rgb = np.zeros((200, 300, 3), dtype=np.uint8)
    dct = np.ones((208, 304), dtype=np.int64)
    rgb_pad, dct_pad = pad_to_min_tile(rgb, dct, tile_size=512)
    assert rgb_pad.shape == (512, 512, 3)
    assert dct_pad.shape == (512, 512)

    chw = normalize_rgb_chw(rgb_pad)
    assert chw.shape == (3, 512, 512)
    assert chw.dtype == np.float32


def test_render_forensic_visuals_returns_valid_pngs() -> None:
    rgb = np.full((64, 64, 3), 240, dtype=np.uint8)
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[16:48, 16:48] = 0.85

    orig_b64, overlay_b64, heatmap_b64, mask_b64 = render_forensic_visuals(
        rgb, prob, threshold=0.5, overlay_alpha=0.55
    )
    assert all(len(item) > 50 for item in (orig_b64, overlay_b64, heatmap_b64, mask_b64))


def test_experiments_data_matches_notebook_totals() -> None:
    assert EXPERIMENTS_DATA["dataset_vn"]["total_triplets"] == 4607
    assert len(EXPERIMENTS_DATA["vn_training_history"]) == 30
    assert len(EXPERIMENTS_DATA["reproduction_cvpr2023"]["table3"]) == 3
    assert len(EXPERIMENTS_DATA["reproduction_cvpr2023"]["table5"]) == 6
    assert len(EXPERIMENTS_DATA["reproduction_cvpr2023"]["table7"]) == 12


def test_fastapi_status_experiments_and_inspect_guards(tmp_path: Path) -> None:
    app = create_app(
        checkpoints_dir=tmp_path / "empty_ckpts",
        upstream_dir=tmp_path / "missing_upstream",
    )
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}

    status_resp = client.get("/api/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["ready_checkpoints"] == 0
    assert status_data["total_checkpoints"] == 2
    assert len(status_data["checkpoints"]) == 2
    assert status_data["input_contract"]["max_file_size_mb"] == 10.0

    exp_resp = client.get("/api/experiments")
    assert exp_resp.status_code == 200
    assert exp_resp.json()["vn_comparison"][0]["finetuned"]["f1"] == 0.6915

    # Invalid file extension returns 400 even when weights are missing
    bad_resp = client.post(
        "/api/inspect",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"checkpoint_id": "dtd_vn_finetuned"},
    )
    assert bad_resp.status_code == 400

    # Valid JPEG with missing weights returns honest 503 with missing requirements (no fake mask)
    jpg_bytes = _make_image_bytes(128, 128, "JPEG")
    not_ready_resp = client.post(
        "/api/inspect",
        files={"file": ("sample.jpg", jpg_bytes, "image/jpeg")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.55"},
    )
    assert not_ready_resp.status_code == 503
    body = not_ready_resp.json()
    assert body["error"] == "model_not_ready"
    assert len(body["missing_requirements"]) > 0
