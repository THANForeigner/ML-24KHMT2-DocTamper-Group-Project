"""Exhaustive & boundary property checker for shared DocTamper Python pipeline.

Covers:
  - src/doctamper/preprocessing.py (tiling coverage across ALL lengths [32..4096],
    padding, ImageNet normalization, metadata & image decode validation)
  - src/doctamper/config.py (input contract constants and checkpoint registry)
  - src/doctamper/model.py (honest readiness diagnostics and missing-weight refusal)
  - src/doctamper/inference.py (honest 503 gating, active stitched inference seam, visuals)
  - src/doctamper/experiments.py (verbatim notebook cross-check)
  - app/backend/main.py (HTTP 400 validation before 503 model gating, telemetry)
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.backend.main import create_app
from doctamper import inference as inference_mod
from doctamper.config import (
    CHECKPOINTS,
    MAX_DIMENSION,
    MAX_FILE_SIZE_BYTES,
    MIN_DIMENSION,
    TILE_SIZE,
    TILE_STRIDE,
)
from doctamper.experiments import EXPERIMENTS_DATA
from doctamper.inference import render_forensic_visuals
from doctamper.model import CheckpointStatus, ModelNotReadyError, load_dtd_model
from doctamper.preprocessing import (
    InputValidationError,
    compute_tile_origins,
    decode_and_validate_image,
    normalize_rgb_chw,
    pad_to_min_tile,
    validate_upload_metadata,
)


def _img_bytes(w: int, h: int, fmt: str = "JPEG") -> bytes:
    arr = np.full((h, w, 3), 180, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def check_exhaustive_tiling() -> int:
    """Exhaustively verify tile coverage invariant over every length in [32..4096]."""
    checked = 0
    for length in range(MIN_DIMENSION, MAX_DIMENSION + 1):
        eff = max(length, TILE_SIZE)
        origins = compute_tile_origins(eff, tile_size=TILE_SIZE, stride=TILE_STRIDE)
        assert origins[0] == 0, f"First origin must be 0 for length={length}"
        assert origins[-1] == eff - TILE_SIZE, f"Last origin must align to right edge for length={length}"
        covered = np.zeros(eff, dtype=np.int32)
        for o in origins:
            assert 0 <= o <= eff - TILE_SIZE, f"Origin {o} out of bounds for eff={eff}"
            covered[o : o + TILE_SIZE] += 1
        assert int(covered.min()) >= 1, f"Uncovered pixel at length={length}"
        # Ensure stride progression never skips pixels
        for a, b in zip(origins, origins[1:]):
            assert 0 < b - a <= TILE_STRIDE, f"Gap {b - a} exceeds stride {TILE_STRIDE}"
        checked += 1
    return checked


def check_validation_boundaries() -> int:
    """Verify every upload and decode boundary precondition."""
    cases = 0
    # Empty rejected
    try:
        validate_upload_metadata("a.jpg", "image/jpeg", b"")
        raise AssertionError("Empty bytes must be rejected")
    except InputValidationError:
        cases += 1

    # Exact max allowed, max+1 rejected
    validate_upload_metadata("a.jpg", "image/jpeg", b"x" * MAX_FILE_SIZE_BYTES)
    cases += 1
    try:
        validate_upload_metadata("a.jpg", "image/jpeg", b"x" * (MAX_FILE_SIZE_BYTES + 1))
        raise AssertionError("Oversized payload must be rejected")
    except InputValidationError:
        cases += 1

    # Disallowed extensions and MIME types rejected
    for fn, mime in [("a.pdf", "application/pdf"), ("a.bmp", "image/bmp"), ("a.jpg", "text/plain")]:
        try:
            validate_upload_metadata(fn, mime, b"1234")
            raise AssertionError(f"Disallowed ({fn}, {mime}) must be rejected")
        except InputValidationError:
            cases += 1

    # Corrupt bytes rejected
    try:
        decode_and_validate_image(b"not-an-image")
        raise AssertionError("Corrupt bytes must be rejected")
    except InputValidationError:
        cases += 1

    # Dimension boundaries: 31 rejected, 32 accepted, 4096 accepted, 4097 rejected
    for w, h, should_pass in [
        (31, 32, False),
        (32, 31, False),
        (32, 32, True),
        (4096, 32, True),
        (4097, 32, False),
    ]:
        payload = _img_bytes(w, h, "PNG")
        if should_pass:
            img, fmt = decode_and_validate_image(payload)
            assert fmt == "PNG" and img.size == (w, h)
        else:
            try:
                decode_and_validate_image(payload)
                raise AssertionError(f"Dimensions {w}x{h} should fail")
            except InputValidationError:
                pass
        cases += 1

    # Padding + normalization invariants
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    dct = np.ones((104, 128), dtype=np.int64)
    rgb_pad, dct_pad = pad_to_min_tile(rgb, dct, tile_size=TILE_SIZE)
    assert rgb_pad.shape == (512, 512, 3) and dct_pad.shape == (512, 512)
    chw = normalize_rgb_chw(rgb_pad)
    assert chw.shape == (3, 512, 512) and chw.dtype == np.float32
    cases += 2
    return cases


def check_honest_gating_and_api_contract() -> int:
    """Verify honest 503 gating, 400-before-503 precedence, visuals, and notebook parity."""
    tmp = Path("/tmp/doctamper_verify_empty")
    tmp.mkdir(parents=True, exist_ok=True)
    checks = 0

    # Direct model loader refuses missing weights honestly
    try:
        load_dtd_model("dtd_vn_finetuned", checkpoints_dir=tmp / "none", upstream_dir=tmp / "none")
        raise AssertionError("load_dtd_model must refuse when weights are missing")
    except ModelNotReadyError as exc:
        assert len(exc.missing_items) > 0
        checks += 1

    # FastAPI route contract
    app = create_app(checkpoints_dir=tmp / "none", upstream_dir=tmp / "none")
    client = TestClient(app)

    # 1. Invalid extension -> HTTP 400 even without weights
    r400 = client.post(
        "/api/inspect",
        files={"file": ("doc.pdf", b"%PDF", "application/pdf")},
        data={"checkpoint_id": "dtd_vn_finetuned"},
    )
    assert r400.status_code == 400
    checks += 1

    # 2. Valid JPEG without weights -> HTTP 503 with missing requirements and zero fake mask
    jpg = _img_bytes(128, 128, "JPEG")
    r503 = client.post(
        "/api/inspect",
        files={"file": ("valid.jpg", jpg, "image/jpeg")},
        data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.55"},
    )
    assert r503.status_code == 503
    body = r503.json()
    assert body["error"] == "model_not_ready"
    assert "mask_png_b64" not in body and "overlay_png_b64" not in body
    assert len(body["missing_requirements"]) > 0
    checks += 1

    # 3. Render visuals exact pixel dimensions
    rgb = np.full((64, 96, 3), 220, dtype=np.uint8)
    prob = np.zeros((64, 96), dtype=np.float32)
    prob[:32, :48] = 0.9
    for b64 in render_forensic_visuals(rgb, prob, threshold=0.5, overlay_alpha=0.55):
        decoded = Image.open(BytesIO(base64.b64decode(b64)))
        assert decoded.size == (96, 64)
    checks += 1

    # 4. Experiments data verbatim parity against official run artifacts & repro notebook
    run_metrics = REPO_ROOT / "results" / "vietnam" / "dtd" / "run_01_dtd_cltd_weighted" / "metrics"
    ft_csv = (run_metrics / "exp2_finetuned_metrics.csv").read_text(encoding="utf-8")
    fpr_csv = (run_metrics / "fpr_originals.csv").read_text(encoding="utf-8")
    repro_nb = json.dumps(json.loads((REPO_ROOT / "notebooks" / "recreate_dtd.ipynb").read_text()))
    assert EXPERIMENTS_DATA["vn_comparison"][0]["finetuned"]["f1"] == 0.6835 and "0.683539" in ft_csv
    assert EXPERIMENTS_DATA["vn_clean_fpr"]["image_level_fpr_percent_gt_01pct"] == 9.94 and "9.93865" in fpr_csv
    assert EXPERIMENTS_DATA["reproduction_cvpr2023"]["table3"][2]["tampered_iou"] == 0.8287 and "0.828728" in repro_nb
    assert len(CHECKPOINTS) == 2
    checks += 1

    return checks


def main() -> None:
    tile_count = check_exhaustive_tiling()
    val_count = check_validation_boundaries()
    api_count = check_honest_gating_and_api_contract()
    print(
        f"PASS: exhaustive tiling over {tile_count} lengths [32..4096], "
        f"{val_count} validation/padding boundary checks, and {api_count} honest-gating/API/notebook checks."
    )


if __name__ == "__main__":
    main()
