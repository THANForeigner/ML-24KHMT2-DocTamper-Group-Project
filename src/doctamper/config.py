"""Explicit configuration, input limits, and checkpoint metadata for DocTamper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINTS_DIR = Path(
    os.environ.get("DOCTAMPER_CHECKPOINTS_DIR", REPO_ROOT / "checkpoints")
)
DEFAULT_UPSTREAM_DIR = Path(
    os.environ.get("DOCTAMPER_UPSTREAM_DIR", REPO_ROOT / "external" / "DocTamper")
)
DEFAULT_RESULTS_DIR = Path(
    os.environ.get("DOCTAMPER_RESULTS_DIR", REPO_ROOT / "results")
)

# Official completed DTD run on Vietnam Document Forgery V02
OFFICIAL_DTD_MODEL_ID = "dtd"
OFFICIAL_DTD_RUN_ID = "run_01_dtd_cltd_weighted"
OFFICIAL_DTD_RUN_DIR = DEFAULT_RESULTS_DIR / "vietnam" / OFFICIAL_DTD_MODEL_ID / OFFICIAL_DTD_RUN_ID

# Explicit input contract (see app/README.md & docs/experiment_protocol.md)
ALLOWED_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DIMENSION = 4096
MIN_DIMENSION = 32
TILE_SIZE = 512
TILE_STRIDE = 384  # 128 px overlap for images larger than 512x512
NON_JPEG_QUALITY = 100

# Normalization matching VNDocTamperDataset and official DTD evaluation
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DCT_CLIP_MAX = 20

UPSTREAM_COMMIT = "2d53389932f72941575adbb595377955d366881c"
UPSTREAM_REPO_URL = "https://github.com/qcf-568/DocTamper"

BACKBONE_FILES = {
    "vph_imagenet.pt": {
        "sha256": "f4e99cbcbd5f17a0004278a57e3ff199a0de7189345d7e6924e104710d602898",
        "description": "Pretrained VPH (DCT-stream) backbone weights",
    },
    "swin_imagenet.pt": {
        "sha256": "1436a2d793dbbb74c9578a68e52d0e7deaa3f305560a34d287a8e4edc866b245",
        "description": "Pretrained Swin Transformer (RGB-stream) backbone weights",
    },
}


@dataclass(frozen=True)
class CheckpointSpec:
    id: str
    model_id: str
    run_id: str | None
    name: str
    short_name: str
    filename: str
    candidate_relpaths: tuple[str, ...]
    description: str
    training_domain: str
    expected_sha256: str | None
    recommended_threshold: float
    common_threshold: float
    selection_note: str
    val_summary: str
    test_summary: str


CHECKPOINTS: dict[str, CheckpointSpec] = {
    "dtd_vn_finetuned": CheckpointSpec(
        id="dtd_vn_finetuned",
        model_id="dtd",
        run_id="run_01_dtd_cltd_weighted",
        name="DTD Fine-tuned · Tiếng Việt (run_01)",
        short_name="DTD Fine-tuned (VN · CLTD)",
        filename="best.pth",
        candidate_relpaths=(
            "dtd/run_01_dtd_cltd_weighted/best.pth",
            "dtd/best.pth",
            "best.pth",
            "best_dtd_vn.pth",
        ),
        description=(
            "Mô hình DTD (CVPR 2023) hoàn chỉnh theo MODEL_TEST_PROTOCOL: fine-tune 30 epoch "
            "với CLTD (T=350) + WeightedRandomSampler trên Vietnam Document Forgery V02 "
            "(2.973 train · 819 val · 815 test, seed=42)."
        ),
        training_domain="Vietnam Document Forgery V02 (Generation, CopyMove, Splicing)",
        expected_sha256="e431e5711eead01cc95032912882746d93a886fe033a27d774ea0e8bb67f7c25",
        recommended_threshold=0.30,
        common_threshold=0.50,
        selection_note=(
            "Chọn theo Val pixel micro-F1 cao nhất (Epoch 21/30 · Val F1 = 0.7124, "
            "Val IoU = 0.5532 · ngưỡng tối ưu Val = 0.30)."
        ),
        val_summary="Val F1 0.7124 · Val IoU 0.5532 (Epoch 21)",
        test_summary="Test F1 0.6835 · Test IoU 0.5192 · AUROC 0.8208 (815 ảnh VN)",
    ),
    "dtd_pretrained": CheckpointSpec(
        id="dtd_pretrained",
        model_id="dtd",
        run_id=None,
        name="DTD Pretrained · Gốc CVPR 2023",
        short_name="DTD Pretrained (Gốc)",
        filename="dtd_doctamper.pth",
        candidate_relpaths=(
            "dtd/dtd_doctamper.pth",
            "dtd_doctamper.pth",
        ),
        description=(
            "Trọng số chính thức từ tác giả DocTamper (CVPR 2023), huấn luyện trên "
            "DocTamperV1. Dùng làm baseline zero-shot khi đối chiếu trên tài liệu tiếng Việt."
        ),
        training_domain="DocTamperV1 (chính thức CVPR 2023)",
        expected_sha256="81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1",
        recommended_threshold=0.50,
        common_threshold=0.50,
        selection_note="Trọng số phát hành chính thức, xác minh SHA-256 trên 50.000 ảnh DocTamperV1.",
        val_summary="TestingSet QF=75 IoU 0.8287 · F1 0.7925",
        test_summary="Zero-shot VN: Test F1 0.3900 · Test IoU 0.2422 · Image FPR 12.52%",
    ),
}
