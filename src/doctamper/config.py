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

# Explicit input contract (see app/README.md)
ALLOWED_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
ALLOWED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DIMENSION = 4096
MIN_DIMENSION = 32
TILE_SIZE = 512
TILE_STRIDE = 384  # 128 px overlap for images larger than 512x512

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
    name: str
    short_name: str
    filename: str
    description: str
    training_domain: str
    expected_sha256: str | None
    selection_note: str
    val_summary: str
    test_summary: str


CHECKPOINTS: dict[str, CheckpointSpec] = {
    "dtd_vn_finetuned": CheckpointSpec(
        id="dtd_vn_finetuned",
        name="DTD Fine-tuned · Tiếng Việt",
        short_name="DTD Fine-tuned (VN)",
        filename="best_dtd_vn.pth",
        description=(
            "Mô hình DTD (CVPR 2023) được fine-tune 30 epoch trên tập VN-DocTampered "
            "(2.973 mẫu train, chọn checkpoint tốt nhất trên 819 mẫu val tại epoch 27)."
        ),
        training_domain="VN-DocTampered (Generation, CopyMove, Splicing)",
        expected_sha256=None,
        selection_note="Chọn theo Val F1 tốt nhất (Epoch 27 · Val F1 = 0.7016, Val IoU = 0.5404).",
        val_summary="Val F1 0.7016 · Val IoU 0.5404",
        test_summary="Test F1 0.6915 · Test IoU 0.5285 (815 ảnh VN)",
    ),
    "dtd_pretrained": CheckpointSpec(
        id="dtd_pretrained",
        name="DTD Pretrained · Gốc CVPR 2023",
        short_name="DTD Pretrained (Gốc)",
        filename="dtd_doctamper.pth",
        description=(
            "Trọng số chính thức từ tác giả DocTamper (CVPR 2023), huấn luyện trên "
            "DocTamperV1. Dùng làm baseline zero-shot khi đối chiếu trên tài liệu tiếng Việt."
        ),
        training_domain="DocTamperV1 (chính thức CVPR 2023)",
        expected_sha256="81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1",
        selection_note="Trọng số phát hành chính thức, xác minh SHA-256 trên 50.000 ảnh DocTamperV1.",
        val_summary="TestingSet QF=75 IoU 0.8287 · F1 0.7925",
        test_summary="Zero-shot VN: Test F1 0.3900 · Test IoU 0.2422",
    ),
}
