"""Model availability diagnostics, SHA-256 checks, and adapter loading for DocTamper."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
from typing import Any

from .config import (
    BACKBONE_FILES,
    CHECKPOINTS,
    CheckpointSpec,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_UPSTREAM_DIR,
    TILE_SIZE,
    TILE_STRIDE,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO_URL,
)
from .models.base import ForgeryModelAdapter
from .models.registry import get_or_load_adapter


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested but required weights or packages are missing."""

    def __init__(self, message: str, missing_items: list[str]):
        super().__init__(message)
        self.missing_items = missing_items


@dataclass
class CheckpointStatus:
    id: str
    model_id: str
    run_id: str | None
    name: str
    short_name: str
    filename: str
    description: str
    training_domain: str
    recommended_threshold: float
    common_threshold: float
    selection_note: str
    val_summary: str
    test_summary: str
    ready: bool
    checkpoint_present: bool
    checkpoint_path: str
    checkpoint_sha256: str | None
    expected_sha256: str | None
    sha256_verified: bool | None
    missing_requirements: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


@lru_cache(maxsize=32)
def compute_sha256(path_str: str, mtime_ns: int, size: int) -> str:
    """Compute SHA-256 of a local weight file (cached by path, mtime, size)."""
    hasher = hashlib.sha256()
    with open(path_str, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _safe_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return compute_sha256(str(path), stat.st_mtime_ns, stat.st_size)


def resolve_checkpoint_path(
    spec: CheckpointSpec,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
) -> tuple[Path, bool]:
    """Locate a checkpoint file across canonical and legacy paths beneath checkpoints_dir."""
    for rel in spec.candidate_relpaths:
        candidate = checkpoints_dir / rel
        if candidate.is_file():
            return candidate, True
    # Default canonical target shown in setup instructions when absent
    default_rel = spec.candidate_relpaths[0] if spec.candidate_relpaths else spec.filename
    return checkpoints_dir / default_rel, False


def resolve_backbone_path(
    filename: str,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
) -> tuple[Path, bool]:
    """Locate a pretrained backbone file in checkpoints/ or checkpoints/dtd/."""
    for candidate in (checkpoints_dir / filename, checkpoints_dir / "dtd" / filename):
        if candidate.is_file():
            return candidate, True
    return checkpoints_dir / filename, False


def get_runtime_diagnostics(
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> dict[str, Any]:
    """Inspect installed ML dependencies, upstream DTD source, and backbone weights."""
    packages = {
        "torch": _module_available("torch"),
        "jpegio": _module_available("jpegio"),
        "timm": _module_available("timm"),
        "segmentation_models_pytorch": _module_available("segmentation_models_pytorch"),
    }

    device = "unavailable"
    cuda_available = False
    torch_version = None
    if packages["torch"]:
        import torch  # type: ignore

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        device = "cuda" if cuda_available else "cpu"

    upstream_dtd_file = upstream_dir / "models" / "dtd.py"
    upstream_present = upstream_dtd_file.is_file()

    backbones: dict[str, dict[str, Any]] = {}
    for filename, meta in BACKBONE_FILES.items():
        path, present = resolve_backbone_path(filename, checkpoints_dir=checkpoints_dir)
        backbones[filename] = {
            "present": present,
            "path": str(path),
            "expected_sha256": meta["sha256"],
            "description": meta["description"],
        }

    return {
        "packages": packages,
        "device": device,
        "cuda_available": cuda_available,
        "torch_version": torch_version,
        "upstream_dir": str(upstream_dir),
        "upstream_dtd_present": upstream_present,
        "upstream_repo_url": UPSTREAM_REPO_URL,
        "upstream_commit": UPSTREAM_COMMIT,
        "checkpoints_dir": str(checkpoints_dir),
        "backbones": backbones,
    }


def inspect_checkpoint_status(
    spec: CheckpointSpec,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> CheckpointStatus:
    """Return full readiness and missing-requirement diagnostics for one checkpoint."""
    diag = get_runtime_diagnostics(checkpoints_dir=checkpoints_dir, upstream_dir=upstream_dir)
    ckpt_path, ckpt_present = resolve_checkpoint_path(spec, checkpoints_dir=checkpoints_dir)

    missing: list[str] = []
    for pkg_name, ok in diag["packages"].items():
        if not ok:
            missing.append(f"Thư viện Python: {pkg_name}")

    if not diag["upstream_dtd_present"]:
        missing.append(
            f"Mã nguồn upstream DTD: {upstream_dir / 'models' / 'dtd.py'} "
            f"(clone {UPSTREAM_REPO_URL} @ {UPSTREAM_COMMIT[:8]})"
        )

    for bname, binfo in diag["backbones"].items():
        bpath = Path(binfo["path"])
        if not binfo["present"]:
            missing.append(f"Trọng số backbone: {bpath}")
        else:
            bsha = _safe_sha256(bpath)
            expected_bsha = binfo.get("expected_sha256")
            if expected_bsha and bsha != expected_bsha:
                missing.append(
                    f"Sai mã kiểm tra SHA-256 backbone: {bpath} "
                    f"(nhận {(bsha or '')[:12]}…, kỳ vọng {str(expected_bsha)[:12]}…)"
                )

    actual_sha = _safe_sha256(ckpt_path) if ckpt_present else None
    sha_verified: bool | None = None
    if actual_sha is not None and spec.expected_sha256 is not None:
        sha_verified = actual_sha == spec.expected_sha256

    if not ckpt_present:
        missing.append(f"Trọng số checkpoint: {ckpt_path}")
    elif sha_verified is False:
        missing.append(
            f"Sai mã kiểm tra SHA-256 checkpoint: {ckpt_path} "
            f"(nhận {(actual_sha or '')[:12]}…, kỳ vọng {str(spec.expected_sha256)[:12]}…)"
        )

    return CheckpointStatus(
        id=spec.id,
        model_id=spec.model_id,
        run_id=spec.run_id,
        name=spec.name,
        short_name=spec.short_name,
        filename=ckpt_path.name if ckpt_present else spec.filename,
        description=spec.description,
        training_domain=spec.training_domain,
        recommended_threshold=spec.recommended_threshold,
        common_threshold=spec.common_threshold,
        selection_note=spec.selection_note,
        val_summary=spec.val_summary,
        test_summary=spec.test_summary,
        ready=len(missing) == 0,
        checkpoint_present=ckpt_present,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=actual_sha,
        expected_sha256=spec.expected_sha256,
        sha256_verified=sha_verified,
        missing_requirements=missing,
    )


def list_checkpoint_statuses(
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> list[CheckpointStatus]:
    return [
        inspect_checkpoint_status(spec, checkpoints_dir=checkpoints_dir, upstream_dir=upstream_dir)
        for spec in CHECKPOINTS.values()
    ]


def load_dtd_adapter(
    checkpoint_id: str,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> tuple[ForgeryModelAdapter, CheckpointStatus, str]:
    """Load and cache the standardized ForgeryModelAdapter (DTDAdapter) via Model Registry."""
    if checkpoint_id not in CHECKPOINTS:
        raise ValueError(f"Checkpoint không hợp lệ: '{checkpoint_id}'.")

    spec = CHECKPOINTS[checkpoint_id]
    status = inspect_checkpoint_status(spec, checkpoints_dir=checkpoints_dir, upstream_dir=upstream_dir)
    if not status.ready:
        raise ModelNotReadyError(
            f"Checkpoint '{spec.name}' chưa sẵn sàng để chạy inference thật.",
            missing_items=status.missing_requirements,
        )

    import torch  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Resolve folder containing backbone weights (supports checkpoints/ or checkpoints/dtd/)
    vph_path, _ = resolve_backbone_path("vph_imagenet.pt", checkpoints_dir=checkpoints_dir)
    backbone_dir = vph_path.parent

    adapter = get_or_load_adapter(
        model_id=spec.model_id,
        checkpoint_path=status.checkpoint_path,
        device=device,
        repo_dir=upstream_dir,
        checkpoints_dir=backbone_dir,
        tile_size=TILE_SIZE,
        stride=TILE_STRIDE,
    )
    return adapter, status, device


def load_dtd_model(
    checkpoint_id: str,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> tuple[Any, CheckpointStatus, str]:
    """Backward-compatible helper returning the underlying PyTorch nn.Module via DTDAdapter."""
    adapter, status, device = load_dtd_adapter(
        checkpoint_id=checkpoint_id,
        checkpoints_dir=checkpoints_dir,
        upstream_dir=upstream_dir,
    )
    return getattr(adapter, "model", adapter), status, device
