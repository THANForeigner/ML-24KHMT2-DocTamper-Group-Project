"""Model availability diagnostics and checkpoint loading for DocTamper (DTD)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import Any

from .config import (
    BACKBONE_FILES,
    CHECKPOINTS,
    CheckpointSpec,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_UPSTREAM_DIR,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO_URL,
)


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested but required weights or packages are missing."""

    def __init__(self, message: str, missing_items: list[str]):
        super().__init__(message)
        self.missing_items = missing_items


@dataclass
class CheckpointStatus:
    id: str
    name: str
    short_name: str
    filename: str
    description: str
    training_domain: str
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


@lru_cache(maxsize=16)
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
        path = checkpoints_dir / filename
        present = path.is_file()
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
    ckpt_path = checkpoints_dir / spec.filename
    ckpt_present = ckpt_path.is_file()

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
        if not binfo["present"]:
            missing.append(f"Trọng số backbone: {checkpoints_dir / bname}")

    if not ckpt_present:
        missing.append(f"Trọng số checkpoint: {ckpt_path}")

    actual_sha = _safe_sha256(ckpt_path) if ckpt_present else None
    sha_verified: bool | None = None
    if actual_sha is not None and spec.expected_sha256 is not None:
        sha_verified = actual_sha == spec.expected_sha256

    return CheckpointStatus(
        id=spec.id,
        name=spec.name,
        short_name=spec.short_name,
        filename=spec.filename,
        description=spec.description,
        training_domain=spec.training_domain,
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


_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def load_dtd_model(
    checkpoint_id: str,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    upstream_dir: Path = DEFAULT_UPSTREAM_DIR,
) -> tuple[Any, CheckpointStatus, str]:
    """Load and cache a real DTD model consistent with DTD_VN_Colab_Pipeline.ipynb."""
    if checkpoint_id not in CHECKPOINTS:
        raise ValueError(f"Checkpoint không hợp lệ: '{checkpoint_id}'.")

    spec = CHECKPOINTS[checkpoint_id]
    status = inspect_checkpoint_status(spec, checkpoints_dir=checkpoints_dir, upstream_dir=upstream_dir)
    if not status.ready:
        raise ModelNotReadyError(
            f"Checkpoint '{spec.name}' chưa sẵn sàng để chạy inference thật.",
            missing_items=status.missing_requirements,
        )

    import os
    import torch  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_key = (checkpoint_id, str(checkpoints_dir))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key], status, device

    # Add upstream DocTamper repo to sys.path so `from models.dtd import seg_dtd` resolves.
    for path_entry in (str(upstream_dir), str(upstream_dir / "models")):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)

    # Patch PyTorch 2.6+ weights_only=False compatibility in memory via cwd containing backbones
    # matching VN notebook Cell 6 (`vph_imagenet.pt` and `swin_imagenet.pt` loaded relative to cwd).
    from models.dtd import seg_dtd  # type: ignore

    prev_cwd = Path.cwd()
    try:
        os.chdir(checkpoints_dir)
        model = seg_dtd("", 2).to(device)
    finally:
        os.chdir(prev_cwd)

    ckpt = torch.load(status.checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    _MODEL_CACHE[cache_key] = model
    return model, status, device
