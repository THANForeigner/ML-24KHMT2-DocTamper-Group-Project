"""Standalone DTD model builder with PyTorch 2.6+, timm, and smp compatibility patches."""

from __future__ import annotations

import __main__
import contextlib
import inspect
import os
from pathlib import Path
import sys
from typing import Any


def _apply_timm_aliases() -> None:
    """Alias timm.models.layers -> timm.layers for upstream DocTamper compatibility."""
    import timm.layers as timm_layers  # type: ignore

    sys.modules["timm.models.layers"] = timm_layers
    sys.modules["timm.models.layers.drop"] = timm_layers


@contextlib.contextmanager
def _upstream_load_compat(checkpoints_dir: Path | None):
    """Context manager providing safe in-memory patches while instantiating upstream seg_dtd.

    Handles:
      1. CWD switched to checkpoints_dir when backbone files live there.
      2. PyTorch 2.6+ torch.load default weights_only=True breaking pickled vph/swin backbones.
      3. Newer segmentation_models_pytorch removing/changing use_batchnorm keyword args.
    """
    import torch  # type: ignore

    orig_torch_load = torch.load
    prev_cwd = Path.cwd()

    def _compat_torch_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("map_location", "cpu")
        kwargs.setdefault("weights_only", False)
        if isinstance(f, (str, Path)) and checkpoints_dir is not None:
            candidate = Path(f)
            if not candidate.is_file():
                alt = checkpoints_dir / candidate.name
                if alt.is_file():
                    f = str(alt)
        return orig_torch_load(f, *args, **kwargs)

    # Guard smp decoder/block kwargs if newer segmentation_models_pytorch dropped use_batchnorm
    smp_patches: list[tuple[Any, str, Any]] = []
    try:
        import segmentation_models_pytorch as smp  # type: ignore
        import segmentation_models_pytorch.base.modules  # type: ignore  # noqa: F401

        for owner_path in (
            ("base", "modules", "Conv2dReLU"),
            ("decoders", "fpn", "decoder", "FPNDecoder"),
            ("decoders", "unet", "decoder", "UnetDecoder"),
        ):
            obj: Any = smp
            for part in owner_path[:-1]:
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            cls = getattr(obj, owner_path[-1], None) if obj is not None else None
            if cls is not None and hasattr(cls, "__init__"):
                sig = inspect.signature(cls.__init__)
                if "use_batchnorm" not in sig.parameters and not any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    orig_init = cls.__init__
                    accepts_use_norm = "use_norm" in sig.parameters

                    def _make_patched(fn: Any, has_use_norm: bool):
                        def _wrapped(self: Any, *a: Any, **kw: Any) -> Any:
                            if "use_batchnorm" in kw:
                                use_bn = kw.pop("use_batchnorm")
                                if has_use_norm and "use_norm" not in kw:
                                    kw["use_norm"] = "batchnorm" if use_bn else False
                            return fn(self, *a, **kw)

                        return _wrapped

                    cls.__init__ = _make_patched(orig_init, accepts_use_norm)
                    smp_patches.append((cls, "__init__", orig_init))
    except Exception:
        pass

    torch.load = _compat_torch_load  # type: ignore[assignment]
    try:
        if checkpoints_dir is not None and checkpoints_dir.is_dir():
            os.chdir(checkpoints_dir)
        yield
    finally:
        os.chdir(prev_cwd)
        torch.load = orig_torch_load  # type: ignore[assignment]
        for target, attr, orig in smp_patches:
            setattr(target, attr, orig)


def build_dtd_model(
    repo_dir: str | Path = "external/DocTamper",
    checkpoints_dir: str | Path | None = None,
) -> Any:
    """Instantiate upstream DTD (seg_dtd('', 2)) with all compatibility patches applied."""
    import torch.nn as nn  # type: ignore

    _apply_timm_aliases()

    repo_path = Path(repo_dir)
    for p in (str(repo_path), str(repo_path / "models")):
        if p not in sys.path and os.path.exists(p):
            sys.path.insert(0, p)

    import models.swins as swins  # type: ignore

    for k, v in vars(swins).items():
        if not k.startswith("_") and not hasattr(__main__, k):
            setattr(__main__, k, v)

    from models.dtd import seg_dtd  # type: ignore

    ckpt_dir_path = Path(checkpoints_dir) if checkpoints_dir is not None else None
    with _upstream_load_compat(ckpt_dir_path):
        model = seg_dtd("", 2)

    for module in model.modules():
        if isinstance(module, nn.GELU) and not hasattr(module, "approximate"):
            module.approximate = "none"
        if type(module).__name__ == "DropPath" and not hasattr(module, "scale_by_keep"):
            module.scale_by_keep = True

    return model
