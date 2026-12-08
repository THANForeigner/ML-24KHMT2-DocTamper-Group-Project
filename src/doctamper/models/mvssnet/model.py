"""MVSS-Net architecture builder wrapping official dong03/MVSS-Net."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


def build_mvssnet_model(
    repo_dir: str | Path = "external/MVSS-Net",
    backbone: str = "resnet50",
    pretrained_base: bool = False,
    nclass: int = 1,
    sobel: bool = True,
    constrain: bool = True,
    n_input: int = 3,
) -> Any:
    """Instantiate official MVSS-Net without importing deprecated apex utilities."""
    repo_path = Path(repo_dir).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(
            f"MVSS-Net upstream repo not found at {repo_path}. "
            "Clone https://github.com/dong03/MVSS-Net into external/MVSS-Net."
        )

    for p in (str(repo_path), str(repo_path / "models")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from models.mvssnet import get_mvss  # type: ignore

    return get_mvss(
        backbone=backbone,
        pretrained_base=pretrained_base,
        nclass=nclass,
        sobel=sobel,
        constrain=constrain,
        n_input=n_input,
    )
