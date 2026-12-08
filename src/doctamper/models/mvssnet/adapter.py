"""Standalone MVSS-Net (TPAMI 2022) ForgeryModelAdapter."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Optional, Tuple

import numpy as np

try:
    from ..base import ForgeryModelAdapter, validate_probability_map
    from .model import build_mvssnet_model
    from .preprocessing import decode_rgb_image, prepare_rgb_tensor
except ImportError:  # pragma: no cover - standalone execution inside models/mvssnet/
    from doctamper.models.base import ForgeryModelAdapter, validate_probability_map  # type: ignore
    from model import build_mvssnet_model  # type: ignore
    from preprocessing import decode_rgb_image, prepare_rgb_tensor  # type: ignore


class MVSSNetAdapter(ForgeryModelAdapter):
    """Inference adapter for MVSS-Net fine-tuned on Vietnam Document Forgery V02."""

    model_id: str = "mvssnet"

    def __init__(
        self,
        repo_dir: str | Path = "external/MVSS-Net",
        tile_size: int = 512,
        stride: int = 384,
        use_amp: bool = False,
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.use_amp = bool(use_amp)
        self.model: Any = None
        self.device: Any = None

    def load(self, checkpoint_path: str | Path, device: str = "cuda") -> "MVSSNetAdapter":
        """Load MVSS-Net weights onto target device (FP32 default) and switch to eval mode."""
        import torch  # type: ignore

        ckpt_path = Path(checkpoint_path)
        self.device = torch.device(
            device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.model = build_mvssnet_model(
            repo_dir=self.repo_dir,
            pretrained_base=False,
        ).to(self.device)

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        return self

    def _infer_tile(self, img_tile: np.ndarray) -> np.ndarray:
        import torch  # type: ignore

        img_t = prepare_rgb_tensor(img_tile).to(self.device)
        with torch.no_grad():
            if self.use_amp and self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    _, seg_logits = self.model(img_t)
            else:
                _, seg_logits = self.model(img_t)
            probs = torch.sigmoid(seg_logits.float())[0, 0].cpu().numpy().astype(np.float32)
        return probs

    def predict_with_metadata(self, image_bytes: bytes) -> Tuple[np.ndarray, dict[str, Any]]:
        """Run MVSS-Net inference and return validated (prob_map, metadata)."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load(checkpoint_path, device) first.")

        t_pre0 = time.perf_counter()
        img_rgb, meta = decode_rgb_image(image_bytes)
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0
        h, w = img_rgb.shape[:2]

        t_mod0 = time.perf_counter()
        if h == self.tile_size and w == self.tile_size:
            prob_full = self._infer_tile(img_rgb)
            tiles_evaluated = 1
        else:
            target_h = max(self.tile_size, h)
            target_w = max(self.tile_size, w)
            pad_h = target_h - h
            pad_w = target_w - w
            if pad_h > 0 or pad_w > 0:
                img_pad = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            else:
                img_pad = img_rgb

            H, W = img_pad.shape[:2]
            ys = list(range(0, max(1, H - self.tile_size + 1), self.stride))
            xs = list(range(0, max(1, W - self.tile_size + 1), self.stride))
            if ys[-1] != H - self.tile_size:
                ys.append(H - self.tile_size)
            if xs[-1] != W - self.tile_size:
                xs.append(W - self.tile_size)

            prob_acc = np.zeros((H, W), dtype=np.float32)
            cnt_acc = np.zeros((H, W), dtype=np.float32)
            tiles_evaluated = 0
            for y in sorted(set(ys)):
                for x in sorted(set(xs)):
                    p_tile = self._infer_tile(
                        img_pad[y : y + self.tile_size, x : x + self.tile_size]
                    )
                    prob_acc[y : y + self.tile_size, x : x + self.tile_size] += p_tile
                    cnt_acc[y : y + self.tile_size, x : x + self.tile_size] += 1.0
                    tiles_evaluated += 1

            prob_full = (prob_acc / np.maximum(cnt_acc, 1.0))[:h, :w].astype(np.float32)

        model_ms = (time.perf_counter() - t_mod0) * 1000.0
        prob_full = validate_probability_map(
            np.clip(prob_full, 0.0, 1.0).astype(np.float32),
            expected_shape=(h, w),
        )
        full_meta = {
            **meta,
            "rgb": img_rgb,
            "tiles_evaluated": tiles_evaluated,
            "preprocess_ms": preprocess_ms,
            "model_ms": model_ms,
            "device": str(self.device),
        }
        return prob_full, full_meta

    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        """Return tampered probability map (H, W), float32, finite, in [0, 1]."""
        prob_map, _ = self.predict_with_metadata(image_bytes)
        return prob_map

    def predict_with_warning(self, image_bytes: bytes) -> Tuple[np.ndarray, Optional[str]]:
        """Return (prob_map, warning_message); MVSS-Net natively supports both JPG and PNG."""
        prob_map, meta = self.predict_with_metadata(image_bytes)
        return prob_map, meta.get("warning")
