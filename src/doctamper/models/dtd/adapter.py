import os
import numpy as np
import torch
from preprocessing import decode_and_extract_jpeg_features, prepare_tile_tensors
from model import build_dtd_model

class DTDAdapter:
    def __init__(self, repo_dir="/content/DocTamper", tile_size=512, stride=384):
        self.repo_dir = repo_dir
        self.tile_size = tile_size
        self.stride = stride
        self.model = None
        self.device = None

    def load(self, checkpoint_path: str, device="cuda"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.model = build_dtd_model(self.repo_dir).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        return self

    @torch.no_grad()
    def _infer_tile(self, img_tile, dct_tile, qtb):
        img_t, dct_t, qtb_t = prepare_tile_tensors(img_tile, dct_tile, qtb)
        img_t = img_t.to(self.device)
        dct_t = dct_t.to(self.device)
        qtb_t = qtb_t.to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            logits = self.model(img_t, dct_t, qtb_t)
        return torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_proba(self, image_bytes: bytes) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load(checkpoint_path, device) first.")
        img_rgb, dct, qtb, _ = decode_and_extract_jpeg_features(image_bytes)
        h, w = img_rgb.shape[:2]

        if h == self.tile_size and w == self.tile_size:
            return self._infer_tile(img_rgb, dct, qtb)

        target_h = max(self.tile_size, ((h + 7) // 8) * 8)
        target_w = max(self.tile_size, ((w + 7) // 8) * 8)
        pad_h = target_h - h
        pad_w = target_w - w
        if pad_h > 0 or pad_w > 0:
            img_pad = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            dct_pad = np.pad(dct, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        else:
            img_pad, dct_pad = img_rgb, dct

        H, W = img_pad.shape[:2]
        ys = list(range(0, max(1, H - self.tile_size + 1), self.stride))
        xs = list(range(0, max(1, W - self.tile_size + 1), self.stride))
        if ys[-1] != H - self.tile_size:
            ys.append(H - self.tile_size)
        if xs[-1] != W - self.tile_size:
            xs.append(W - self.tile_size)

        prob_acc = np.zeros((H, W), dtype=np.float32)
        cnt_acc = np.zeros((H, W), dtype=np.float32)
        for y in sorted(set(ys)):
            for x in sorted(set(xs)):
                p_tile = self._infer_tile(
                    img_pad[y:y+self.tile_size, x:x+self.tile_size],
                    dct_pad[y:y+self.tile_size, x:x+self.tile_size],
                    qtb
                )
                prob_acc[y:y+self.tile_size, x:x+self.tile_size] += p_tile
                cnt_acc[y:y+self.tile_size, x:x+self.tile_size] += 1.0

        prob_full = (prob_acc / np.maximum(cnt_acc, 1.0))[:h, :w].astype(np.float32)
        return np.clip(prob_full, 0.0, 1.0)
