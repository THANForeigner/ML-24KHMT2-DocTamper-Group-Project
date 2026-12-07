import os
import tempfile
import cv2
import numpy as np
import jpegio as jio
import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_TO_TENSOR = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

def decode_and_extract_jpeg_features(image_bytes: bytes):
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        raise ValueError("Invalid image bytes: empty or non-bytes input.")

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Invalid image bytes: OpenCV failed to decode image.")

    is_jpeg = (len(image_bytes) >= 2 and image_bytes[0] == 0xFF and image_bytes[1] == 0xD8)
    policy = "native_jpeg"
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        tmp_path = tf.name
        if is_jpeg:
            tf.write(image_bytes)
        else:
            policy = "non_jpeg_reencoded_qf100"
            ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
            if not ok:
                raise RuntimeError("Failed to re-encode non-JPEG image to JPEG QF=100.")
            tf.write(enc.tobytes())

    try:
        jpeg = jio.read(tmp_path)
        dct = np.clip(np.abs(jpeg.coef_arrays[0]), 0, 20).astype(np.int64)
        qtb = jpeg.quant_tables[0].astype(np.int64)
        if not is_jpeg:
            img_bgr = cv2.imread(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    dct = dct[:h, :w]
    return img_rgb, dct, qtb, {"dct_policy": policy, "orig_h": h, "orig_w": w}

def prepare_tile_tensors(img_rgb_tile: np.ndarray, dct_tile: np.ndarray, qtb: np.ndarray):
    img_t = _TO_TENSOR(img_rgb_tile).unsqueeze(0)
    dct_t = torch.from_numpy(dct_tile.copy()).long().unsqueeze(0)
    qtb_t = torch.from_numpy(qtb.copy()).long().unsqueeze(0).unsqueeze(0)
    return img_t, dct_t, qtb_t
