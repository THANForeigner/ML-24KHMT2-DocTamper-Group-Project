# DTD Standalone Model Adapter

- `model.py`: Builds `seg_dtd` from upstream `qcf-568/DocTamper` with all 5 PyTorch 2.x / `timm` / `swins` compatibility patches.
- `preprocessing.py`: Extracts synchronized RGB, Y-channel DCT coefficients (clipped to [0, 20]), and 8x8 quantization table via `jpegio`. Non-JPEG inputs (PNG) are re-encoded in-memory to JPEG QF=100.
- `adapter.py`: Implements `DTDAdapter` with `load(checkpoint_path, device)` and `predict_proba(image_bytes) -> np.ndarray` (float32 HxW in [0,1]). Supports non-square/large images via 8x8-aligned sliding window (512x512, stride 384).
