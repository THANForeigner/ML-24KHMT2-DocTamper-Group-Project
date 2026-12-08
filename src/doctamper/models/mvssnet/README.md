# MVSS-Net Standalone Inference Adapter

Standalone adapter for **MVSS-Net** (Dong et al., IEEE TPAMI 2022, `dong03/MVSS-Net`) compliant with `docs/experiment_protocol.md`.

## Inputs & Outputs
- **Input:** Raw JPG or PNG image bytes (RGB-only; no JPEG/DCT extraction required).
- **Output:** `np.ndarray` of shape `(H, W)`, dtype `float32`, finite, values in `[0, 1]`.
- **Large / non-square images:** Handled via sliding window (`512×512`, `stride=384`) with reflect padding and probability averaging before thresholding.

## Usage
```python
from pathlib import Path
from doctamper.models.mvssnet import MVSSNetAdapter

adapter = MVSSNetAdapter(repo_dir="external/MVSS-Net").load(
    checkpoint_path="checkpoints/mvssnet/best.pth",
    device="cuda",
)
prob_map = adapter.predict_proba(Path("sample.jpg").read_bytes())
```
