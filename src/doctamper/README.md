# `src/doctamper` — Shared Evaluation & Inference Toolkit

Shared Stage 1 evaluation code implementing [docs/experiment_protocol.md](../../docs/experiment_protocol.md).

## Modules

- `models/base.py`: `ForgeryModelAdapter` interface (`load`, `predict_proba`, `predict_with_warning`) and `validate_probability_map`.
- `eval/metrics.py`: strict `>` binarization (`mask > 127`, `prob > 0.5`), `PixelConfusion` micro-average metrics, `compute_robustness_delta`.
- `eval/dataset_audit.py`: Step 1 CLI — audits dataset, detects cross-split hash overlap, outputs `vietnam_v02_manifest.csv`, `representative_ids.csv`, `benchmark_ids.csv`.
- `eval/robustness.py`: Step 7 CLI — generates shared independent `QF=90/80/75` JPEG test sets with SHA-256 manifest.
- `eval/eval_suite.py`: Steps 6–8 CLI — runs any `ForgeryModelAdapter` and writes all required CSVs, 5-column qualitative grids, and representative predictions.
- `eval/verify_run.py`: Run verifier CLI — checks schema, row counts, `tp+fp+fn+tn == H*W`, micro-average consistency, robustness delta math, and `.npy` hygiene.

## Quick CLI usage

Run from repo root with `PYTHONPATH=src`:

```bash
# Step 1: Audit dataset & lock manifests
PYTHONPATH=src python3 -m doctamper.eval.dataset_audit \
  --data-dir /path/to/vietnam-v02 --out-dir data

# Step 7 (prep): Generate shared JPEG robustness sets
PYTHONPATH=src python3 -m doctamper.eval.robustness \
  --manifest data/vietnam_v02_manifest.csv \
  --data-dir /path/to/vietnam-v02 \
  --out-dir /path/to/robustness_jpeg

# Steps 6-8: Evaluate a model adapter
PYTHONPATH=src python3 -m doctamper.eval.eval_suite \
  --adapter doctamper.models.dtd.adapter:DTDAdapter \
  --checkpoint checkpoints/dtd/best.pth \
  --device cuda \
  --manifest data/vietnam_v02_manifest.csv \
  --data-dir /path/to/vietnam-v02 \
  --representative-ids data/representative_ids.csv \
  --robustness-dir /path/to/robustness_jpeg \
  --out-dir results/vietnam/dtd/run_01

# Verify submitted run
PYTHONPATH=src python3 -m doctamper.eval.verify_run \
  --run-dir results/vietnam/dtd/run_01
```
