# Experiment results

Copy small, verified artifacts from Drive into a distinct run directory:

```text
reproduction/<run_id>/
vietnam/<run_id>/
```

Keep CSV/JSON metrics, training history, and selected qualitative figures here.
Keep weights and bulk predictions outside Git. Do not overwrite completed runs.

Each run should include a short `README.md` describing dataset version and split
manifest, notebook/code commit, upstream commit, checkpoint hash, environment,
GPU, seed (or explicitly state it was not set), hyperparameters, metric
aggregation, and completion status. Link large external artifacts from it.

The reproduction notebook exports `table3.csv`, `table5.csv`, `table7.csv`,
`runtime.json`, and per-configuration JSON. Separate benchmark artifacts from
complete evaluations.

The Vietnamese notebook exports pretrained and fine-tuned metrics, training
history, JPEG robustness, clean-image false positives, and per-sample IoU.
Keep both model results together when they share a comparison protocol. Current
robustness and false-positive exports cover only the fine-tuned model.

This directory contains no newly generated or verified experimental results.
