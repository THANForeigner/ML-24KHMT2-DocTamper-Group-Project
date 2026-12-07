# Research documentation

Create these documents as the corresponding team work becomes available:

- `paper_analysis.md`: problem, related work, model, objectives, equations,
  reported findings, and limitations, with citations.
- `code_walkthrough.md`: execution flow, RGB/DCT inputs, preprocessing, model
  loading, training, inference, outputs, and changes from upstream.
- `experiment_protocol.md`: dataset versions, fixed splits and leakage checks,
  validation-based checkpoint selection, seeds, environments, metrics, and
  fair comparison conditions.
- `metrics_robustness_error_analysis.md`: Lab 3 metric reconciliation,
  reproduction and Vietnamese pipeline verification, JPEG robustness analysis,
  and failure/error analysis for DTD.

The experiment protocol should distinguish:

1. Official DTD weights evaluated on the original DocTamper evaluation sets.
2. Official DTD weights evaluated on the fixed Vietnamese test set.
3. Vietnamese fine-tuned weights evaluated on that same test set.

Use identical evaluation preprocessing and metric aggregation for comparisons
between 2 and 3. Reproduction metrics follow the original evaluation protocol;
Vietnamese metrics currently aggregate pixel counts globally. Do not treat these
aggregation schemes as interchangeable.

Validate the Vietnamese notebook's CLTD worker updates and schedule before
claiming the described curriculum was executed. Record deviations from the
paper. Evaluate both checkpoints for JPEG robustness when making comparative
claims; choose thresholds using validation, not test results. Clean originals
are used only for human visual reference and leakage audits, not as model inputs.

The repository supports both model improvement and a website. The assignment
asks for exactly one primary direction in Section 3.4; identify that direction
in the submission and explain the supporting role of the other work.
