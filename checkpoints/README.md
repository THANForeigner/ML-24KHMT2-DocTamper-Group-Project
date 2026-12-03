# Checkpoints

Store weights on Drive or another persistent artifact host, not in Git.

Both notebooks require these official files:

- `dtd_doctamper.pth`
- `vph_imagenet.pt`
- `swin_imagenet.pt`

Use the official sources referenced by the reproduction notebook, which contains
download IDs, expected sizes, and SHA-256 checks. Its default location is
`MyDrive/DocTamper/assets/`; the Vietnamese notebook expects weights beneath
`MyDrive/DTD_VN_Project/` (prefer `weights/`). Load only trusted checkpoints.

The Vietnamese notebook produces `best_dtd_vn.pth` and `last_dtd_vn.pth`.
Its current last checkpoint does not include optimizer, scheduler, scaler, or
random-generator states, so it is not a complete training-resume checkpoint.

For each shared fine-tuned checkpoint, record its download URL, SHA-256,
experiment run ID, dataset version, source-code commit, epoch, and validation
selection metric. Add actual links when the artifacts are published.
