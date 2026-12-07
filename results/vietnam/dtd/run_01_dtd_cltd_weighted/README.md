# Run Provenance — DTD (run_01_dtd_cltd_weighted)

- **Model ID:** `dtd`
- **Run ID:** `run_01_dtd_cltd_weighted`
- **Status:** `completed`
- **Seed:** `42`
- **Upstream Commit:** `2d53389932f72941575adbb595377955d366881c`
- **Manifest SHA-256:** `a06551bb0067fa94e0b70e33cccc8ac30df92f55845dea27ff05b05c52181bbc`
- **Best Checkpoint SHA-256:** `e431e5711eead01cc95032912882746d93a886fe033a27d774ea0e8bb67f7c25`
- **GPU:** `Tesla T4`

## Limitations & Notes
- Donor leakage for Splicing cannot be verified because donor document metadata is not available in Vietnam Document Forgery V02.
- Non-JPEG (PNG) uploads are re-encoded in-memory to JPEG QF=100 so that DCT/Q-table inputs remain valid for the FPH branch.
- Large/non-square images use sliding window (512x512, stride=384) aligned to an 8x8 DCT block grid.
