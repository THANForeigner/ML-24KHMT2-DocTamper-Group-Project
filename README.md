# DocTamper - Vietnamese Document Forgery Detection

HCMUS, Introduction to Machine Learning, 24KHMT2 group project.

The project reproduces DTD evaluation on DocTamper, fine-tunes and evaluates
DTD on Vietnamese documents, and provides a React + FastAPI document-forgery
inspection website backed by shared inference code in `src/doctamper/`.

## Project Resources

This section provides the datasets, official model implementation,
pretrained weights, fine-tuned checkpoints, and demonstration video
used in this project.

### 1. Datasets

| Dataset | Purpose | Download |
| --- | --- | --- |
| DocTamper V1 | Reproduction and evaluation of the original DTD model on TestingSet, FCD, and SCD | [Kaggle](https://www.kaggle.com/datasets/dinmkeljiame/doctamper/data) |
| Vietnam Document Forgery V02 | Fine-tuning and evaluation on Vietnamese document images | [Kaggle](https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02) |

The Vietnamese dataset covers three document forgery categories:

- Generation
- Copy-Move
- Splicing

Dataset files are stored outside the Git repository due to their size.
The original train/validation/test splits are preserved to ensure
consistent experimental evaluation.

For detailed dataset preparation instructions, see
[data/README.md](data/README.md).

### 2. Original Model and Research Paper

The project is based on the DTD model introduced in the following paper:

**Towards Robust Tampered Text Detection in Document Image:
New Dataset and New Solution (CVPR 2023)**

| Resource | Link |
| --- | --- |
| Original research paper | [CVPR 2023 Paper](https://openaccess.thecvf.com/content/CVPR2023/html/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_and_CVPR_2023_paper.html) |
| Official DTD implementation | [GitHub Repository](https://github.com/qcf-568/DocTamper) |
| Official pretrained checkpoints | [Google Drive](https://drive.google.com/drive/folders/11Ep8PJIrlIveudQaRulDOBENHGqw762a) |

### 3. Fine-tuned Model Checkpoint

The DTD model was fine-tuned on the Vietnamese Document Forgery dataset
to adapt the original model to Vietnamese document images.

| Resource | Link |
| --- | --- |
| Fine-tuned DTD checkpoint | [Google Drive](https://drive.google.com/drive/folders/1wxuAZTnza8bcMsg0fnLguRv0zByup0ne) |
| Checkpoint preparation instructions | [checkpoints/README.md](checkpoints/README.md) |
| Experimental results | [Results](results/) |

Model weights are stored externally rather than committed to Git.
Follow the checkpoint preparation instructions before running
model inference or launching the web application.

### 4. Project Demonstration

**Selected Direction:** Option 1 – Practical Application

The demonstration video presents the working document forgery
detection application, its core functionalities, and the improvements
introduced by the project.

**Video:** [Watch the Project Demonstration on YouTube](https://www.youtube.com/watch?v=c94aewyRUY0)

[![DocTamper Project Demonstration](https://img.youtube.com/vi/c94aewyRUY0/maxresdefault.jpg)](https://www.youtube.com/watch?v=c94aewyRUY0)

*Click the image above to watch the demonstration video.*

### 5. Reproducibility and Attribution

All third-party datasets, model implementations, and pretrained
checkpoints remain subject to their original usage terms.

The original DTD implementation and the fine-tuned model checkpoints
are provided separately to distinguish the original authors'
contributions from the contributions of this project.

## Repository layout

```text
notebooks/    Colab notebooks, including saved experiment outputs
src/doctamper/ Shared DTD preprocessing, checkpoint loader, inference, and metrics
app/          React (Vite) + FastAPI inspection website and Vietnamese user guide (app/README.md)
scripts/      Helper script to auto-download and SHA-256-verify DTD checkpoints
Dockerfile    Multi-stage Docker setup (+ docker-compose.yml, docker-entrypoint.sh)
tests/        Automated tests for preprocessing, diagnostics, and FastAPI endpoints
data/         Dataset documentation and fixed split manifest (when available)
checkpoints/  Model download links and provenance; weights stay outside Git
results/      Small experiment artifacts organized by experiment and run
docs/         Paper, code, and evaluation protocol documentation
report/       IEEE report sources, figures, and final submission references
```

## Run the web app

### Option 1: Docker Compose (Recommended — zero manual setup)

Automatically builds the React frontend, installs Python 3.13 + PyTorch/DTD dependencies, clones `external/DocTamper` at the pinned commit, downloads and SHA-256-verifies all 4 required weight files into `./checkpoints/`, and serves the app at `http://127.0.0.1:8000`:

```bash
docker compose up --build
```

### Option 2: Local installation (without Docker)

Build the React frontend and serve the application locally via FastAPI (see [app/README.md](app/README.md) for the complete Vietnamese user guide, GPU Docker options, development proxy mode, and manual DTD weight setup):

```bash
uv venv --python 3.13 .venv && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -r app/backend/requirements.txt -r app/backend/requirements-ml.txt
python scripts/download_checkpoints.py
cd app/frontend && npm install && npm run build && cd ../..
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Without verified `.pth`/`.pt` weights in `checkpoints/`, `/api/inspect` returns HTTP `503` with exact missing requirements and never fabricates forgery masks.

## Run the notebooks

Both notebooks currently require Google Colab with a GPU and Google Drive.
Upload a notebook to Colab, select a GPU runtime, review its paths and setup
cells, then execute cells in order. Dataset and weight preparation differs
between the notebooks; see [data](data/README.md) and
[checkpoints](checkpoints/README.md).

### Reproduce DTD evaluation

Open [recreate_dtd.ipynb](notebooks/recreate_dtd.ipynb).

- Uses official pretrained weights; it does not retrain DTD from scratch.
- Evaluates DTD entries in Tables 3, 5, and 7 using TestingSet, FCD, and SCD.
- Defaults to `MyDrive/DocTamper/` for data, assets, and results.
- Its setup cell creates a separate Python 3.10 environment and pins packages.
- Baseline commit: `2d53389932f72941575adbb595377955d366881c`.
- A 500-image benchmark is separate from the complete evaluation.

### Fine-tune and evaluate on Vietnamese documents

Open [DTD_VN_Colab_Pipeline_Protocol_Compliant.ipynb](notebooks/DTD_VN_Colab_Pipeline_Protocol_Compliant.ipynb) (completed run artifacts are archived in [results/vietnam/dtd/run_01_dtd_cltd_weighted](results/vietnam/dtd/run_01_dtd_cltd_weighted/MODEL_REPORT.md)).

- Defaults to `MyDrive/DTD_VN_Project/` with `data/`, `weights/`,
  `checkpoints/`, and `outputs/` beneath it.
- Place the dataset ZIP in `data/` and the three official weights in `weights/`.
- Includes pretrained baseline evaluation, fine-tuning, test evaluation,
  JPEG robustness, clean-image false positives, and qualitative examples.
- Uses the existing train/val/test split. Selects the best checkpoint on val.
- Saved outputs are historical notebook outputs, not a newly verified run.

The notebooks retain their existing code, outputs, and runtime paths.
Moving them into this repository does not redirect their Drive outputs.
Before another Vietnamese experiment, configure separate checkpoint and output
directories for that run to avoid overwriting previous artifacts.

## Reproducibility follow-up

The Vietnamese notebook still needs its environment and upstream commit pinned.
Its CLTD schedule and propagation of schedule updates to DataLoader workers
need verification before a new training run. Its current JPEG robustness analysis evaluates only the fine-tuned model;
evaluate the pretrained model under the same conditions before claiming
improvements on that measure. See [experiment_protocol.md](docs/experiment_protocol.md)
for the finalized team evaluation protocol (clean `originals` are reserved for
human visual reference and leakage audits only).

The reproduction and Vietnamese notebooks use different metric aggregation
protocols. Document them explicitly; do not compare their scores as equivalent.
See [documentation](docs/README.md) for the planned experiment protocol.

## Model weights and what the web app shows without them

The repository does not contain model weights. Obtain `vph_imagenet.pt`,
`swin_imagenet.pt`, `dtd_doctamper.pth` and the completed `run_01_dtd_cltd_weighted`
checkpoint `best.pth` (SHA-256 `e431e5711eea…`, placed at
`checkpoints/dtd/run_01_dtd_cltd_weighted/best.pth` or `checkpoints/best.pth`) separately
(see [checkpoints](checkpoints/README.md)). Without
them the inspector never produces a mask: `/api/inspect` returns HTTP 503 with
the exact list of missing requirements, and the Inspect screen shows that
checklist. Live results appear only after the weights, the pinned upstream
`qcf-568/DocTamper` checkout and the ML packages in
`app/backend/requirements-ml.txt` are installed. The end-to-end adapter, stitching and
rendering path is covered by a test double in `tests/test_doctamper.py`, while the
official DTD metrics and 11 evaluation/qualitative figures are loaded live from
`results/vietnam/dtd/run_01_dtd_cltd_weighted/`.

## License and attribution

This repository does not yet include a `LICENSE` file, and the team has not
chosen one. Until it does, no reuse rights are granted beyond viewing. The DTD
model code, the DocTamper dataset and the pretrained weights belong to their
original authors (see References) and stay under their own terms; this project
reuses the upstream code at the pinned commit and must not be read as
relicensing it.

## Team workflow

- Work on task branches and review changes before merging.
- Coordinate notebook ownership to avoid editing the same notebook concurrently.
- Preserve meaningful final outputs; do not commit tokens or private documents.
- Keep datasets, model weights, environments, and bulk predictions outside Git.
- Add only actual results, with run configuration and provenance.

## References

- [Assignment](https://drive.google.com/drive/folders/162P4WRJwSS3gGRzcN_GokIJTUNrtXNoW)
- [Team plan](https://app.notion.com/p/n-Machine-Learning-3f5568257d4680f487fbf80fe2c02ddc)
- [Official implementation](https://github.com/qcf-568/DocTamper)
- [Paper: Towards Robust Tampered Text Detection in Document Image: New Dataset and New Solution, CVPR 2023]([https://openaccess.thecvf.com/content/CVPR2023/html/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_and_CVPR_2023_paper.html](https://openaccess.thecvf.com/content/CVPR2023/papers/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_CVPR_2023_paper.pdf?fbclid=IwY2xjawVKoGZleHRuA2FlbQIxMQBwZG9mA3NydGMGYXBwX2lkATAAAR5S0aa--8_Vf4V83liKTO2zjmM3b_zDUIr2vxt0cbNsNWx2opDtDXhY_N8Uuw_aem_jWl2s1yHYR3EBMFmW89zfw))
- [DocTamper dataset](https://www.kaggle.com/datasets/dinmkeljiame/doctamper/data)
- [Vietnamese dataset](https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02)

Follow the original authors' dataset and code usage terms. Reused work and the
group's contributions must be identified separately in the report.
