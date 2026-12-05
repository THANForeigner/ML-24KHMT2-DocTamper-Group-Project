# DocTamper - Vietnamese Document Forgery Detection

HCMUS, Introduction to Machine Learning, 24KHMT2 group project.

The project reproduces DTD evaluation on DocTamper, fine-tunes and evaluates
DTD on Vietnamese documents, and provides a React + FastAPI document-forgery
inspection website backed by shared inference code in `src/doctamper/`.

## Repository layout

```text
notebooks/    Colab notebooks, including saved experiment outputs
src/doctamper/ Shared DTD preprocessing, checkpoint loader, inference, and metrics
app/          React (Vite) + FastAPI inspection website and setup instructions
tests/        Automated tests for preprocessing, diagnostics, and FastAPI endpoints
data/         Dataset documentation and fixed split manifest (when available)
checkpoints/  Model download links and provenance; weights stay outside Git
results/      Small experiment artifacts organized by experiment and run
docs/         Paper, code, and evaluation protocol documentation
report/       IEEE report sources, figures, and final submission references
```

## Run the web app

Build the React frontend and serve the application locally via FastAPI (see [app/README.md](app/README.md) for development proxy mode and DTD weight setup):

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r app/backend/requirements.txt
cd app/frontend && npm install && npm run build && cd ../..
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Without local `.pth`/`.pt` weights in `checkpoints/`, `/api/inspect` returns HTTP `503` with exact missing requirements and never fabricates forgery masks.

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

Open [DTD_VN_Colab_Pipeline.ipynb](notebooks/DTD_VN_Colab_Pipeline.ipynb).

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
`swin_imagenet.pt`, `dtd_doctamper.pth` and `best_dtd_vn.pth` separately (see
[checkpoints](checkpoints/README.md)) and place them in `checkpoints/`. Without
them the inspector never produces a mask: `/api/inspect` returns HTTP 503 with
the exact list of missing requirements, and the Inspect screen shows that
checklist. Live results appear only after the weights, the pinned upstream
`qcf-568/DocTamper` checkout and the ML packages in
`app/backend/requirements-ml.txt` are installed. The end-to-end stitching and
rendering path is covered by a test double in `tests/test_doctamper.py`, not by
real model output.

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
- [Paper: Towards Robust Tampered Text Detection in Document Image: New Dataset and New Solution, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_and_CVPR_2023_paper.html)
- [DocTamper dataset](https://www.kaggle.com/datasets/dinmkeljiame/doctamper/data)
- [Vietnamese dataset](https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02)

Follow the original authors' dataset and code usage terms. Reused work and the
group's contributions must be identified separately in the report.
