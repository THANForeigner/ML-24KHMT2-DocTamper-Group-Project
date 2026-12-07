# DocTamper - Vietnamese Document Forgery Detection

HCMUS, Introduction to Machine Learning, 24KHMT2 group project.

The project reproduces DTD evaluation on DocTamper, fine-tunes and evaluates
DTD on Vietnamese documents, and plans a document-forgery detection website.
The website is not implemented yet.

## Repository layout

```text
notebooks/    Colab notebooks, including saved experiment outputs
app/          Website implementation and setup instructions (planned)
data/         Dataset documentation and fixed split manifest (when available)
checkpoints/  Model download links and provenance; weights stay outside Git
results/      Small experiment artifacts organized by experiment and run
docs/         Paper, code, and evaluation protocol documentation
report/       IEEE report sources, figures, and final submission references
```

## Run the notebooks

The two DTD notebooks currently require Google Colab with a GPU and Google Drive.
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

### CAT-Net v2 on Kaggle

- [Training notebook](notebooks/CATNET_VN_Kaggle_Training.ipynb) sets up the
  pinned full model, audits Vietnam V02, fine-tunes and exports the evaluation lock.
- [Test notebook](notebooks/CATNET_VN_Kaggle_Test.ipynb) reads the locked Training
  output and evaluates the selected checkpoints independently on Kaggle T4.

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
