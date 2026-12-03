# Datasets

Keep dataset files outside Git. Record the actual downloaded version and its
checksums before publishing experiment results; a dataset name alone is not a
version identifier.

## DocTamper

Source: https://www.kaggle.com/datasets/dinmkeljiame/doctamper/data

The reproduction notebook downloads the version 1 evaluation LMDB files into
`MyDrive/DocTamper/data/`, then copies them to the Colab local disk:

```text
DocTamperV1-TestingSet/data.mdb
DocTamperV1-FCD/data.mdb
DocTamperV1-SCD/data.mdb
```

TrainingSet is not needed by the current reproduction notebook.

## Vietnamese documents

Source: https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02

The Vietnamese notebook expects a ZIP in
`MyDrive/DTD_VN_Project/data/`. Provide only the intended dataset ZIP there:
the current notebook selects the first matching ZIP. It searches the extracted
directory for this existing structure:

```text
<dataset-root>/
  <train|val|test>/
    <Generation|CopyMove|Splicing>/
      originals/<name>.jpg
      tampered/<name>.jpg
      roi_mask/<name>.jpg
```

Paths shown describe the notebook's expectations, not an independent inspection
of the Kaggle archive. The dataset already has fixed splits; do not re-split it.
Check source-document overlap across splits, including derived images.

When the dataset is available, export `vietnam_v02_manifest.csv` with relative
paths, split, tamper type, sample ID, and source-document ID where available.
Use a unique key that includes split and tamper type if filenames repeat.
Do not invent source IDs or silently omit missing image/mask pairs.
The notebook currently writes absolute Colab paths; normalize them before
committing a portable manifest. No manifest is fabricated in this scaffold.
