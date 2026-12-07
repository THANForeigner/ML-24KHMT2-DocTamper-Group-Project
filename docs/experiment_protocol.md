# Experiment & Model Evaluation Protocol

**Áp dụng:** DTD, CAT-Net, PSCC-Net, Swin-UPer, MVSS-Net.

## 0. Quy định chung

- **Dataset:** [Vietnam Document Forgery V02](https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02) — split cố định: train `2.973`, val `819`, test `815` triplets (512×512; `mask > 127`; nhãn Rectangle ROI Mask).
- **Ảnh sạch (`originals`):** Chỉ để con người đối chiếu (Bước 8) và kiểm tra leakage (Bước 1). **Không đưa vào model** ở bước train, val.
- **Output contract:** Probability map `float32`, shape `(H, W)`, `[0, 1]`, class 1 = tampered. Với DTD/CAT-Net, RGB và DCT/Q-table phải đồng bộ từ cùng một file JPEG.
- **Ngưỡng & metric:** `pixel_threshold = 0.5` (`>`). Pixel metrics dùng **micro-average** (cộng dồn TP/FP/FN toàn tập trước khi tính).
- **Khóa test:** Chọn `best.pth` theo **val pixel micro-F1** (chưa làm tròn) trên 819 ảnh tampered. Khóa checkpoint, cấu hình và ngưỡng trước khi chạy test; không dùng test để tuning.
- **Thuật ngữ & CSV:** `Original` ở Bước 7 = ảnh `tampered` nguyên trạng, không phải `originals`. Bảng bên dưới là **mẫu schema** (`—`: chưa chạy, `N/A`: không áp dụng). CSV lưu số thực đầy đủ dạng ratio `[0, 1]` (cột `%` có hậu tố `_pct`), chỉ làm tròn khi viết báo cáo.
- **Provenance:** Mỗi run lưu riêng theo `model_id/run_id`, kèm dataset hash, checkpoint SHA-256, source commit, seed, environment.

## Bước 1 — Dataset audit & manifest (P0)

Chạy 1 lần trước train/test, dùng chung cho cả 5 model.

**Output:** `dataset_audit.csv`

| Split | Expected | Valid | Missing/corrupt | Invalid size | Empty masks | Cross-split overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 2973 | — | — | — | — | — |
| Val | 819 | — | — | — | — | — |
| Test | 815 | — | — | — | — | — |
| All | 4607 | — | — | — | — | — |

**Output:** `dataset_distribution.csv`

| Split | Generation | CopyMove | Splicing | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | — | — | — | 2973 |
| Val | — | — | — | 819 |
| Test | — | — | — | 815 |
| All | 1784 | 1706 | 1117 | 4607 |

Xuất cố định vào `data/`:
- `vietnam_v02_manifest.csv` (`sample_key = split/tamper_type/sample_id`, `source_document_id`, `split`, `tamper_type`, `original_path`, `tampered_path`, `mask_path`, hashes). Kiểm tra donor leakage Splicing nếu có metadata.
- `representative_ids.csv`: 3–5 mẫu test/loại (9–15 mẫu), chọn **trước khi xem kết quả model**.
- `benchmark_ids.csv`: 100 mẫu test cố định cho Bước 9.

## Bước 2 — Model config & smoke test (P0)

**Output:** `model_config.json` (architecture/backbone, upstream commit, pretrained source, input/preprocessing, params, loss/optimizer/scheduler/LR, batch size/epochs, augmentation/sampler/seed, GPU/PyTorch/train time) và `smoke_test.csv`:

| Test case | Expected | Status | Notes |
| --- | --- | --- | --- |
| Load checkpoint | Đúng architecture, không thiếu key bất thường | — | — |
| JPEG 512×512 | Map 512×512, `float32`, finite, `[0, 1]` | — | — |
| Forward/backward | Loss và gradients hữu hạn | — | — |
| Reload `best.pth` | Output lặp lại trong tolerance | — | — |

Adapter chạy độc lập ngoài notebook, interface: `load(checkpoint_path, device)` và `predict_proba(image_bytes) -> np.ndarray`.

## Bước 3 — Pretrained / Zero-shot (P0 nếu có checkpoint phù hợp)

**Output:** `exp1_zeroshot_metrics.csv` — test 815 ảnh `tampered`, `pixel_threshold = 0.5`.

| Category | IoU | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| All | — | — | — | — |
| Generation | — | — | — | — |
| CopyMove | — | — | — | — |
| Splicing | — | — | — | — |

Không có checkpoint segmentation phù hợp → ghi `N/A` (không dùng head khởi tạo ngẫu nhiên). Ghi rõ dataset pretraining.

## Bước 4 — Fine-tuning & validation (P0)

- **Dữ liệu:** Train trên 2.973 `tampered`, val trên 819 `tampered`. Không dùng `originals`, không chạm test.
- **Khóa chung:** `seed = 42`, `WeightedRandomSampler` (cân bằng `Splicing`), tối đa 25–30 epochs, early stopping `patience = 5–7` theo `val_f1`.
- **Theo kiến trúc:** Loss, optimizer, LR, scheduler, augmentation đặc thù (vd: CLTD — phải xác minh cập nhật đồng bộ qua DataLoader workers) tự chọn theo paper và log vào `model_config.json`.

**Output:** `train_history.csv` (1 dòng/epoch)

| epoch | train_loss | val_loss | val_iou | val_precision | val_recall | val_f1 | learning_rate | epoch_duration_sec |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | — | — | — | — | — | — | — | — |

**Output:** `training_summary.csv`

| Model | Best epoch | Epochs completed | Best val F1 | Best val IoU | Train time (s) | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<model>` | — | — | — | — | — | — |

Xuất thêm: `training_curves.png`, `best.pth` (theo `val_f1` cao nhất), `last.pth` (kèm optimizer/scheduler/scaler/RNG state/epoch).

## Bước 5 — Pixel threshold trên validation (P1 — bổ sung cho app)

**Output:** `threshold_analysis.csv` và `thresholds.json`.

| Pixel threshold | Val IoU | Val Precision | Val Recall | Val F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | — | — | — | — |
| Candidate | — | — | — | — |

Chọn ứng viên theo **val pixel micro-F1** (hòa → ưu tiên Precision cao hơn). Bảng so sánh chính luôn dùng `0.5`.

## Bước 6 — Final pixel-level evaluation (P0)

**Output:** `exp2_finetuned_metrics.csv` — 815 ảnh `tampered`, ngưỡng `0.5`.

| Category | IoU | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| All | — | — | — | — |
| Generation | — | — | — | — |
| CopyMove | — | — | — | — |
| Splicing | — | — | — | — |

Công thức micro-average: `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `IoU = TP/(TP+FP+FN)`, `F1 = 2TP/(2TP+FP+FN)` (mẫu số 0 → trả `0`).

**Output:** `test_per_sample_iou.csv` (815 dòng; `tp + fp + fn + tn == H * W`)

| sample_key | source_document_id | tamper_type | tp | fp | fn | tn | iou | precision | recall | f1 | gt_area_pct | pred_area_pct |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ... | ... | ... | — | — | — | — | — | — | — | — | — | — |

Xuất thêm: `finetune_comparison.png`, `iou_distribution.png` (lưu cùng schema per-sample cho Bước 3 nếu có).

## Bước 7 — JPEG robustness (P0)

- Cùng 815 ảnh `tampered`, cùng GT, ngưỡng `0.5`. Mỗi QF nén độc lập từ ảnh gốc trong dataset (không nén nối tiếp).
- **Bộ ảnh dùng chung:** 1 người nén sẵn `QF=90/80/75` bằng encoder cố định (ghi rõ `cv2`/`PIL` + `subsampling`, kèm SHA-256) dùng chung cho cả 5 model. DCT/Q-table đọc lại từ đúng file sau nén.

**Output:** `robustness_jpeg.csv` (tối thiểu fine-tuned) và `robustness_delta.csv`

| JPEG_Quality | IoU | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Original | — | — | — | — |
| QF=90 | — | — | — | — |
| QF=80 | — | — | — | — |
| QF=75 | — | — | — | — |

| JPEG_Quality | F1_drop | F1_retention |
| --- | ---: | ---: |
| QF=90 | — | — |
| QF=80 | — | — |
| QF=75 | — | — |

`F1_drop = F1_original - F1_Q`; `F1_retention = F1_Q / F1_original` (`N/A` nếu mẫu số 0). Xuất `robustness_curve.png`.

## Bước 8 — Qualitative & failure analysis (P0)

**Output:** `qualitative_cases.csv`

| sample_key | tamper_type | case_group | IoU | Precision | Recall | gt_area_pct | pred_area_pct | Error type | Observation |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| ... | Generation/CopyMove/Splicing | good/failure/representative | — | — | — | — | — | — | — |

- Mỗi `tamper_type`: ≥1 ca IoU cao nhất (`good`), ≥1 ca thấp nhất (`failure`), và toàn bộ `data/representative_ids.csv` (`representative`).
- Xuất lưới 5 cột `Original | Tampered | GT Mask | Pred Mask | Overlay` (≥200 DPI; `Original` chỉ để con người đối chiếu): `qualitative_good_cases.png`, `qualitative_failure_cases.png`, `qualitative_representative_cases.png`.
- Lưu binary mask (PNG 0/255) và probability map (`float32` `.npy`) **chỉ cho `representative_ids`** + `prediction_manifest.csv` (không commit 815 file `.npy` lên Git).

## Bước 9 — Inference benchmark & app integration (P0)

- **Benchmark chung:** 1 người gom 5 adapter chạy trên cùng **Colab/Kaggle T4**, **`FP32`**, `batch_size = 1`, 100 ảnh trong `data/benchmark_ids.csv`, warmup 10 lượt, `torch.cuda.synchronize()`. E2E = từ image bytes đến mask/overlay (không tính load checkpoint).
- **Chính sách PNG trên app:** Cho phép upload JPG và PNG. Với DTD/CAT-Net, `preprocessing.py` tự re-encode PNG → JPEG `QF=100` (`subsampling=0`) trong RAM và trả kèm `warning` lên UI.
- **Ảnh lớn:** Đề xuất sliding window 512 / stride 384 (model DCT cắt theo lưới 8×8, ghép probability trước threshold); ghi rõ giới hạn nếu chưa hỗ trợ.

**Output:** `inference_benchmark.csv`

| Model | Device | Precision | Input | Batch | N | Params | Weights (MB) | Pre (ms) | Fwd (ms) | Post (ms) | E2E mean (ms) | E2E P95 (ms) | Peak VRAM (MB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<model>` | T4 | FP32 | 512×512 | 1 | 100 | — | — | — | — | — | — | — | — |

**Output:** `application_smoke_test.csv`

| Test case | Expected | Status | Notes |
| --- | --- | --- | --- |
| Load outside notebook | Thành công | — | — |
| JPG upload | Prob map + binary mask + overlay + `pred_area_pct` | — | — |
| PNG upload | Đúng contract; DTD/CAT-Net re-encode QF=100 + trả `warning` | — | — |
| Large / non-square | Đúng kích thước gốc (kèm EXIF) hoặc từ chối có kiểm soát | — | — |
| Corrupt image | Lỗi có kiểm soát | — | — |
| Registry switch | Load đúng checkpoint & adapter | — | — |

Bàn giao code inference dưới `src/doctamper/models/<model_id>/` (`model.py`, `preprocessing.py`, `adapter.py`, `README.md`), không import trainer/notebook.

## Bước 10 — Ablation study (P1, nếu có cải tiến)

**Output:** `ablation_metrics.csv` — giữ nguyên split/metric/ngưỡng, chỉ đổi 1 yếu tố, chốt variant trên val trước khi test.

| Variant | Changed factor | Seed | Epochs | Val F1 | Test IoU | Test F1 | Q75 F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | None | 42 | — | — | — | — | — |
| Improved | e.g. CLTD / loss / sampling | 42 | — | — | — | — | — |

## Bước 11 — Tổng hợp 5 mô hình (người phụ trách report)

Sinh tự động từ CSV từng run (kèm `model`, `run_id`).

- **`overall_comparison.csv`:** `Model | Zero-shot IoU | Zero-shot F1 | Fine-tuned IoU | Fine-tuned Precision | Fine-tuned Recall | Fine-tuned F1 | Delta F1`
- **`tamper_type_comparison.csv`:** `Model | Generation F1 | CopyMove F1 | Splicing F1 | Overall F1` *(bản đầy đủ long format: `model, run_id, category, n, IoU, Precision, Recall, F1-score`)*
- **`robustness_comparison.csv`:** `Model | Original F1 | Q90 F1 | Q80 F1 | Q75 F1 | Q75 drop`
- **`inference_comparison.csv`:** `Model | Parameters | Checkpoint size (MB) | E2E mean (ms) | E2E P95 (ms) | Peak VRAM (MB) | Pixel F1`

Biểu đồ tổng hợp: F1/IoU, zero-shot vs fine-tuned, F1 theo tamper type, JPEG robustness, F1–latency trade-off, qualitative comparison trên `representative_ids.csv`.

## Cấu trúc bàn giao

```text
data/
├── vietnam_v02_manifest.csv
├── representative_ids.csv
└── benchmark_ids.csv

results/vietnam/<model_id>/<run_id>/
├── README.md                    # provenance, status, limitations
├── MODEL_REPORT.md              # architecture, training, results, discussion
├── model_config.json
├── environment.json
├── thresholds.json              # nếu chạy Bước 5
├── metrics/                     # toàn bộ CSV
├── figures/                     # các PNG yêu cầu
└── predictions/                 # chỉ representative (.png/.npy) + prediction_manifest.csv

src/doctamper/models/<model_id>/ # model.py, preprocessing.py, adapter.py, README.md
checkpoints/<model_id>/          # link + SHA-256 (không commit weights lên Git)
notebooks/<MODEL>_VN_Pipeline.ipynb
```

## Checklist bàn giao

- [ ] Bước 1: `dataset_audit.csv`, `dataset_distribution.csv`, manifest, `representative_ids.csv`, `benchmark_ids.csv`.
- [ ] Bước 2: `model_config.json`, `environment.json`, `smoke_test.csv`.
- [ ] Bước 3: `exp1_zeroshot_metrics.csv` (hoặc giải trình `N/A`).
- [ ] Bước 4: `train_history.csv`, `training_summary.csv`, `training_curves.png`, `best.pth`, `last.pth`.
- [ ] Bước 6–7: `exp2_finetuned_metrics.csv`, `test_per_sample_iou.csv`, `robustness_jpeg.csv`, `robustness_delta.csv` + figures.
- [ ] Bước 8: `qualitative_cases.csv`, 3 lưới ảnh qualitative, representative `.png/.npy` + `prediction_manifest.csv`.
- [ ] Bước 9: `inference_benchmark.csv`, `application_smoke_test.csv`, adapter dưới `src/doctamper/models/<model_id>/`.
- [ ] Báo cáo: `MODEL_REPORT.md`, `README.md`, notebook có output; Bước 10 (nếu có); Bước 11 (report lead).

## Tài liệu tham khảo

- Qu et al., CVPR 2023 — *Towards Robust Tampered Text Detection in Document Image: New Dataset and New Solution* (Sections 4–5, Table 4): https://openaccess.thecvf.com/content/CVPR2023/html/Qu_Towards_Robust_Tampered_Text_Detection_in_Document_Image_New_Dataset_and_CVPR_2023_paper.html
- `group8-data-report.pdf`, `group8-project-proposal.pdf`, Lab03, [DTD_VN_Colab_Pipeline.ipynb](../notebooks/DTD_VN_Colab_Pipeline.ipynb).
