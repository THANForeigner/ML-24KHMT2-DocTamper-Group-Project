# Metrics, Kiểm chứng Kết quả, Robustness và Phân tích Lỗi (Lab 3 — DTD)

**Phạm vi:** Kiểm chứng kết quả tái hiện DTD trên DocTamper gốc ([recreate_dtd.ipynb](../notebooks/recreate_dtd.ipynb)) và thực nghiệm DTD chuẩn hóa trên Vietnam Document Forgery V02 ([run_01_dtd_cltd_weighted](../results/vietnam/dtd/run_01_dtd_cltd_weighted/), [DTD_VN_Colab_Pipeline_Protocol_Compliant.ipynb](../notebooks/DTD_VN_Colab_Pipeline_Protocol_Compliant.ipynb)).  
**Chuẩn áp dụng:** [docs/experiment_protocol.md](experiment_protocol.md) và bộ kiểm chứng [src/doctamper/eval/](../src/doctamper/eval/).

---

## 1. Metrics và Khác biệt giao thức đánh giá

### 1.1. Công thức chuẩn (Pipeline tiếng Việt)
Đầu ra mô hình là probability map `float32` kích thước `(H, W)` trong `[0, 1]`. Ngưỡng nhị phân nghiêm ngặt: `mask > 127` và `prob > 0.5`. Cộng dồn `TP, FP, FN, TN` trên toàn bộ pixel của tập đánh giá (**micro-average**):

- $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$
- $\text{IoU} = \frac{TP}{TP + FP + FN}$, $\text{F1} = \frac{2TP}{2TP + FP + FN} = \frac{2 \cdot \text{IoU}}{1 + \text{IoU}}$
- **Robustness delta (Bước 7):** $\text{F1\_drop} = \text{F1}_{\text{Original}} - \text{F1}_{Q}$, $\text{F1\_retention} = \frac{\text{F1}_{Q}}{\text{F1}_{\text{Original}}}$

### 1.2. Khác biệt bắt buộc phải lưu ý giữa 2 pipeline
| Khía cạnh | `recreate_dtd.ipynb` (Paper gốc) | `run_01_dtd_cltd_weighted` (Việt Nam) |
| --- | --- | --- |
| **IoU (`tampered_iou`)** | Micro-average trên histogram `2×2` toàn tập | Micro-average trên `TP/FP/FN` toàn tập |
| **Precision & Recall** | Trung bình theo **batch 6 ảnh** (`batch_sum / batches`) | Micro-average trên **toàn bộ pixel** |
| **F1-score** | Tính từ `P_avg` và `R_avg` theo batch | Tính từ `TP, FP, FN` micro-average |
| **Nhãn Ground Truth** | Mask bám sát nét chữ | **Rectangle ROI Mask** (chứa cả nền quanh chữ) |

> **Lưu ý:** Ở `TestingSet Q75` (`recreate_dtd.ipynb`), `tampered_iou = 0.8287` nhưng `F1 = 0.7925` do khác cách tổng hợp; trong khi ở `run_01_dtd_cltd_weighted`, $2 \times 0.519225 / 1.519225 = 0.683539$ khớp tuyệt đối. Do đó **không so sánh trực tiếp F1 giữa 2 bảng như cùng một định nghĩa**.

---

## 2. Kiểm chứng kết quả (Verification & Audit)

### 2.1. Kiểm chứng tái hiện paper gốc (`recreate_dtd.ipynb`)
- **Môi trường đã khóa:** NVIDIA A100-SXM4-80GB, Python `3.10.19`, PyTorch `2.7.1+cu128`, upstream commit `2d53389932f72941575adbb595377955d366881c`, xác minh đủ SHA-256 cho toàn bộ weights.
- **Đối chiếu Table 3 (QF=75, tổng 50.000 ảnh):**

| Split | Samples | IoU (Repro) | IoU (Paper) | P (Repro / Paper) | R (Repro / Paper) | F1 (Repro / Paper) | Sai lệch tối đa |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| **FCD** | 2.000 | 0.7497 | 0.749 | 0.8492 / 0.849 | 0.7863 / 0.786 | 0.8165 / 0.816 | +0.0007 |
| **SCD** | 18.000 | 0.6919 | 0.691 | 0.7452 / 0.745 | 0.7629 / 0.762 | 0.7540 / 0.754 | +0.0009 |
| **TestingSet** | 30.000 | 0.8287 | 0.828 | 0.8143 / 0.814 | 0.7719 / 0.771 | 0.7925 / 0.792 | +0.0009 |

- **Table 5 & Table 7 (làm tròn 2 chữ số):** Table 5 khớp **6/6**, Table 7 khớp **11/12** (`FCD Q80` đạt `0.784989 → 0.78` vs paper `0.79`). → **Tái hiện đạt độ tin cậy cao.**

### 2.2. Kiểm chứng thực nghiệm tiếng Việt mới (`run_01_dtd_cltd_weighted`)
- **Dataset audit (`dataset_audit.csv`):** 4.607/4.607 triplets hợp lệ (Train `2.973`, Val `819`, Test `815`), `0` file corrupt, `0` sai kích thước, `0` empty mask, **`source=0, hash=0` cross-split overlap** (donor leakage Splicing không thể kiểm tra do thiếu metadata donor).
- **Provenance & cấu hình:** Tesla T4, PyTorch `2.14.1+cu130`, `seed = 42`, upstream commit `2d53389932f72941575adbb595377955d366881c`, đủ SHA-256 cho manifest (`a06551bb...`) và best checkpoint (`e431e571...`), 30 epochs (`17.500,6s`, Peak VRAM `12.727 MB`), `T_CLTD = 350`, `WeightedRandomSampler = True`.
- **Kiểm chứng toán học độc lập từ 815 dòng `test_per_sample_iou.csv`:**
  - Tái tính micro-average `IoU, Precision, Recall, F1` cho `All`, `Generation`, `CopyMove`, `Splicing`: khớp **tuyệt đối (`max_diff ≤ 5.55e-17`)** với `exp2_finetuned_metrics.csv`.
  - Tái tính `F1_drop` và `F1_retention` từ `robustness_jpeg.csv`: khớp **tuyệt đối (`max_diff ≤ 8.33e-17`)** với `robustness_delta.csv`.
  - Kiểm tra lịch trình CLTD trong `train_history.csv`: `cltd_q_min` giảm đều từ **`98` (Epoch 1) → `89` (Epoch 10) → `77` (Best Epoch 21) → `75` (Epoch 30)** — đã khắc phục triệt để lỗi `T_CLTD = 2048` (`q_min` kẹt `≥ 94`) của bản notebook lịch sử.
  - Kiểm tra Val–Test gap: Best Epoch **21/30** đạt `Val F1 = 0.7124` (`Val IoU = 0.5532`), Test đạt `Test F1 = 0.6835` (`Test IoU = 0.5192`), chênh `+0.0288` ở mức hợp lý.
  - Smoke test & adapter độc lập ([src/doctamper/models/dtd/](../src/doctamper/models/dtd/)): đạt **PASS 7/7** model smoke test và **PASS 6/6** app smoke test (re-encode PNG → JPEG QF=100, sliding window 512/stride 384 trên lưới 8×8).

### 2.3. Các điểm nhỏ cần đồng bộ cho vòng tổng hợp 5 mô hình
1. **`test_per_sample_iou.csv` chưa có cột `tn`** (vẫn dùng schema cũ kèm `inference_time_ms`), nên script `verify_run.py` báo thiếu cột `tn` dù toàn bộ tổng `TP/FP/FN` đã kiểm chứng khớp tuyệt đối.
2. **Thiếu baseline Pretrained ở bảng `robustness_jpeg.csv`:** Hiện chỉ chạy robustness cho fine-tuned; cần chạy bổ sung pretrained trên cùng bộ JPEG (`dir_sha256` đã khóa) nếu muốn tuyên bố fine-tuning cải thiện độ bền vững nén so với pretrained.
3. **Precision khi benchmark latency:** `inference_benchmark.csv` đo ở **`AMP FP16`** trên T4 (`E2E mean = 93,66 ms`, `P95 = 102,59 ms`, `Peak VRAM = 1.944 MB`). Khi so sánh 5 mô hình ở Bước 9/11 theo [docs/experiment_protocol.md](experiment_protocol.md), cần chạy benchmark chung ở **`FP32`**.
4. **Chính sách ảnh sạch (`originals`):** Run này có xuất bổ sung `fpr_originals.csv` và `image_level_*` theo bản protocol trước; theo chuẩn đã chốt của nhóm, các bảng chính trong báo cáo chỉ dùng tập `tampered`, còn `originals` dành cho đối chiếu trực quan.

---

## 3. Phân tích Robustness trước nén JPEG

### 3.1. DTD gốc trên DocTamper (`recreate_dtd.ipynb`, Table 7)
| Split | Q90 IoU | Q85 IoU | Q80 IoU | Q75 IoU | Drop (Q90→Q75) | Retention (Q75/Q90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TestingSet** | 0.8938 | 0.8708 | 0.8483 | 0.8287 | 0.0651 | 92.72% |
| **FCD** | 0.8278 | 0.8047 | 0.7850 | 0.7497 | 0.0782 | 90.56% |
| **SCD** | 0.7806 | 0.7474 | 0.7161 | 0.6919 | 0.0887 | 88.64% |

### 3.2. DTD Fine-tuned trên Vietnam V02 (`run_01_dtd_cltd_weighted`, `T_CLTD = 350`)
| JPEG Quality | IoU | Precision | Recall | F1-score | F1_drop | F1_retention | So với bản cũ (`T_CLTD=2048`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original** | 0.5192 | 0.8062 | 0.5933 | 0.6835 | 0.0000 | 100.00% | -0.0080 (0.6915) |
| **QF=90** | 0.4808 | 0.7824 | 0.5550 | **0.6493** | 0.0342 | **95.00%** | **+0.0495** (0.5998 / 86.74%) |
| **QF=80** | 0.3985 | 0.7719 | 0.4517 | **0.5699** | 0.1136 | **83.38%** | **+0.0629** (0.5070 / 73.32%) |
| **QF=75** | 0.3871 | 0.7726 | 0.4368 | **0.5581** | 0.1254 | **81.65%** | **+0.0347** (0.5234 / 75.69%) |

**Nhận xét chính:**
1. **Hiệu quả rõ rệt của việc sửa lịch trình CLTD (`T_CLTD = 350`):** Dù F1 trên `Original` giảm nhẹ `-0.0080`, hiệu năng trên ảnh nén tăng vọt trên mọi mức: **`+0.0495` ở QF=90** (giữ tới **95,00%** F1), **`+0.0629` ở QF=80** (giữ **83,38%**), và **`+0.0347` ở QF=75** (giữ **81,65%**). Đường suy giảm trở nên **đơn điệu hoàn toàn**, xác nhận trực tiếp nguyên nhân suy giảm ở bản chạy lịch sử.
2. **Cơ chế suy giảm vẫn lệch mạnh về Recall:** Từ `Original` xuống `QF=75`, **Precision chỉ giảm nhẹ `-0.0335`** (`0.8062 → 0.7726`), trong khi **Recall giảm `-0.1565`** (`0.5933 → 0.4368`). Nén JPEG mạnh làm mờ dấu vết DCT cục bộ khiến model bỏ sót vùng giả mạo (tăng FN) thay vì báo nhầm nền.

---

## 4. Phân tích lỗi định lượng & định tính (Error Analysis — 815 ảnh test)

### 4.1. Hiệu năng theo 3 kiểu giả mạo (Zero-shot → Fine-tuned `run_01_dtd_cltd_weighted`)
| Category | n | Zero-shot IoU | Zero-shot F1 | Fine-tuned IoU | Fine-tuned P / R | Fine-tuned F1 | Delta F1 | Tỷ lệ mẫu cải thiện (vs ZS) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **All** | 815 | 0.2422 | 0.3900 | **0.5192** | 0.8062 / 0.5933 | **0.6835** | **+0.2935** | 58.0% (473/815) |
| **Generation** | 275 | 0.1950 | 0.3264 | **0.7101** | 0.7999 / 0.8634 | **0.8305** | **+0.5040** | **89.5%** (246/275) |
| **Splicing** | 270 | 0.3185 | 0.4832 | **0.4258** | 0.8005 / 0.4763 | **0.5972** | **+0.1141** | 50.4% (136/270) |
| **CopyMove** | 270 | 0.2355 | 0.3812 | **0.3039** | 0.8388 / 0.3227 | **0.4661** | **+0.0849** | 33.7% (91/270) |

### 4.2. Phân bố lỗi theo từng kiểu giả mạo (từ `test_per_sample_iou.csv`)
| Category | Mean IoU | Median IoU | `IoU = 0` (Complete FN) | `IoU < 0.2` | `IoU ≥ 0.5` | `IoU ≥ 0.8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All (815)** | 0.4413 | 0.5466 | 263 / 32.3% (210) | 294 (36.1%) | 420 (51.5%) | 180 (22.1%) |
| **Generation (275)** | **0.7070** | **0.7752** | 11 / 4.0% (7) | 15 (5.5%) | **233 (84.7%)** | 123 (44.7%) |
| **Splicing (270)** | 0.3881 | 0.3761 | 91 / 33.7% (63) | 104 (38.5%) | 121 (44.8%) | 34 (12.6%) |
| **CopyMove (270)** | 0.2238 | **0.0000** | **161 / 59.6% (140)** | 175 (64.8%) | 66 (24.4%) | 23 (8.5%) |

### 4.3. Phân tích lỗi theo kích thước vùng giả mạo (`gt_area_pct`)
| Diện tích vùng sửa (`gt_area_pct`) | Số mẫu (`n`) | Micro P | Micro R | Micro F1 | Mean IoU | Tỷ lệ `IoU = 0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`< 0.5%`** (vùng rất nhỏ) | 262 | 0.7122 | 0.4006 | 0.5128 | 0.3367 | **46.9%** (123/262) |
| **`0.5% – 1.5%`** (nhỏ–vừa) | 458 | 0.7661 | 0.5571 | 0.6451 | 0.4497 | 29.5% (135/458) |
| **`1.5% – 5.0%`** (lớn) | 91 | 0.8941 | 0.7562 | **0.8194** | 0.6901 | **5.5%** (5/91) |
| **`≥ 5.0%`** (rất lớn) | 4 | 0.9318 | 0.6677 | 0.7780 | 0.6672 | 0.0% (0/4) |

### 4.4. Nguyên nhân gốc rễ và hướng cải tiến
1. **Lỗi thống trị tuyệt đối là Complete FN (bỏ sót hoàn toàn), tập trung vào `CopyMove`:** Trong 263 ca `IoU = 0` trên toàn tập test, có tới **210 ca dự đoán trắng hoàn toàn (`pred = 0`)**. Riêng `CopyMove` chiếm **161/263 ca `IoU = 0` (59,6% số ảnh CopyMove, `median IoU = 0.000`)** — vì vùng dán lấy từ chính tài liệu gốc (cùng font, màu nền, nhiễu và Q-table JPEG), trong khi DTD không có nhánh tự so khớp tương đồng nội ảnh (self-correlation).
2. **Độ nhạy mạnh với kích thước vùng sửa:** Với vùng giả mạo nhỏ `< 0,5%` diện tích ảnh (`n = 262`, thường chỉ vài ký tự/chữ số), tỷ lệ bỏ sót hoàn toàn lên tới **46,9%** (so với chỉ **5,5%** ở vùng `1,5%–5,0%`). Các ca điển hình trong `qualitative_cases.csv` như `test/Splicing/1961_cut_01` (`GT = 0,19%`, `Pred = 0%`) và `test/Generation/1713_409a3198_cut_02` (`GT = 0,51%`, `IoU = 0`) minh họa rõ giới hạn này.
3. **Splicing bị giới hạn đa dạng mẫu & một phần thoái lui sau fine-tune:** Tập train chỉ có `579` mẫu Splicing (bằng ~1/2 Generation/CopyMove); trên tập test có `20,7%` (`56/270`) mẫu Splicing giảm IoU so với Zero-shot.
4. **Lệch định dạng nhãn (Stroke vs. Rectangle ROI):** Pretrained DTD gốc khoanh sát nét chữ nên Zero-shot có `Precision = 0.8179` nhưng `Recall = 0.2560`. Fine-tuning khắc phục tốt cho `Generation` (`Recall: 0.2058 → 0.8634`), nhưng chưa đủ tín hiệu cho các vùng nhỏ của `CopyMove`/`Splicing`.
5. **Hướng cải tiến tiếp theo (Lý thuyết — so sánh 5 mô hình):** Đối chiếu DTD với các kiến trúc bổ trợ đặc trưng biên/tần số/tương đồng (CAT-Net, MVSS-Net, PSCC-Net, Swin-UPer) trên cùng bộ dữ liệu, bổ sung baseline Pretrained cho bảng Robustness, và chạy benchmark latency chung ở `FP32`.
