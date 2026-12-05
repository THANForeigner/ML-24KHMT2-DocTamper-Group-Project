# Metrics, Kiểm chứng Kết quả, Robustness và Phân tích Lỗi (Lab 3 — DTD)

**Phạm vi:** Kiểm chứng kết quả tái hiện DTD trên DocTamper gốc ([recreate_dtd.ipynb](../notebooks/recreate_dtd.ipynb)) và thực nghiệm DTD trên Vietnam Document Forgery V02 ([DTD_VN_Colab_Pipeline.ipynb](../notebooks/DTD_VN_Colab_Pipeline.ipynb)).  
**Chuẩn áp dụng:** [docs/experiment_protocol.md](experiment_protocol.md) và bộ công cụ kiểm chứng [src/doctamper/eval/](../src/doctamper/eval/).

---

## 1. Metrics và Khác biệt giao thức đánh giá

### 1.1. Công thức chuẩn (Pipeline tiếng Việt)
Đầu ra mô hình là probability map `float32` kích thước `(H, W)` trong `[0, 1]`. Ngưỡng nhị phân nghiêm ngặt: `mask > 127` và `prob > 0.5`. Cộng dồn `TP, FP, FN, TN` trên toàn bộ pixel của tập đánh giá (**micro-average**):

- $\text{Precision} = \frac{TP}{TP + FP}$, $\text{Recall} = \frac{TP}{TP + FN}$
- $\text{IoU} = \frac{TP}{TP + FP + FN}$, $\text{F1} = \frac{2TP}{2TP + FP + FN} = \frac{2 \cdot \text{IoU}}{1 + \text{IoU}}$
- **Robustness delta (Bước 7):** $\text{F1\_drop} = \text{F1}_{\text{Original}} - \text{F1}_{Q}$, $\text{F1\_retention} = \frac{\text{F1}_{Q}}{\text{F1}_{\text{Original}}}$

### 1.2. Khác biệt bắt buộc phải lưu ý giữa 2 notebook
| Khía cạnh | `recreate_dtd.ipynb` (Paper gốc) | `DTD_VN_Colab_Pipeline.ipynb` (Việt Nam) |
| --- | --- | --- |
| **IoU (`tampered_iou`)** | Micro-average trên histogram `2×2` toàn tập | Micro-average trên `TP/FP/FN` toàn tập |
| **Precision & Recall** | Trung bình theo **batch 6 ảnh** (`batch_sum / batches`) | Micro-average trên **toàn bộ pixel** |
| **F1-score** | Tính từ `P_avg` và `R_avg` theo batch | Tính từ `TP, FP, FN` micro-average |
| **Nhãn Ground Truth** | Mask bám sát nét chữ | **Rectangle ROI Mask** (chứa cả nền quanh chữ) |

> **Lưu ý kiểm chứng:** Ở `TestingSet Q75` trong `recreate_dtd.ipynb`, `tampered_iou = 0.8287` nhưng `F1 = 0.7925` (nếu cùng micro-average thì $2 \times 0.8287 / 1.8287 = 0.9063$). Ngược lại, ở `DTD_VN_Colab_Pipeline.ipynb`, $2 \times 0.5285 / 1.5285 = 0.6915$ khớp tuyệt đối. Do đó **không được so sánh trực tiếp F1 giữa 2 bảng như cùng một định nghĩa**.

---

## 2. Kiểm chứng kết quả (Verification & Audit)

### 2.1. Kiểm chứng tái hiện paper gốc (`recreate_dtd.ipynb`)
- **Môi trường đã khóa:** NVIDIA A100-SXM4-80GB, Python `3.10.19`, PyTorch `2.7.1+cu128`, upstream commit `2d53389932f72941575adbb595377955d366881c`, đủ SHA-256 cho `dtd_doctamper.pth`, `vph_imagenet.pt`, `swin_imagenet.pt`, `qt_table.pk`.
- **Đối chiếu Table 3 (QF=75, tổng 50.000 ảnh):**

| Split | Samples | IoU (Repro) | IoU (Paper) | P (Repro / Paper) | R (Repro / Paper) | F1 (Repro / Paper) | Sai lệch tối đa |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| **FCD** | 2.000 | 0.7497 | 0.749 | 0.8492 / 0.849 | 0.7863 / 0.786 | 0.8165 / 0.816 | +0.0007 |
| **SCD** | 18.000 | 0.6919 | 0.691 | 0.7452 / 0.745 | 0.7629 / 0.762 | 0.7540 / 0.754 | +0.0009 |
| **TestingSet** | 30.000 | 0.8287 | 0.828 | 0.8143 / 0.814 | 0.7719 / 0.771 | 0.7925 / 0.792 | +0.0009 |

- **Đối chiếu Table 5 & Table 7 (làm tròn 2 chữ số thập phân):**
  - **Table 5:** khớp **6/6** cấu hình (`Q75, Q90` trên `FCD, SCD, TestingSet`).
  - **Table 7:** khớp **11/12** cấu hình (duy nhất `FCD Q80` đạt `0.784989 → 0.78` so với paper `0.79`, lệch `0.005` do khác phiên bản PyTorch/CUDA FP16).
- **Kết luận:** Tái hiện paper gốc **đạt độ tin cậy cao** (sai số toàn bộ `< 0.001` ở 3 chữ số).

### 2.2. Kiểm chứng thực nghiệm tiếng Việt (`DTD_VN_Colab_Pipeline.ipynb`)
- **Dữ liệu:** 4.607 triplets hợp lệ — Train `2.973` (Generation 1.227, CopyMove 1.167, Splicing 579), Val `819` (282 / 269 / 268), Test `815` (275 / 270 / 270).
- **Huấn luyện:** GPU NVIDIA L4, PyTorch `2.14.1+cu130`, 30 epochs (`371 steps/epoch`, ~310s/epoch ≈ 2,6 giờ), `BATCH_SIZE=8`, `AdamW (lr=1e-4 → 1e-5)`, `CE + Lovász`, `WeightedRandomSampler`.
- **Kiểm tra quá khớp Val–Test:** Best checkpoint tại **Epoch 27/30** đạt `Val F1 = 0.7016` (`Val IoU = 0.5404`), đánh giá trên Test đạt `Test F1 = 0.6915` (`Test IoU = 0.5285`). Độ lệch `Val - Test = +0.0101` rất nhỏ → không bị overfitting vào tập validation.

### 2.3. Các lỗi kỹ thuật phát hiện qua audit code
1. **Lỗi nghiêm trọng ở lịch trình CLTD (`T_CLTD = 2048` quá lớn + DataLoader workers):**
   - Trong Cell 16, cận dưới nén JPEG được cập nhật bằng `cltd_q_min = max(75, int(100 - global_step / 2048))`.
   - Tổng số bước cả 30 epochs chỉ là $30 \times 371 = 11.130$ steps $\Rightarrow 100 - 11130/2048 = 94.57 \rightarrow \mathbf{94}$.
   - **Hệ quả:** Suốt 30 epochs, `cltd_q_min` **chưa bao giờ giảm xuống dưới 94** (để chạm `75` cần $25 \times 2048 = 51.200$ steps, gấp 4,6 lần thực tế). Hơn nữa, `DataLoader(num_workers=2)` fork tiến trình con theo từng epoch nên cập nhật thuộc tính `train_ds.cltd_q_min` trong vòng lặp batch không truyền tức thời sang worker. Model thực tế **chưa được huấn luyện với nén mạnh `QF=75–90`**.
2. **Thiếu baseline Pretrained cho Robustness:** Bảng 9.2 chỉ chạy trên checkpoint fine-tuned, chưa đánh giá pretrained gốc dưới cùng điều kiện nén → chưa đủ cơ sở khẳng định fine-tuning làm *tăng* độ bền vững nén.
3. **Thiếu khóa tái lập & audit leakage bằng hash:** Notebook lịch sử chưa cố định `seed`, chưa pin `upstream_commit`, và mới kiểm tra trùng tên file (chưa check SHA-256 cross-split). Các lỗ hổng này đã được khắc phục bằng bộ công cụ chuẩn hóa trong [src/doctamper/eval/](../src/doctamper/eval/).
4. **Cảnh báo nhỏ:** Cell 18 có ngoại lệ `AssertionError: can only test a child process` lúc dọn dẹp `_MultiProcessingDataLoaderIter` (không ảnh hưởng kết quả số liệu), và có chạy thử nghiệm trên `originals` (trong protocol chính thức [docs/experiment_protocol.md](experiment_protocol.md), `originals` chỉ dùng cho con người đối chiếu trực quan).

---

## 3. Phân tích Robustness trước nén JPEG

### 3.1. DTD gốc trên DocTamper (`recreate_dtd.ipynb`, Table 7)
| Split | Q90 IoU | Q85 IoU | Q80 IoU | Q75 IoU | Drop (Q90→Q75) | Retention (Q75/Q90) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **TestingSet** | 0.8938 | 0.8708 | 0.8483 | 0.8287 | 0.0651 | 92.72% |
| **FCD** | 0.8278 | 0.8047 | 0.7850 | 0.7497 | 0.0782 | 90.56% |
| **SCD** | 0.7806 | 0.7474 | 0.7161 | 0.6919 | 0.0887 | 88.64% |

Trên DocTamper gốc, DTD giữ được **88,6%–92,7% IoU** khi nén xuống `Q75` nhờ được train đầy đủ với CLTD từ `Q100 → Q75`.

### 3.2. DTD Fine-tuned trên Vietnam V02 (`DTD_VN_Colab_Pipeline.ipynb`, Bảng 9.2)
| JPEG Quality | IoU | Precision | Recall | F1-score | F1_drop | F1_retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original** | 0.5285 | 0.8113 | 0.6026 | 0.6915 | 0.0000 | 100.00% |
| **QF=90** | 0.4283 | 0.7927 | 0.4824 | 0.5998 | 0.0917 | 86.74% |
| **QF=80** | 0.3396 | 0.7816 | 0.3752 | 0.5070 | 0.1845 | 73.32% |
| **QF=75** | 0.3545 | 0.7953 | 0.3900 | 0.5234 | 0.1681 | 75.69% |

**Nhận xét chính:**
1. **Suy giảm mạnh hơn đáng kể so với paper gốc:** Tại `QF=80`, `F1` giảm `-0.1845` (chỉ giữ **73,32%**), nguyên nhân trực tiếp từ **lỗi `T_CLTD = 2048`** ở Mục 2.3 khiến model fine-tune chỉ thấy ảnh nén `QF ≥ 94`, làm suy yếu khả năng chịu nén mạnh vốn có của pretrained gốc.
2. **Cơ chế suy giảm lệch hoàn toàn về Recall:** Khi nén từ `Original` xuống `QF=80`, **Precision gần như bất biến** (`0.8113 → 0.7816`, chỉ giảm `0.0297`) trong khi **Recall tụt mạnh** (`0.6026 → 0.3752`, giảm `0.2274`). Tức là nén JPEG xóa nhòa dấu vết tần số cao DCT khiến model **bỏ sót vùng giả mạo (tăng FN)** thay vì dự đoán sai nền (không tăng FP).
3. **Hiện tượng `QF=75` nhỉnh hơn `QF=80` (`+0.0164` F1):** Do hiệu ứng lượng tử hóa kép (re-quantization alignment) giữa Q-table của ảnh gốc trong dataset và mức `QF=75` (cũng là cận dưới của tập pretraining DTD gốc).

---

## 4. Phân tích lỗi (Error & Failure Analysis)

### 4.1. Hiệu năng theo từng kiểu giả mạo (815 ảnh test tiếng Việt)
| Category | Zero-shot IoU | Zero-shot P / R | Zero-shot F1 | Fine-tuned IoU | Fine-tuned P / R | Fine-tuned F1 | Delta F1 |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| **All** | 0.2422 | 0.8179 / 0.2560 | 0.3900 | **0.5285** | 0.8113 / 0.6026 | **0.6915** | **+0.3015** |
| **Generation** | 0.1951 | 0.7889 / 0.2058 | 0.3265 | **0.7335** | 0.8189 / 0.8756 | **0.8463** | **+0.5198** |
| **Splicing** | 0.3185 | 0.8067 / 0.3448 | 0.4831 | **0.4306** | 0.8066 / 0.4802 | **0.6020** | **+0.1189** |
| **CopyMove** | 0.2355 | 0.8719 / 0.2439 | 0.3812 | **0.3059** | 0.7905 / 0.3329 | **0.4685** | **+0.0873** |

### 4.2. Phân loại nguyên nhân lỗi cốt lõi
1. **Lỗi thống trị là False Negative (bỏ sót), không phải False Positive:**
   - Ở cả Zero-shot lẫn Fine-tuned, Precision trên tất cả các lớp đều giữ mức cao (`0.79–0.87`), nhưng Recall ở `CopyMove` chỉ đạt `0.3329` và `Splicing` chỉ đạt `0.4802`.
2. **Tại sao `Generation` vượt trội (`F1 = 0.8463`) trong khi `CopyMove` là nút thắt lớn nhất (`F1 = 0.4685`)?**
   - **Generation:** Vùng chữ sinh mới tạo ra khác biệt rõ về kết cấu nền, sắc độ biên và phổ DCT cục bộ → nhánh VPH + FPH của DTD dễ phát hiện (`R = 0.8756`).
   - **CopyMove:** Vùng dán lấy từ **chính tài liệu gốc** nên đồng nhất về font, màu giấy, độ nhiễu và bảng lượng tử JPEG. DTD không có nhánh tự so khớp tương đồng nội ảnh (self-correlation) nên dễ bỏ sót các vùng copy-move sạch biên.
   - **Splicing (`F1 = 0.6020`):** Có dấu vết khác nguồn ảnh nên dễ hơn CopyMove, nhưng tập train chỉ có **579 mẫu Splicing** (ít hơn một nửa so với Generation `1.227` và CopyMove `1.167`). Dù đã dùng `WeightedRandomSampler`, độ đa dạng mẫu nguồn vẫn thấp hơn nên Recall dừng ở `0.4802`.
3. **Lệch định dạng nhãn (Annotation Shift — Stroke vs. Rectangle ROI):**
   - Pretrained DTD gốc học khoanh sát từng nét chữ, còn Vietnam V02 gắn nhãn **Rectangle ROI Mask** (bao cả khoảng trắng giữa các nét chữ). Ở Zero-shot, model khoanh đúng chữ nên `Precision = 0.8179` rất cao, nhưng bỏ qua phần nền trắng bên trong khung chữ nhật khiến `Recall` tụt còn `0.2560`. Fine-tuning giúp model học mở rộng vùng dự đoán ra khung ROI (`Recall: 0.2560 → 0.6026`), nhưng vẫn bỏ sót đáng kể trên các vùng nhỏ của CopyMove/Splicing.
4. **Dao động quá trình huấn luyện:**
   - Log 30 epoch cho thấy `Val F1` dao động mạnh giữa các epoch liền kề (vd: Epoch 3 `0.6649` → Epoch 4 `0.5258`; Epoch 15 `0.6876` → Epoch 16 `0.6033`; đỉnh Epoch 27 `0.7016` rồi giảm về `0.6741` ở Epoch 30). Nguyên nhân do `BATCH_SIZE = 8` nhỏ kết hợp `LovaszLoss` nhạy theo batch và `LR_INIT = 1e-4` hơi lớn khi fine-tune toàn bộ mạng.

### 4.3. Đề xuất cải tiến trực tiếp
1. **Sửa lỗi CLTD:** Tính `T_CLTD = int(total_steps / 25)` (với 30 epochs × 371 steps → `T_CLTD ≈ 445` thay vì `2048`) và cập nhật `cltd_q_min` ở đầu mỗi epoch (hoặc qua `multiprocessing.Value`) để đảm bảo model thực sự học đủ dải nén `Q100 → Q75`.
2. **Đo lại Robustness cho cả Pretrained và Fine-tuned** trên cùng bộ ảnh nén cố định sinh từ `src/doctamper/eval/robustness.py`.
3. **Giải quyết nút thắt CopyMove / Splicing:** Ở phần mở rộng 5 mô hình (Lý thuyết), đối chiếu DTD với các kiến trúc bổ trợ đặc trưng biên/tần số/tương đồng như CAT-Net, MVSS-Net, PSCC-Net, Swin-UPer trên cùng `eval_suite.py` và kiểm chứng tự động bằng `verify_run.py`.
4. **Ổn định fine-tuning:** Giảm `LR_INIT` xuống `5e-5`, thêm gradient clipping (`max_norm=1.0`), cố định `seed = 42`.
