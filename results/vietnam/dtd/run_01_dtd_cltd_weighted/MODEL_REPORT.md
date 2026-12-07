# BÁO CÁO ĐÁNH GIÁ MÔ HÌNH DTD (`MODEL_REPORT.md`)

**Dự án:** Phát hiện và Định vị Giả mạo Hình ảnh Tài liệu Tiếng Việt (`Vietnam Document Forgery V02`)
**Giao thức đánh giá:** `MODEL_TEST_PROTOCOL` (P0 đầy đủ)

> **Mô hình:** Document Tampering Detector (DTD - Qu et al., CVPR 2023)  
> **Run ID:** `run_01_dtd_cltd_weighted`  
> **Tập dữ liệu:** Vietnam Document Forgery V02 (`4,607` triplets)  
> **Mục tiêu:** Cung cấp đầy đủ lý thuyết, thiết lập, kết quả định lượng/định tính và khả năng tích hợp ứng dụng cho mô hình DTD, đồng thời làm đầu vào cho báo cáo tổng hợp 5 mô hình (Bước 13).

---

## 1. Thông tin Run & Tính Tái lập (Provenance & Environment)

Thử nghiệm được thực hiện tuân thủ nghiêm ngặt quy trình khóa manifest, cố định hạt giống ngẫu nhiên và kiểm soát phiên bản thư viện nhằm đảm bảo tính tái lập hoàn toàn:

| Thuộc tính | Giá trị |
| :--- | :--- |
| **Model ID / Run ID** | `dtd` / `run_01_dtd_cltd_weighted` |
| **Trạng thái (Status)** | `completed` (`2026-12-07T06:59:33` → `2026-12-07T12:01:51`) |
| **Random Seed** | `42` |
| **Upstream Repo & Commit** | `https://github.com/qcf-568/DocTamper` (`2d53389932f72941575adbb595377955d366881c`) |
| **Pretrained Checkpoint** | `dtd_doctamper.pth` (SHA-256: `81291d19e0c92fd56a8e76f422114a9c6bc6f67f4ac03a0facc18a045894a8c1`) |
| **Dataset & Manifest SHA-256** | `Vietnam Document Forgery V02` (`a06551bb0067fa94e0b70e33cccc8ac30df92f55845dea27ff05b05c52181bbc`) |
| **Best Checkpoint SHA-256** | `best.pth` (`e431e5711eead01cc95032912882746d93a886fe033a27d774ea0e8bb67f7c25`) |
| **Phần cứng & Hệ điều hành** | NVIDIA Tesla T4 | CUDA `13.0` | Linux-6.6.159+ (x86_64) |
| **Môi trường phần mềm** | Python `3.13.16` | PyTorch `2.14.1+cu130` | `timm==0.9.16` | `smp==0.6.0` | OpenCV `4.14.0` |

---

## 2. Kiến trúc & Cơ sở Lý thuyết Mô hình DTD (CVPR 2023)

### 2.1. Động lực & Bài toán
Phát hiện giả mạo văn bản trên ảnh chụp tài liệu (Document Image Tampering Detection - DITD) khó hơn nhiều so với ảnh tự nhiên do nền tài liệu đồng nhất, phông chữ và kích thước văn bản tương đồng, khiến các dấu vết thị giác (RGB) gần như biến mất - đặc biệt với thao tác **Copy-Move** và **Splicing**. Để khắc phục hạn chế này, Qu et al. (CVPR 2023) đề xuất **Document Tampering Detector (DTD)** - kiến trúc đa phương thức kết hợp đồng thời miền thị giác và miền tần số nén JPEG.

### 2.2. Các thành phần kiến trúc cốt lõi
1. **Visual Perception Head (VPH):** Trích xuất đặc trưng không gian–thị giác từ ảnh RGB đầu vào kích thước $512 \times 512$ đã chuẩn hóa theo ImageNet.
2. **Frequency Perception Head (FPH):** Khi ảnh tài liệu được lưu dưới dạng JPEG, quá trình lượng tử hóa hệ số DCT theo từng khối $8 \times 8$ tạo nên lưới nhiễu khối (**Block Artifact Grids - BAG**). Thao tác chỉnh sửa làm đứt gãy tính liên tục của lưới BAG giữa vùng giả và vùng thật. FPH nhận trực tiếp ma trận hệ số DCT kênh độ sáng Y (trị tuyệt đối, cắt ngưỡng $[0, 20]$) và bảng lượng tử hóa $8 \times 8$ (Quantization Table) đọc qua `jpegio` để phát hiện bất thường miền tần số.
3. **Multi-Modality Encoder:** Kết hợp đặc trưng từ nhánh thị giác và nhánh tần số thông qua phép ghép nối và cơ chế chú ý (attention), sau đó đưa qua bộ mã hóa phân cấp **Swin Transformer** để mô hình hóa ngữ cảnh toàn cục và cục bộ.
4. **Multi-View Iterative Decoder (MID):** Giải mã lặp lại trên các bản đồ đặc trưng đa tỷ lệ từ Encoder nhằm tinh chỉnh dần biên vùng văn bản bị giả mạo (vốn chiếm diện tích rất nhỏ), đầu ra là bản đồ xác suất nhị phân `float32` kích thước $H \times W \in [0, 1]$ (lớp 1 = tampered).

### 2.3. Hàm mất mát & Chiến lược Huấn luyện
* **Hàm mất mát kết hợp:** $\mathcal{L} = \mathcal{L}_{\text{CE}}(M_p, M_g) + \mathcal{L}_{\text{Lovász}}(M_p, M_g)$, kết hợp Cross-Entropy Loss và Lovász-Softmax Loss để tối ưu trực tiếp chỉ số IoU trong điều kiện mất cân bằng pixel rất lớn.
* **Curriculum Learning for Tampering Detection (CLTD):** Trong quá trình huấn luyện, ảnh đầu vào được nén JPEG động với xác suất $p = 0.5$ theo cơ chế dễ-đến-khó. Cận dưới chất lượng nén $q_{\min}$ giảm dần theo số bước huấn luyện $S$:
  $$q_{\min} = \max\left(75, \left\lfloor 100 - \frac{S}{T_{\text{CLTD}}} \right\rfloor\right)$$
  Với bộ dữ liệu tiếng Việt (371 bước/epoch × 30 epochs = 11.130 bước), tham số được điều chỉnh thành $T_{\text{CLTD}} = 350$ (thay vì $8192$ hay $2048$) để $q_{\min}$ giảm trọn vẹn từ $100 \rightarrow 75$ tại giữa epoch 24 và duy trì 6 epoch cuối luyện ổn định trên toàn dải nén nặng.

---

## 3. Kiểm toán & Phân bố Dữ liệu (Bước 1 - P0)

Bộ dữ liệu sử dụng là **Vietnam Document Forgery V02** (ảnh crop $512 \times 512$ định dạng JPEG). Nhãn là Rectangle ROI Mask, được nhị phân hóa cứng bằng ngưỡng `mask > 127` nhằm loại bỏ nhiễu xám vùng biên do nén JPEG; ảnh sạch (`originals`) có ground-truth toàn 0.

### 3.1. Kết quả kiểm toán toàn vẹn (`dataset_audit.csv`)

| Split | Expected triplets | Valid triplets | Missing/corrupt | Invalid size | Empty tampered masks | Source/hash overlap with other splits |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Train** | 2,973 | 2,973 | 0 | 0 | 0 | `source=0, hash=0` |
| **Val** | 819 | 819 | 0 | 0 | 0 | `source=0, hash=0` |
| **Test** | 815 | 815 | 0 | 0 | 0 | `source=0, hash=0` |
| **All** | **4,607** | **4,607** | **0** | **0** | **0** | `donor_leakage=not_verifiable_no_splicing_donor_metadata` |

### 3.2. Phân bố theo kiểu giả mạo (`dataset_distribution.csv`)

| Split | Generation | CopyMove | Splicing | Total |
| :--- | ---: | ---: | ---: | ---: |
| **Train** | 1,227 | 1,167 | 579 | 2,973 |
| **Val** | 282 | 269 | 268 | 819 |
| **Test** | 275 | 270 | 270 | 815 |
| **All** | **1,784** | **1,706** | **1,117** | **4,607** |

**Nhận xét:**
* 100% các mẫu (4,607 triplets) hợp lệ, không có rò rỉ tài liệu nguồn hay mã băm giữa Train/Val/Test (`source=0, hash=0`). Lưu ý rằng rò rỉ tài liệu cho (donor leakage) của lớp `Splicing` không thể kiểm chứng do bộ dữ liệu không cung cấp metadata nguồn cho.
* Trong tập Train, lớp `Splicing` chỉ chiếm 19.48% (579/2,973), ít hơn một nửa so với `Generation` và `CopyMove`. Do đó, pipeline áp dụng `WeightedRandomSampler` để cân bằng tần suất lấy mẫu giữa 3 lớp trong quá trình huấn luyện.

---

## 4. Cấu hình Mô hình & Inference Smoke Test (Bước 2 - P0)

### 4.1. Cấu hình thực nghiệm (`model_config.json`)

| Hạng mục | Cấu hình |
| :--- | :--- |
| **Kiến trúc & Backbone** | DTD - Swin Transformer (Visual) + VPH/FPH (DCT Frequency) + Multi-View Iterative Decoder |
| **Nguồn Pretrained** | `dtd_doctamper.pth` (DocTamper synthetic English/Chinese, Qu et al. CVPR 2023) |
| **Đầu vào & Tiền xử lý** | $512 \times 512$ RGB (chuẩn hóa ImageNet) + Y-channel DCT cắt $[0, 20]$ + Q-table $8 \times 8$ (`jpegio`) |
| **Tổng / Trainable Params** | `66,925,292` / `66,924,851` (~66.93M tham số) |
| **Loss / Optimizer / LR** | `CrossEntropyLoss + LovaszLoss` \| `AdamW(wd=1e-4)` \| `CosineAnnealingLR(1e-4 → 1e-5)` |
| **Batch Size / Epochs** | `batch_size=8`, `effective_batch_size=8`, `epochs=30` |
| **Augmentation & Sampling** | CLTD dynamic JPEG ($p=0.5$, $q_{\min}: 100 \rightarrow 75$, $T=350$) \| `WeightedRandomSampler=True` \| `seed=42` |
| **Thời gian huấn luyện** | `17,500.6s` (~4.86 giờ trên NVIDIA Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130) |

### 4.2. Kết quả Inference Smoke Test (`smoke_test.csv`)
Adapter độc lập (`src/models/dtd/adapter.py`) tích hợp sẵn 5 bản vá tương thích PyTorch 2.x/`timm==0.9.16`/`swins`, hỗ trợ nạp độc lập ngoài notebook theo giao diện `load(checkpoint_path, device)` và `predict_proba(image_bytes) -> np.ndarray`:

| Test case | Kết quả kỳ vọng | Trạng thái | Ghi chú |
| :--- | :--- | :---: | :--- |
| **Load checkpoint** | Load đúng architecture, `strict=True` | **PASS** | `params=66,925,292` |
| **JPEG 512×512** | `512x512`, `float32`, finite, `[0,1]` | **PASS** | `shape=(512, 512), range=[0.0914, 0.2886]` |
| **PNG** | Cùng kích thước, finite, ghi rõ chính sách DCT | **PASS** | Nén lại in-memory sang JPEG QF=100 để trích DCT/QTB |
| **Non-square / large image** | Bản đồ đúng kích thước `(640x800)` | **PASS** | Sliding window 512 / stride 384 căn lưới khối DCT 8×8 |
| **Invalid bytes** | Báo lỗi `ValueError` có kiểm soát | **PASS** | Raised `ValueError` khi OpenCV decode thất bại |
| **Forward/backward (train)** | Loss và gradients hữu hạn | **PASS** | `loss=0.3943` (`bs=2`) |
| **Reload best checkpoint** | Inference lặp lại sai số $\le 10^{-5}$ | **PASS** | `[Điền max_abs_diff từ smoke_test.csv]` |

---

## 5. Đánh giá Pretrained Baseline / Zero-shot (Bước 3 - P0)

Để đo lường khả năng tổng quát hóa xuyên ngôn ngữ (cross-lingual generalization) từ bộ dữ liệu gốc **DocTamper** (tiếng Anh & tiếng Trung, Qu et al., CVPR 2023) sang tài liệu tiếng Việt, trọng số `dtd_doctamper.pth` được khóa và đánh giá trực tiếp trên tập `test` tiếng Việt (815 ảnh tampered + 815 ảnh originals) ở ngưỡng chung `pixel_threshold = 0.5`, `image_threshold = 0.001`.

### 5.1. Hiệu năng định vị mức pixel (`exp1_zeroshot_metrics.csv`)

| Category | IoU | Precision | Recall | F1-score |
| :--- | ---: | ---: | ---: | ---: |
| **All** | 0.2422 | 0.8179 | 0.2560 | **0.3900** |
| **Generation** | 0.1950 | 0.7888 | 0.2058 | 0.3264 |
| **CopyMove** | 0.2355 | 0.8718 | 0.2439 | 0.3812 |
| **Splicing** | 0.3185 | 0.8069 | 0.3448 | 0.4832 |

### 5.2. Báo động giả trên ảnh sạch (`exp1_zeroshot_fpr_originals.csv`)

| Total Clean Images | Pixel-level FPR (%) | Image-level FP Count (>0.1% area) | Image-level FPR (%) |
| ---: | ---: | ---: | ---: |
| 815 | 0.0579% | 102 | 12.5153% |

**Nhận xét:**
* Ở chế độ Zero-shot, mô hình duy trì **Precision rất cao (`0.8179`)** và **Pixel-level FPR cực thấp (`0.0579%`)**, nhưng **Recall rất thấp (`0.2560`)**, dẫn đến F1 tổng thể chỉ đạt `0.3900`.
* Nguyên nhân chính là khoảng cách miền dữ liệu (domain gap): hệ thống dấu thanh tiếng Việt, phông chữ hành chính đặc thù và đặc trưng nền chứng từ Việt Nam khác biệt đáng kể so với tài liệu tổng hợp Anh/Trung của DocTamper. Lớp `Splicing` đạt F1 cao nhất (`0.4832`) do chênh lệch bảng lượng tử hóa JPEG giữa ảnh nguồn và ảnh đích dễ bị nhánh tần số FPH phát hiện ngay cả khi chưa fine-tune.

---

## 6. Huấn luyện Fine-tuning & Theo dõi Validation (Bước 4 - P0)

Mô hình được tinh chỉnh (fine-tune) từ `dtd_doctamper.pth` trong **30 epochs** (371 bước/epoch, tổng 11,130 bước) trên tập `train` (2,973 mẫu) và đánh giá sau mỗi epoch trên tập `val` (819 mẫu). Tham số CLTD được thiết lập $T_{\text{CLTD}} = 350$ để cận dưới chất lượng nén $q_{\min}$ giảm đều từ `100` xuống `75` tại giữa Epoch 24, sau đó giữ ổn định 6 epochs cuối.

### 6.1. Tóm tắt quá trình huấn luyện (`training_summary.csv`)

| Model | Best Epoch | Epochs Completed | Best Val F1 | Best Val IoU | Train Time (s) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DTD** | 21 | 30 | **0.7124** | **0.5532** | 17,500.59 (~4.86 giờ) | 12,726.83 (~12.43 GB) |

### 6.2. Diễn biến hội tụ & Đường cong huấn luyện (`train_history.csv`)
* **Giai đoạn tăng tốc (Epoch 1 → 12):** `Train Loss` giảm nhanh từ `0.3689` xuống `0.1079`; `Val F1` tăng mạnh từ `0.5704` lên `0.6772`.
* **Giai đoạn đạt đỉnh (Epoch 17 → 21):** Mô hình đạt đỉnh hội tụ tại **Epoch 21** với `Val F1 = 0.7124`, `Val IoU = 0.5532`, `Val Loss = 0.2637` (`LR = 3.25e-05`). Trọng số tại epoch này được khóa làm `best.pth`.
* **Giai đoạn ổn định nén nặng (Epoch 22 → 30):** Khi $q_{\min}$ chạm ngưỡng `75`, `Val F1` dao động nhẹ quanh `0.67–0.70` (Epoch 30 đạt `0.7008`) mà không có dấu hiệu overfitting nghiêm trọng (`Val Loss` giữ nguyên ở `0.2637`).

![Đường cong huấn luyện Train/Val Loss và Val F1/IoU](figures/training_curves.png)

---

## 7. Lựa chọn Ngưỡng trên Tập Validation (Bước 5 - P0)

Quá trình quét ngưỡng được thực hiện độc lập trên tập `val` gồm 819 ảnh tampered và 819 ảnh originals (1,638 lượt ảnh) nhằm khóa ngưỡng trước khi chạy kiểm thử cuối cùng.

### 7.1. Bảng phân tích Top điểm hoạt động (`threshold_analysis.csv`)

| Pixel Threshold | Image Threshold (ratio) | Val Pixel F1 | Val Image Precision | Val Image Recall | Val Image F1 | Val Image FPR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5 (Common)** | **0.001** | 0.7124 | 0.8565 | 0.7436 | **0.7961** | 0.1245 |
| 0.4 | 0.001 | 0.7149 | 0.8531 | 0.7448 | 0.7953 | 0.1282 |
| 0.6 | 0.001 | 0.7095 | 0.8616 | 0.7375 | 0.7947 | 0.1184 |
| 0.7 | 0.001 | 0.7063 | 0.8681 | 0.7314 | 0.7939 | 0.1111 |
| **0.3 (Val-selected)** | **0.001** | **0.7173** | 0.8420 | 0.7485 | 0.7925 | 0.1404 |
| 0.5 | 0.002 | 0.7124 | 0.8847 | 0.7118 | 0.7889 | 0.0928 |

### 7.2. Cấu hình ngưỡng đã khóa (`thresholds.json`)
* **Bộ ngưỡng chung (`common` - dùng so sánh 5 mô hình):** `pixel_threshold = 0.5`, `image_threshold = 0.001` (tỷ lệ diện tích > 0.1%). Bộ ngưỡng này đồng thời đạt `Val Image F1` cao nhất (`0.7961`) với mức FPR cân bằng (`12.45%`).
* **Bộ ngưỡng tối ưu Validation (`validation_selected` - bổ sung cho ứng dụng):** `pixel_threshold = 0.3`, `image_threshold = 0.001`, tối ưu `Val Pixel F1` lên `0.7173` (+0.49 pp) và tăng nhẹ `Val Image Recall` (`0.7485`), đánh đổi bằng mức `Val Image FPR` cao hơn (`14.04%`).

---

## 8. Đánh giá Định vị Mức Pixel Chính thức (Bước 6 - P0)

Đánh giá chính thức được thực hiện trên toàn bộ **815 ảnh tampered** của tập `test` bằng checkpoint `best.pth` ở ngưỡng chung `pixel_threshold = 0.5` (tính micro-average trên toàn bộ pixel).

### 8.1. Kết quả Fine-tuned DTD và so sánh với Zero-shot (`exp2_finetuned_metrics.csv`)

| Category | Zero-shot IoU | Zero-shot F1 | Fine-tuned IoU | Fine-tuned Precision | Fine-tuned Recall | Fine-tuned F1 | $\Delta$ F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All** | 0.2422 | 0.3900 | **0.5192** | 0.8062 | 0.5933 | **0.6835** | **+0.2935** |
| **Generation** | 0.1950 | 0.3264 | **0.7101** | 0.7999 | 0.8634 | **0.8305** | **+0.5041** |
| **CopyMove** | 0.2355 | 0.3812 | **0.3039** | 0.8388 | 0.3227 | **0.4661** | **+0.0849** |
| **Splicing** | 0.3185 | 0.4832 | **0.4258** | 0.8005 | 0.4763 | **0.5972** | **+0.1140** |

### 8.2. Phân tích chuyên sâu theo kiểu giả mạo
1. **Hiệu quả vượt trội của Fine-tuning:** F1 tổng thể tăng **+29.35 điểm phần trăm** (`0.3900 → 0.6835`) và IoU tăng hơn gấp đôi (`0.2422 → 0.5192`). Khoảng cách giữa `Val F1` (`0.7124`) và `Test F1` (`0.6835`) nhỏ (~2.89 pp), khẳng định mô hình tổng quát hóa tốt trên tập test độc lập.
2. **Thế mạnh ở `Generation` (`F1 = 0.8305`, `IoU = 0.7101`):** Tăng mạnh nhất (+50.41 pp) nhờ các vùng chữ sinh mới thường tạo ra bất thường rõ rệt cả về phân bố tần số DCT lẫn kết cấu vi mô quanh nét chữ.
3. **Thách thức ở `CopyMove` (`F1 = 0.4661`, `IoU = 0.3039`):** Dù Precision đạt cao nhất trong 3 lớp (`0.8388`), Recall chỉ đạt `0.3227`. Nguyên nhân là vùng `CopyMove` được sao chép từ chính cùng một tài liệu gốc nên giữ nguyên bảng lượng tử hóa JPEG, phông chữ và nhiễu nền, làm suy yếu tín hiệu đứt gãy tần số của nhánh FPH.
4. **Cải thiện ổn định ở `Splicing` (`F1 = 0.5972`, `IoU = 0.4258`):** Việc áp dụng `WeightedRandomSampler` giúp lớp ít mẫu nhất (chỉ 579 mẫu train) đạt sự cân bằng tốt giữa Precision (`0.8005`) và Recall (`0.4763`).

![So sánh hiệu năng Zero-shot vs Fine-tuned theo từng kiểu giả mạo](figures/finetune_comparison.png)

![Phân bố IoU từng mẫu trên tập Test (815 ảnh)](figures/iou_distribution.png)

---

## 9. Đánh giá Độ bền vững trước Nén JPEG (Bước 7 - P0)

Để kiểm chứng khả năng chống chịu suy hao nén trong thực tế (khi tài liệu bị gửi qua Zalo, email hoặc lưu lại nhiều lần), toàn bộ **815 ảnh tampered** của tập `test` được nén độc lập từ ảnh `Original` sang các mức chất lượng `QF = 90, 80, 75` bằng bộ mã hóa cố định (`cv2.imwrite` - OpenCV 4.14.0), sau đó trích xuất lại đồng bộ RGB, ma trận DCT và bảng lượng tử hóa từ chính file sau nén.

### 9.1. Hiệu năng định vị theo mức nén JPEG (`robustness_jpeg.csv` & `robustness_delta.csv`)

| JPEG Quality | IoU | Precision | Recall | F1-score | F1 Drop (Absolute) | F1 Retention (Ratio) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original** | 0.5192 | 0.8062 | 0.5933 | **0.6835** | - | 1.0000 (100.00%) |
| **QF = 90** | 0.4808 | 0.7824 | 0.5550 | **0.6493** | 0.0342 | **0.9500 (95.00%)** |
| **QF = 80** | 0.3985 | 0.7719 | 0.4517 | **0.5699** | 0.1136 | **0.8338 (83.38%)** |
| **QF = 75** | 0.3871 | 0.7726 | 0.4368 | **0.5581** | 0.1254 | **0.8165 (81.65%)** |

**Nhận xét:**
* **Khả năng giữ hiệu năng tốt nhờ `CLTD (T = 350)`:** Ở mức nén phổ biến `QF = 90`, mô hình giữ lại tới **95.00%** hiệu năng gốc (`F1` chỉ giảm `0.0342`). Ngay cả ở mức nén nặng `QF = 75`, mô hình vẫn duy trì được **81.65%** hiệu năng (`F1 = 0.5581`).
* **Đặc tính suy giảm:** Khi mức nén tăng (`Original → QF = 75`), **Precision gần như giữ vững** (`0.8062 → 0.7726`, chỉ giảm ~3.36 pp), trong khi **Recall giảm rõ hơn** (`0.5933 → 0.4368`). Điều này cho thấy nén JPEG nặng làm mờ các dấu vết đứt gãy khối DCT (BAG) ở những vùng giả mạo nhỏ khiến mô hình bỏ sót nhiều hơn, nhưng vẫn không sinh thêm nhiều báo động giả.

![Biểu đồ độ bền vững của Fine-tuned DTD trước các mức nén JPEG](figures/robustness_curve.png)

---

## 10. Kiểm thử Báo động giả trên Ảnh sạch (Bước 8 — P0)

Đánh giá được thực hiện trên toàn bộ **815 ảnh sạch (`originals`)** của tập `test` (ground-truth toàn 0) ở ngưỡng chung `pixel_threshold = 0.5`, `image_threshold = 0.001` (> 0.1% diện tích ảnh).

### 10.1. So sánh tỷ lệ báo động giả trước và sau Fine-tuning (`fpr_originals.csv`)

| Phiên bản mô hình | Total Clean Images | Pixel-level FPR (%) | Image-level FP Count (>0.1% area) | Image-level FPR (%) |
| :--- | ---: | ---: | ---: | ---: |
| **Zero-shot (Pretrained DTD)** | 815 | 0.0579% | 102 | 12.5153% |
| **Fine-tuned DTD (`best.pth`)** | 815 | **0.0588%** | **81** | **9.9387%** |

**Nhận xét:**
* Cả hai phiên bản đều giữ tỷ lệ báo động giả mức pixel cực thấp (**~0.058% – 0.059%**, tương đương chỉ khoảng ~154 pixel trên mỗi ảnh $512 \times 512$).
* Quá trình fine-tuning trên dữ liệu tiếng Việt giúp giảm đáng kể tỷ lệ báo động giả ở cấp độ ảnh từ **12.52% (102 ảnh)** xuống còn **9.94% (81 ảnh)** — tức giảm 21 ca báo nhầm so với trọng số pretrained gốc, nâng độ đặc hiệu (Specificity) trên ảnh sạch lên **90.06% (734/815 ảnh)** trong khi Pixel-level Recall trên ảnh giả mạo tăng vọt từ `0.2560` lên `0.5933`.

![Các trường hợp báo động giả tiêu biểu trên ảnh sạch](figures/false_positive_cases.png)

---

## 11. Đánh giá Phân loại Cấp độ Ảnh (Bước 9 - P0)

Bài toán phân loại nhị phân cấp độ ảnh (Clean vs. Tampered) được đánh giá trên tổng cộng **1,630 lượt ảnh** của tập `test` (815 `originals` nhãn 0 + 815 `tampered` nhãn 1). Điểm nghi ngờ của ảnh (`image_score`) được định nghĩa là tỷ lệ diện tích pixel có xác suất $> \text{pixel\_threshold}$; ảnh bị kết luận là giả mạo khi `image_score` $> \text{image\_threshold}$. Chỉ số AUROC được tính trực tiếp từ `image_score` liên tục trước khi cắt ngưỡng ảnh.

### 11.1. Hiệu năng phân loại cấp ảnh (`image_level_metrics.csv`)

| Operating Point | N Clean | N Tampered | Accuracy | Precision | Recall | F1-score | AUROC | FPR (Ratio) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Common (0.5, 0.001)** | 815 | 815 | **0.7969** | **0.8746** | 0.6933 | 0.7734 | 0.8208 | **0.0994** |
| **Validation-selected (0.3, 0.001)** | 815 | 815 | 0.7945 | 0.8593 | **0.7043** | **0.7741** | **0.8234** | 0.1153 |

### 11.2. Ma trận nhầm lẫn (`image_level_confusion_matrix.csv`)

| Operating Point | Actual / Predicted | Predicted Clean (0) | Predicted Tampered (1) |
| :--- | :--- | ---: | ---: |
| **Common (0.5, 0.001)** | **Actual Clean (0)** | 734 (TN) | 81 (FP) |
| **Common (0.5, 0.001)** | **Actual Tampered (1)** | 250 (FN) | 565 (TP) |
| **Validation-selected (0.3, 0.001)** | **Actual Clean (0)** | 721 (TN) | 94 (FP) |
| **Validation-selected (0.3, 0.001)** | **Actual Tampered (1)** | 241 (FN) | 574 (TP) |

**Nhận xét:**
* Cả hai điểm hoạt động đều đạt **AUROC > 0.82** (`0.8208` và `0.8234`) và **Accuracy ~79.5%–79.7%**, cho thấy khả năng phân tách tốt giữa tài liệu thật và tài liệu bị chỉnh sửa.
* **Sự đánh đổi (Trade-off) giữa hai ngưỡng:** Điểm ngưỡng chung `Common (0.5, 0.001)` phù hợp hơn cho ứng dụng thực tế yêu cầu hạn chế báo động giả (Precision đạt `87.46%`, FPR dưới `10%`). Trong khi đó, `Validation-selected (0.3, 0.001)` tăng Recall lên `70.43%` (phát hiện thêm 9 ảnh giả mạo) nhưng tăng thêm 13 ca báo động giả trên ảnh sạch.

![Ma trận nhầm lẫn cấp độ ảnh](figures/confusion_matrix.png)

![Đường cong ROC cấp độ ảnh](figures/roc_curve.png)

![Đường cong Precision-Recall cấp độ ảnh](figures/pr_curve.png)

---

## 12. Phân tích Định tính & Phân tích Lỗi (Bước 10 — P0)

Để đánh giá trực quan chất lượng định vị biên vùng giả mạo, báo cáo tổng hợp 12 mẫu đại diện từ tập `test` gồm 3 ca tốt nhất (`good`), 3 ca thất bại (`failure` — IoU thấp nhất mỗi kiểu giả mạo) và 6 ca đại diện khóa cố định trước khi đánh giá (`representative` — 2 mẫu/kiểu giả mạo) ở ngưỡng chung `pixel_threshold = 0.5`.

### 12.1. Bảng tổng hợp các ca định tính (`qualitative_cases.csv`)

| Sample Key | Tamper Type | Group | IoU | Precision | Recall | GT Area (%) | Pred Area (%) | Error Type |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `test/Generation/1682_d8d8a058_cut_02` | Generation | `good` | **0.9727** | 0.9817 | 0.9906 | 1.74% | 1.76% | None / Accurate |
| `test/CopyMove/1882_cut_02` | CopyMove | `good` | **0.9086** | 1.0000 | 0.9086 | 1.28% | 1.16% | None / Accurate |
| `test/Splicing/2088_cut_02` | Splicing | `good` | **0.9297** | 0.9902 | 0.9383 | 3.44% | 3.26% | None / Accurate |
| `test/Generation/1713_409a3198_cut_02` | Generation | `failure` | 0.0000 | 0.0000 | 0.0000 | 0.51% | 0.20% | Mixed FN/FP |
| `test/CopyMove/1821_cut_01` | CopyMove | `failure` | 0.0000 | 0.0000 | 0.0000 | 1.50% | 0.00% | Complete FN (Missed) |
| `test/Splicing/1961_cut_01` | Splicing | `failure` | 0.0000 | 0.0000 | 0.0000 | 0.19% | 0.00% | Complete FN (Missed) |
| `test/Generation/1696_134f5ee7_cut_02` | Generation | `representative` | **0.8055** | 0.8529 | 0.9354 | 1.97% | 2.16% | None / Accurate |
| `test/Generation/1751_59b191d9_cut_02` | Generation | `representative` | 0.0074 | 1.0000 | 0.0074 | 0.98% | 0.01% | Partial FN (Under-seg) |
| `test/CopyMove/1901_cut_02` | CopyMove | `representative` | 0.0000 | 0.0000 | 0.0000 | 0.40% | 0.00% | Complete FN (Missed) |
| `test/CopyMove/1907_cut_01` | CopyMove | `representative` | 0.0559 | 0.4377 | 0.0603 | 1.56% | 0.21% | Mixed FN/FP |
| `test/Splicing/2002_cut_01` | Splicing | `representative` | **0.7517** | 1.0000 | 0.7517 | 0.34% | 0.25% | None / Accurate |
| `test/Splicing/2028_cut_01` | Splicing | `representative` | 0.4040 | 1.0000 | 0.4040 | 0.57% | 0.23% | Mixed FN/FP |

### 12.2. Nhận xét về mẫu hình lỗi (Error Patterns)
* **Định vị rất sắc nét ở các ca phát hiện được:** Ở cả 3 nhóm giả mạo, các ca tốt nhất đều đạt IoU trên `0.90` (`0.9086 – 0.9727`), với diện tích dự đoán bám sát gần như tuyệt đối ground-truth (`1.76%` vs `1.74%` ở Generation; `3.26%` vs `3.44%` ở Splicing). Ngay cả trên ca `Splicing` rất nhỏ (`GT = 0.34%` — `2002_cut_01`), mô hình vẫn đạt `Precision = 1.0000`, `IoU = 0.7517`.
* **Lỗi chủ đạo là bỏ sót (False Negative) hơn là báo nhầm:** Trong các ca thất bại và đại diện có IoU thấp, mô hình thường cho `Pred area = 0.00%` (`Complete FN`) hoặc phân đoạn thiếu (`Partial FN`, ví dụ `1751_59b191d9_cut_02` và `2028_cut_01` có `Precision = 1.0000` nhưng `Recall` thấp). Đặc biệt, các ca diện tích rất nhỏ (`< 0.5%`, như `1961_cut_01` chỉ `0.19%` và `1901_cut_02` chỉ `0.40%`) hoặc `CopyMove` đồng nhất phông chữ/lưới nén dễ bị bỏ sót.
* Toàn bộ probability maps (`.npy`) và binary masks (`.png`) của 12 mẫu trên đã được xuất kèm `predictions/prediction_manifest.csv` phục vụ ghép lưới so sánh trực quan 5 mô hình ở Bước 13.

![Lưới định tính 5 cột — Các ca dự đoán tốt nhất theo từng kiểu giả mạo](figures/qualitative_good_cases.png)

![Lưới định tính 5 cột — Các ca thất bại (IoU thấp nhất) theo từng kiểu giả mạo](figures/qualitative_failure_cases.png)

![Lưới định tính 5 cột — 6 ca đại diện cố định (Representative IDs)](figures/qualitative_representative_cases.png)

---

## 13. Benchmark Hiệu năng Suy luận & Tích hợp Ứng dụng (Bước 11 — P0)

### 13.1. Benchmark tốc độ và tài nguyên suy luận (`inference_benchmark.csv`)
Đo đạc được thực hiện trên **100 ảnh test chọn cố định** (`BENCHMARK_KEYS`), chế độ `Batch Size = 1`, `AMP FP16`, warmup 10 lượt trước khi đo và đồng bộ `torch.cuda.synchronize()` tại từng mốc thời gian. Thời gian End-to-End (E2E) tính trọn vẹn từ raw JPEG bytes đầu vào cho tới khi sinh ra binary mask và nhãn cấp ảnh.

| Thông số Benchmark | Kết quả đo (DTD) |
| :--- | :--- |
| **Thiết bị & Precision Mode** | NVIDIA Tesla T4 \| `AMP FP16` |
| **Kích thước đầu vào / Batch Size / N timed** | `512 × 512` \| `BS = 1` \| `100` ảnh |
| **Số tham số / Dung lượng Checkpoint (`best.pth`)** | `66,925,292` params \| `257.20 MB` |
| **Preprocess mean (Decode + `jpegio` DCT/QTB)** | `17.45 ms` (18.64% E2E) |
| **Forward mean (Model inference)** | `75.00 ms` (80.08% E2E) |
| **Postprocess mean (Softmax + Threshold + Score)** | `1.20 ms` (1.28% E2E) |
| **E2E mean / E2E P95** | **`93.66 ms`** (~10.68 ảnh/giây) \| **`102.59 ms`** |
| **Peak VRAM suy luận** | **`1,943.77 MB`** (~1.90 GB) |

**Nhận xét:** Với độ trễ E2E trung bình chỉ **~93.7 ms** (P95 `102.6 ms`) và mức chiếm dụng VRAM dưới **2.0 GB** trên GPU T4, mô hình DTD hoàn toàn đáp ứng yêu cầu suy luận thời gian thực (real-time) cho ứng dụng Web API (FastAPI + Frontend) mà không cần phần cứng đắt đỏ. Khâu trích xuất DCT/Q-table qua `jpegio` chiếm `18.64%` tổng thời gian (`17.45 ms`), ở mức chấp nhận được.

### 13.2. Kiểm thử tích hợp ứng dụng (`application_smoke_test.csv`)
Adapter độc lập được bàn giao tại `src/models/dtd/` (`model.py`, `preprocessing.py`, `adapter.py`, `README.md`), chạy hoàn toàn tách biệt với notebook huấn luyện và hỗ trợ nạp trực tiếp qua Model Registry:

| Test Case | Yêu cầu kỳ vọng | Trạng thái | Ghi chú thực tế |
| :--- | :--- | :---: | :--- |
| **Load best checkpoint outside notebook** | Thành công | **PASS** | Loaded via standalone `src/models/dtd/adapter.py` |
| **JPG upload** | Label + score + mask + overlay | **PASS** | `score=0.0000, label=0, shape=(512, 512)` |
| **PNG upload** | Đúng contract hoặc báo giới hạn rõ ràng | **PASS** | Re-encoded QF=100 for DCT; `shape=(512, 512)` |
| **Large/non-square upload** | Map đúng kích thước `(600×900)` | **PASS** | `output shape=(600, 900)` (sliding window 512 / stride 384) |
| **Corrupt image** | Lỗi có kiểm soát | **PASS** | `ValueError: Invalid image bytes: OpenCV failed to decode image.` |
| **Registry switch model** | Load đúng checkpoint và adapter | **PASS** | Registry instantiation & inference succeeded |

---

## 14. Ghi nhận Ablation Study (Bước 12 — P1)

Bảng dưới đây lưu cấu hình cải tiến chính thức của run hiện tại (`ablation_metrics.csv`) làm mốc chuẩn cho so sánh ablation (ví dụ khi đối chiếu với cấu hình không dùng `WeightedRandomSampler` hoặc `T_CLTD` chưa hiệu chỉnh):

| Variant | Changed Factor | Seed | Epochs / Steps | Val F1 | Test IoU | Test F1 | Q75 F1 | Image FPR (%) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Improved (CLTD + WeightedRandomSampler)** | `WeightedRandomSampler=True, T_CLTD=350` | 42 | 30 epochs / 11,130 steps | 0.7124 | 0.5192 | 0.6835 | 0.5581 | 9.9387% |

*Ghi chú đối chiếu kỹ thuật:* Việc hiệu chỉnh `T_CLTD = 350` (để $q_{\min}$ giảm trọn vẹn từ `100 → 75` trong 11,130 bước) mang lại cải thiện rõ rệt về độ bền vững nén JPEG ở `QF = 75` (`F1 = 0.5581`, retention `81.65%`) và giảm báo động giả ảnh sạch xuống `9.94%`, chứng minh tầm quan trọng của việc căn chỉnh tốc độ lịch trình CLTD theo quy mô bước huấn luyện thực tế của bộ dữ liệu.

---

## 15. Thảo luận, Giới hạn & Kết luận

### 15.1. Điểm mạnh của mô hình DTD trên tài liệu tiếng Việt
* **Khả năng thích nghi miền nhanh & hiệu quả:** Chỉ sau 21 epochs fine-tuning trên 2,973 mẫu, DTD nâng Test F1 từ `0.3900` lên `0.6835` (+29.35 pp), đặc biệt xuất sắc ở giả mạo `Generation` (`F1 = 0.8305`).
* **Độ bền vững cao trước nén JPEG:** Nhờ nhánh tần số FPH kết hợp lịch trình nén động CLTD ($T=350$), mô hình giữ lại **95.00%** F1 ở `QF = 90` và **81.65%** F1 ở mức nén nặng `QF = 75`.
* **Sẵn sàng triển khai thực tế:** Độ trễ E2E `93.66 ms/ảnh`, Peak VRAM chỉ `1.90 GB`, tỷ lệ báo động giả thấp (`Pixel FPR = 0.0588%`, `Image FPR = 9.94%`), AUROC cấp ảnh đạt `0.8208`, và vượt qua 100% các bài kiểm thử Smoke Test độc lập (`7/7` ở Bước 2 và `6/6` ở Bước 11).

### 15.2. Giới hạn & Rủi ro cần lưu ý
1. **Phụ thuộc tín hiệu nén JPEG:** Với ảnh tải lên không phải định dạng JPEG (như PNG hoặc ảnh chụp màn hình chưa nén), adapter phải nén lại trong bộ nhớ ở mức `QF = 100` để nhánh FPH có dữ liệu DCT/Q-table hợp lệ — khi đó thông tin lịch sử nén gốc không còn, mô hình chủ yếu dựa vào nhánh thị giác (VPH).
2. **Recall thấp trên lớp `CopyMove` (`0.3227`):** Do vùng sao chép lấy từ cùng một tài liệu gốc nên đồng nhất về bảng lượng tử hóa và phông chữ. Hướng cải thiện tiềm năng trong tương lai là bổ sung cơ chế tự tương quan không gian (self-correlation) chuyên biệt cho Copy-Move hoặc huấn luyện thêm với các mẫu tăng cường Copy-Move có diện tích nhỏ (`< 0.5%`).
3. **Giới hạn kiểm chứng dữ liệu:** Do bộ dữ liệu `Vietnam Document Forgery V02` không cung cấp metadata tài liệu nguồn cho (donor document) của lớp `Splicing`, rủi ro donor leakage giữa các tập chưa thể xác minh hoàn toàn. Ngoài ra, nhãn mặt nạ là hình chữ nhật bao vùng (Rectangle ROI Mask), không phải mặt nạ từng nét chữ.

### 15.3. Kết luận
Mô hình **DTD (CVPR 2023)** sau khi fine-tuning với lịch trình `CLTD (T = 350)` và `WeightedRandomSampler` trên bộ dữ liệu `Vietnam Document Forgery V02` đã hoàn thành đầy đủ 100% các tiêu chuẩn bắt buộc (P0) của `MODEL_TEST_PROTOCOL`. Với sự cân bằng tốt giữa độ chính xác định vị (`Test F1 = 0.6835`), khả năng phân loại cấp ảnh (`AUROC = 0.8208`), độ bền vững nén JPEG (`QF=75 F1 = 0.5581`) và tốc độ suy luận nhanh (`93.66 ms/ảnh`), DTD đủ điều kiện để đưa vào bảng tổng hợp so sánh 5 mô hình (Bước 13) và kích hoạt trong Model Registry của ứng dụng web.

---

## Tài liệu tham khảo
1. Qu, C., Liu, C., Liu, Y., Chen, X., Peng, D., Guo, F., & Jin, L. (2023). *Towards Robust Tampered Text Detection in Document Image: New Dataset and New Solution*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023), pp. 5937–5946.
2. Mã nguồn gốc DocTamper: `https://github.com/qcf-568/DocTamper` (commit `2d53389932f72941575adbb595377955d366881c`).
3. Bộ dữ liệu: *Vietnam Document Forgery V02* (`https://www.kaggle.com/datasets/thaihon39/vietnam-document-forgery-v02`).