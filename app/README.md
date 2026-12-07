# Hướng dẫn cài đặt và sử dụng Website Kiểm định Giả mạo Tài liệu (DTD / VN)

Website kiểm định giả mạo tài liệu tiếng Việt sử dụng **React (Vite + TypeScript)** và **FastAPI**, tích hợp trực tiếp mô hình **DTD (CVPR 2023)** đã fine-tune trên bộ dữ liệu *Vietnam Document Forgery V02* (`run_01_dtd_cltd_weighted`) qua chuẩn `ForgeryModelAdapter` (`DTDAdapter`).

---

## 1. Khởi chạy nhanh bằng Docker (Khuyến nghị)

> **Yêu cầu duy nhất:** Máy đã cài **Docker** (Docker Desktop trên Windows/macOS hoặc Docker Engine + Compose plugin trên Linux) và có kết nối Internet ở lần chạy đầu tiên để tự động tải 4 file trọng số (~710 MB, không nằm trong Git).

### Bước 1: Clone dự án và khởi chạy

```bash
git clone <url-repository>
cd ML-24KHMT2-DocTamper-Group-Project
docker compose up --build
```

Ở lần đầu tiên, Docker sẽ tự động làm toàn bộ mọi thứ:
1. Build giao diện web React/TypeScript (`app/frontend/dist`).
2. Cài đặt Python 3.13, `libjpeg`, PyTorch (CPU), `jpegio`, `timm==0.9.16`, `segmentation-models-pytorch` và các thư viện cần thiết.
3. Clone mã nguồn upstream `qcf-568/DocTamper` tại đúng commit `2d53389932f72941575adbb595377955d366881c`.
4. Tự động tải 4 file trọng số vào thư mục `./checkpoints/` trên máy và xác minh mã **SHA-256** (mất khoảng 30 giây – vài phút tùy tốc độ mạng; các lần chạy sau sẽ dùng lại file sẵn có và khởi động trong vài giây).

Khi log hiện dòng:
```text
[READY] All 4 DTD weight files are present and verified.
INFO:     Uvicorn running on http://0.0.0.0:8000
```
hãy mở trình duyệt tại: **http://127.0.0.1:8000**

### Bước 2: Các lệnh quản lý Docker thường dùng

```bash
# Chạy ngầm (không chiếm terminal)
docker compose up -d

# Xem log khởi động / tiến trình tải trọng số
docker compose logs -f

# Dừng và gỡ container (giữ nguyên trọng số đã tải trong ./checkpoints/)
docker compose down
```

### Các tùy chọn Docker nâng cao

- **Chạy khi đã có sẵn file trọng số:** đặt các file vào `./checkpoints/` theo đúng cấu trúc ở mục [4.2](#42-cấu-trúc-thư-mục-checkpoints) — container mount `./checkpoints:/app/checkpoints`, sẽ xác minh SHA-256 và bỏ qua bước tải.
- **Đóng gói sẵn toàn bộ trọng số (~710 MB) vào bên trong Docker image (chạy offline hoàn toàn):**
  ```bash
  docker build --build-arg PREFETCH_CHECKPOINTS=true -t doctamper-vn-web:offline .
  docker run --rm -p 8000:8000 -e AUTO_DOWNLOAD_CHECKPOINTS=false doctamper-vn-web:offline
  ```
- **Build bản hỗ trợ GPU NVIDIA (CUDA):** *(cần `nvidia-container-toolkit`)*
  ```bash
  docker build --build-arg PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 -t doctamper-vn-web:gpu .
  docker run --rm --gpus all -p 8000:8000 -v ./checkpoints:/app/checkpoints doctamper-vn-web:gpu
  ```

---

## 2. Hướng dẫn sử dụng giao diện Web

Sau khi mở **http://127.0.0.1:8000**, ứng dụng gồm **3 màn hình** (có thể chuyển nhanh bằng menu bên trái hoặc phím tắt `Alt+1`, `Alt+2`, `Alt+3`):

### 2.1. Tổng quan (`Overview`)
- Hiển thị trạng thái sẵn sàng của hệ thống (số checkpoint `READY`, thiết bị chạy `cpu`/`cuda`, tình trạng xác minh SHA-256).
- Tóm tắt chỉ số đánh giá chính thức của mô hình DTD Fine-tuned so với bản Pretrained gốc.

### 2.2. Kiểm định tài liệu (`Inspect`) — Màn hình chính
Thực hiện kiểm định một tài liệu theo 4 bước:

1. **Chọn checkpoint mô hình:**
   - **`DTD Fine-tuned · Tiếng Việt (run_01)` (Khuyến nghị):** mô hình đã fine-tune trên tài liệu tiếng Việt (`Test F1 = 0.6835`, `AUROC = 0.8208`).
   - **`DTD Pretrained · Gốc CVPR 2023`:** bản gốc từ tác giả DocTamper, dùng để đối chiếu zero-shot.
2. **Tải ảnh tài liệu lên:**
   - Kéo-thả hoặc chọn tệp ảnh từ máy tính.
   - **Định dạng hỗ trợ:** `JPG / JPEG` *(khuyến nghị — giữ nguyên hệ số nén DCT và bảng lượng tử hóa Q-table gốc)*, `PNG`, `WEBP` *(hệ thống sẽ tự mã hóa tạm sang JPEG QF=100 trong bộ nhớ để trích DCT và hiện cảnh báo)*.
   - **Giới hạn:** dung lượng tối đa **10 MB**, kích thước từ **32×32 px** đến **4096×4096 px**.
3. **Chỉnh tham số kiểm định:**
   - **Ngưỡng mặt nạ (`threshold`, `0.10` – `0.90`):** quyết định pixel nào được đánh dấu là nghi ngờ (`prob > threshold`).
     - Preset **`0.50`** *(chuẩn chung)*: cân bằng độ chính xác và hạn chế báo động giả.
     - Preset **`0.30`** *(tối ưu validation)*: nhạy hơn, bắt tốt vết chỉnh sửa nhỏ/mờ nhưng có thể tăng nhiễu nhẹ.
   - **Độ đậm lớp phủ (`overlay_alpha`, `0.20` – `0.85`):** chỉ điều chỉnh độ đậm/nhạt của màu đỏ phủ lên ảnh gốc ở chế độ **Overlay**, không thay đổi kết quả dự đoán hay chỉ số thống kê.
4. **Nhấn chạy kiểm định và đọc kết quả:**
   - **Chế độ xem trực quan:**
     - **Overlay:** ảnh gốc phủ lớp đỏ tại vùng nghi ngờ.
     - **Heatmap:** bản đồ nhiệt xác suất giả mạo từ thấp đến cao.
     - **Mask:** mặt nạ nhị phân trắng/đen sau khi cắt theo ngưỡng.
     - **So sánh trượt:** kéo thanh trượt đối chiếu trực tiếp giữa ảnh gốc và ảnh kết quả.
   - **Các chỉ số chính:**
     - **Vùng nghi ngờ (`suspected_area_percent`):** tỷ lệ % số pixel có xác suất vượt ngưỡng mặt nạ. Nếu **> 0.1%**, hệ thống bật cờ cảnh báo cấp ảnh (`flag_above_01pct`).
     - **Xác suất cực đại (`max_probability`):** xác suất cao nhất trên toàn ảnh (từ `0.00` đến `1.00`, không phụ thuộc ngưỡng mặt nạ). Giá trị gần `1.0` dù diện tích nhỏ thường cho thấy một vết sửa cục bộ rất rõ (ví dụ sửa 1 con số hoặc ngày tháng).
     - **Xác suất TB vùng nghi ngờ:** mức độ tự tin trung bình của mô hình trong vùng bị tô đỏ.
     - **Thời gian xử lý & số ô (`tiles`):** ảnh lớn hơn `512×512` được tự động quét bằng cửa sổ trượt `512×512` (stride `384`) và ghép trung bình xác suất.
   - Có thể tải xuống ảnh kết quả (PNG) hoặc báo cáo chi tiết dạng **JSON**.

### 2.3. So sánh thực nghiệm (`Experiments`)
- Trình bày đầy đủ bảng số liệu thực nghiệm chính thức (định vị pixel theo loại giả mạo *Generation / CopyMove / Splicing*, phân loại cấp ảnh, độ bền vững nén JPEG `QF=90/75/60`, độ trễ suy luận) và **11 biểu đồ / ví dụ trực quan** nạp trực tiếp từ `results/vietnam/dtd/run_01_dtd_cltd_weighted/`.

---

## 3. Lưu ý sử dụng & Xử lý sự cố thường gặp

| Vấn đề | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| Lần đầu chạy `docker compose up` đợi lâu | Container đang build image và tải 4 file trọng số (~710 MB). Dùng `docker compose logs -f` để xem tiến trình tải. |
| API `/api/inspect` trả về `HTTP 503` | Thiếu file trọng số, sai mã SHA-256, hoặc thiếu thư viện ML/upstream. Xem danh sách chi tiết tại `/api/status` hoặc giao diện mục **Kiểm định**. |
| Lỗi tải Google Drive (*Too many users...*) | Google Drive tạm giới hạn lượt tải trong 24h. Tải thủ công 4 file trọng số đặt vào `./checkpoints/` theo đúng tên bên dưới rồi chạy lại `docker compose up`. |
| Suy luận mất vài giây mỗi ảnh | Trên CPU, ảnh `512×512` mất khoảng 3–8 giây; ảnh độ phân giải cao (ví dụ 2000×2000) sẽ chia nhiều ô `512×512` nên lâu hơn. Nếu có GPU NVIDIA, dùng bản Docker GPU ở mục 1. |
| Cảnh báo khi tải ảnh `PNG / WEBP` | Bình thường — mô hình DTD dùng đặc trưng nén JPEG DCT nên ảnh không phải JPEG sẽ được mã hóa tạm sang JPEG QF=100, làm mất dấu vết nén gốc. Nên ưu tiên ảnh JPEG gốc nếu có. |

> **Lưu ý khoa học:** Kết quả kiểm định phản ánh dấu hiệu bất thường trên miền ảnh RGB và hệ số nén JPEG DCT, chỉ dùng hỗ trợ rà soát kỹ thuật và **không thay thế giám định pháp y chính thức**.

---

## 4. Cài đặt & chạy cục bộ (Không dùng Docker)

Nếu muốn chạy trực tiếp trên máy Linux/macOS/WSL2 (Python 3.13, đã cài thư viện hệ thống `libjpeg-dev` trên Ubuntu/Debian hoặc `libjpeg-turbo` trên Arch Linux):

### 4.1. Cài đặt môi trường & mã nguồn upstream

```bash
# 1. Tạo môi trường ảo Python 3.13
uv venv --python 3.13 .venv
source .venv/bin/activate

# 2. Cài PyTorch (bản CPU; bỏ --index-url nếu cài bản GPU CUDA mặc định)
uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# 3. Cài thư viện Backend + ML
uv pip install -r app/backend/requirements.txt -r app/backend/requirements-ml.txt

# 4. Clone mã nguồn upstream DTD tại đúng commit đã ghim
git clone https://github.com/qcf-568/DocTamper.git external/DocTamper
git -C external/DocTamper checkout 2d53389932f72941575adbb595377955d366881c

# 5. Tự động tải và xác minh SHA-256 đủ 4 file trọng số
python scripts/download_checkpoints.py
```

### 4.2. Cấu trúc thư mục `checkpoints/`

Sau khi chạy `scripts/download_checkpoints.py` (hoặc chép thủ công), thư mục `checkpoints/` cần có đúng 4 file sau:

```text
checkpoints/
├── vph_imagenet.pt                              # SHA-256: f4e99cbcbd5f...
├── swin_imagenet.pt                             # SHA-256: 1436a2d793db...
├── dtd_doctamper.pth                            # SHA-256: 81291d19e0c9...
└── dtd/
    └── run_01_dtd_cltd_weighted/
        └── best.pth                             # SHA-256: e431e5711eea...
```

### 4.3. Build Frontend và khởi chạy Web

```bash
# Build giao diện React tĩnh để FastAPI phục vụ trực tiếp trên cổng 8000
cd app/frontend
npm install
npm run build
cd ../..

# Khởi chạy FastAPI
uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Hoặc chạy chế độ phát triển frontend có hot-reload (ở terminal thứ 2, Vite proxy `/api` sang `http://127.0.0.1:8000`):

```bash
cd app/frontend && npm run dev
```

---

## 5. Kiến trúc mã nguồn & API chính

```text
Dockerfile / docker-compose.yml / docker-entrypoint.sh   Đóng gói & tự động setup trọn gói
scripts/download_checkpoints.py                          Tải & kiểm tra SHA-256 4 file trọng số
src/doctamper/
  config.py                 Giới hạn đầu vào, danh sách checkpoint & SHA-256 chính thức
  models/
    base.py                 Hợp đồng ForgeryModelAdapter & validate_probability_map
    registry.py             Model Registry (đăng ký, cache và chuyển đổi adapter)
    dtd/                    DTDAdapter độc lập (model.py, preprocessing.py, adapter.py)
  preprocessing.py          Kiểm tra định dạng/kích thước, trích DCT/Q-table QF=100, chia ô 512x512
  model.py                  Kiểm tra môi trường, xác minh SHA-256 & nạp DTDAdapter qua Registry
  inference.py              Chạy suy luận qua ForgeryModelAdapter, dựng ảnh Overlay/Heatmap/Mask
  experiments.py            Nạp trực tiếp kết quả chính thức từ results/vietnam/dtd/run_01_dtd_cltd_weighted/
app/
  backend/main.py           FastAPI server (/api/health, /api/status, /api/experiments, /api/inspect)
  frontend/                 React + Vite + TypeScript SPA
```

## 6. Kết quả chính thức đã tích hợp (`run_01_dtd_cltd_weighted`)

- **Định vị pixel (815 ảnh test, `prob > 0.5`):** Test F1 = **0.6835** (+29.35 pp so với Pretrained `0.3900`), Test IoU = **0.5192**, Generation F1 = **0.8305**.
- **Phân loại cấp ảnh (1.630 ảnh = 815 sạch + 815 giả mạo):** AUROC = **0.8208**, Accuracy = **79.69%**, Image FPR trên ảnh sạch = **9.94%** (81/815, giảm từ `12.52%` ở bản Pretrained).
- **Độ bền vững nén JPEG:** giữ lại **95.00%** F1 ở `QF=90` (`0.6493`) và **81.65%** F1 ở `QF=75` (`0.5581`).
- **Độ trễ thực đo (Tesla T4, AMP FP16, BS=1, N=100):** E2E trung bình **93.66 ms/ảnh**, P95 **102.59 ms**, Peak VRAM **1.90 GB**.
