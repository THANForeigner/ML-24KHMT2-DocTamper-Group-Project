# Document forgery detection website

Website kiểm định giả mạo tài liệu tiếng Việt sử dụng **React (Vite + TypeScript)** và **FastAPI**, đồng bộ design system từ `ML-24KHMT2-showcase` (nền giấy `#f8f7f3`, bề mặt `#fffefa`, xanh ngọc `#11665e`, nhấn citrus `#e5db8a`, font `Space Grotesk` + `DM Sans`) và tách riêng logic inference/tiền xử lý vào `src/doctamper/`.

## Kiến trúc

```text
src/doctamper/
  config.py          Giới hạn đầu vào, danh sách checkpoint & SHA-256
  preprocessing.py   Kiểm tra định dạng/kích thước, trích DCT/Q-table bằng jpegio, chia ô 512x512
  model.py           Kiểm tra môi trường & nạp checkpoint DTD từ external/DocTamper + checkpoints/
  inference.py       Chạy suy luận thật, ghép bản đồ xác suất, dựng ảnh Overlay/Heatmap/Mask
  experiments.py     Số liệu thực nghiệm trích từ hai notebook (VN-DocTampered & CVPR 2023)

app/
  backend/
    main.py          FastAPI server (/api/health, /api/status, /api/experiments, /api/inspect)
    requirements.txt Thư viện web backend tối thiểu
    requirements-ml.txt Thư viện suy luận DTD (PyTorch, jpegio, timm, smp)
  frontend/          React + Vite + TypeScript SPA (3 màn hình: Tổng quan, Kiểm định tài liệu, So sánh thực nghiệm)
```

## Quy ước đầu vào & tiền xử lý JPEG/DCT

- **Định dạng hỗ trợ:** `JPG / JPEG` (ưu tiên giữ nguyên hệ số DCT và bảng lượng tử hóa gốc), `PNG`, `WEBP` (tự động chuyển tạm sang JPEG Q=95 để trích DCT và hiển thị cảnh báo rõ ràng trên giao diện).
- **Giới hạn kích thước:** tối đa **10 MB**, độ phân giải từ `32×32` đến `4096×4096` px.
- **Kích thước xử lý:** ảnh `512×512` chạy một lượt đồng nhất với notebook đánh giá; ảnh nhỏ hơn được đệm biên, ảnh lớn hơn được quét ô trượt `512×512` (stride `384`) và ghép trung bình xác suất.
- **Nguyên tắc trung thực:** khi thiếu trọng số (`.pth`/`.pt`) hoặc thư viện ML (`torch`, `jpegio`, `timm`, `segmentation_models_pytorch`, `external/DocTamper`), API `/api/inspect` trả về mã `503` kèm danh sách thành phần còn thiếu và **không tạo mặt nạ giả lập**.

## Cài đặt & chạy cục bộ

### 1. Khởi chạy Backend (FastAPI)

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r app/backend/requirements.txt
uvicorn app.backend.main:app --reload --port 8000
```

### 2. Khởi chạy Frontend (React + Vite)

Ở chế độ phát triển (Vite proxy `/api` sang `http://127.0.0.1:8000`):

```bash
cd app/frontend
npm install
npm run dev
```

Hoặc build tĩnh để FastAPI phục vụ trực tiếp trên cùng một cổng `8000`:

```bash
cd app/frontend
npm install
npm run build
cd ../..
uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

### 3. Bật suy luận thật với checkpoint DTD

1. Clone mã nguồn upstream tại đúng commit đã ghim:
   ```bash
   git clone https://github.com/qcf-568/DocTamper.git external/DocTamper
   git -C external/DocTamper checkout 2d53389932f72941575adbb595377955d366881c
   ```
2. Đặt các file trọng số vào thư mục `checkpoints/` (ngoài Git):
   - `vph_imagenet.pt`
   - `swin_imagenet.pt`
   - `dtd_doctamper.pth` (Pretrained CVPR 2023)
   - `best_dtd_vn.pth` (Fine-tuned tiếng Việt)
3. Cài đặt gói ML (khuyến nghị Python 3.10 + `libjpeg-dev` khớp notebook tái lập):
   ```bash
   pip install -r app/backend/requirements-ml.txt
   ```

## Đối tượng sử dụng, đóng góp thực tiễn & bằng chứng đo lường

- **Đối tượng sử dụng:** nhân viên thẩm định hồ sơ/kế toán cần sàng lọc nhanh tài liệu tiếng Việt đáng ngờ; sinh viên và nhà nghiên cứu muốn đối chiếu trực tiếp hai checkpoint Pretrained và Fine-tuned trên cùng đầu vào.
- **Đóng góp thực tiễn:** cung cấp quy trình kiểm định có kiểm soát định dạng JPEG/DCT, hiển thị rõ checkpoint và SHA-256 tạo ra kết quả, hỗ trợ đối chiếu trượt trước/sau, xuất mặt nạ PNG & báo cáo JSON, đồng thời đặt cạnh các bảng đánh giá thực nghiệm và cảnh báo tỷ lệ báo động giả (`12.27%` trên 815 ảnh sạch ở ngưỡng >0.1% diện tích).
- **Đo lường độ trễ:** `/api/inspect` đo và trả về chi tiết `preprocess_ms`, `model_ms`, `render_ms`, `total_ms` cho mỗi lượt chạy, đồng thời tổng hợp độ trễ trung bình phiên làm việc trong `/api/status` (tham chiếu tốc độ tái lập trên NVIDIA A100-80GB ở batch=6 là ~65 ảnh/giây).
