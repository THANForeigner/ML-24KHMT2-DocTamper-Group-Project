"""Verified experimental metrics extracted verbatim from the project's Colab notebooks.

Sources:
- notebooks/DTD_VN_Colab_Pipeline.ipynb (historical saved outputs on VN-DocTampered)
- notebooks/recreate_dtd.ipynb (reproduction of CVPR 2023 Tables 3, 5, and 7 on DocTamperV1)

Important protocol note (docs/README.md):
The DocTamperV1 reproduction follows the official upstream evaluation protocol, while the
Vietnamese notebook currently aggregates pixel TP/FP/FN counts globally across the test split.
Do not treat the two aggregation protocols as directly interchangeable.
"""

from __future__ import annotations

from typing import Any

EXPERIMENTS_DATA: dict[str, Any] = {
    "dataset_vn": {
        "name": "VN-DocTampered (vietnam-document-forgery-v02)",
        "total_triplets": 4607,
        "splits": [
            {"split": "train", "CopyMove": 1167, "Generation": 1227, "Splicing": 579, "All": 2973},
            {"split": "val", "CopyMove": 269, "Generation": 282, "Splicing": 268, "All": 819},
            {"split": "test", "CopyMove": 270, "Generation": 275, "Splicing": 270, "All": 815},
        ],
        "metric_aggregation": "Tổng hợp pixel TP/FP/FN toàn cục trên tập test (global pixel aggregation).",
        "status_note": "Số liệu lưu từ lần chạy notebook DTD_VN_Colab_Pipeline.ipynb.",
    },
    "vn_comparison": [
        {
            "category": "All",
            "label": "Toàn bộ (815 ảnh)",
            "pretrained": {"iou": 0.2422, "precision": 0.8179, "recall": 0.2560, "f1": 0.3900},
            "finetuned": {"iou": 0.5285, "precision": 0.8113, "recall": 0.6026, "f1": 0.6915},
        },
        {
            "category": "Generation",
            "label": "Generation (275 ảnh)",
            "pretrained": {"iou": 0.1951, "precision": 0.7889, "recall": 0.2058, "f1": 0.3265},
            "finetuned": {"iou": 0.7335, "precision": 0.8189, "recall": 0.8756, "f1": 0.8463},
        },
        {
            "category": "CopyMove",
            "label": "Copy-Move (270 ảnh)",
            "pretrained": {"iou": 0.2355, "precision": 0.8719, "recall": 0.2439, "f1": 0.3812},
            "finetuned": {"iou": 0.3059, "precision": 0.7905, "recall": 0.3329, "f1": 0.4685},
        },
        {
            "category": "Splicing",
            "label": "Splicing (270 ảnh)",
            "pretrained": {"iou": 0.3185, "precision": 0.8067, "recall": 0.3448, "f1": 0.4831},
            "finetuned": {"iou": 0.4306, "precision": 0.8066, "recall": 0.4802, "f1": 0.6020},
        },
    ],
    "vn_robustness_jpeg": {
        "evaluated_checkpoint": "DTD Fine-tuned (best_dtd_vn.pth)",
        "caveat": (
            "Thử nghiệm hiện tại trong notebook chỉ đánh giá checkpoint Fine-tuned. "
            "Cần chạy thêm pretrained trên cùng điều kiện nén trước khi kết luận mức cải thiện robustness."
        ),
        "rows": [
            {"quality": "Original", "iou": 0.5285, "precision": 0.8113, "recall": 0.6026, "f1": 0.6915},
            {"quality": "QF=90", "iou": 0.4283, "precision": 0.7927, "recall": 0.4824, "f1": 0.5998},
            {"quality": "QF=80", "iou": 0.3396, "precision": 0.7816, "recall": 0.3752, "f1": 0.5070},
            {"quality": "QF=75", "iou": 0.3545, "precision": 0.7953, "recall": 0.3900, "f1": 0.5234},
        ],
    },
    "vn_clean_fpr": {
        "evaluated_checkpoint": "DTD Fine-tuned (best_dtd_vn.pth)",
        "total_clean_images": 815,
        "pixel_level_fpr_percent": 0.0743,
        "image_level_fp_count_gt_01pct": 100,
        "image_level_fpr_percent_gt_01pct": 12.27,
        "caveat": (
            "12.27% ảnh sạch (100/815) có hơn 0.1% diện tích (>262 pixel trên ảnh 512×512) bị đánh dấu. "
            "Chỉ số này hiện mới đo cho bản Fine-tuned."
        ),
    },
    "vn_training_history": [
        {"epoch": 1, "train_loss": 0.3470, "val_iou": 0.3265, "val_f1": 0.4923, "val_precision": 0.4344, "val_recall": 0.5679, "lr": 9.98e-05, "saved_best": True},
        {"epoch": 2, "train_loss": 0.2358, "val_iou": 0.3726, "val_f1": 0.5429, "val_precision": 0.5811, "val_recall": 0.5094, "lr": 9.90e-05, "saved_best": True},
        {"epoch": 3, "train_loss": 0.1912, "val_iou": 0.4980, "val_f1": 0.6649, "val_precision": 0.7858, "val_recall": 0.5762, "lr": 9.78e-05, "saved_best": True},
        {"epoch": 4, "train_loss": 0.1877, "val_iou": 0.3566, "val_f1": 0.5258, "val_precision": 0.6260, "val_recall": 0.4532, "lr": 9.61e-05, "saved_best": False},
        {"epoch": 5, "train_loss": 0.1607, "val_iou": 0.4242, "val_f1": 0.5957, "val_precision": 0.7674, "val_recall": 0.4868, "lr": 9.40e-05, "saved_best": False},
        {"epoch": 6, "train_loss": 0.1419, "val_iou": 0.4598, "val_f1": 0.6299, "val_precision": 0.7032, "val_recall": 0.5705, "lr": 9.14e-05, "saved_best": False},
        {"epoch": 7, "train_loss": 0.1328, "val_iou": 0.4399, "val_f1": 0.6110, "val_precision": 0.5844, "val_recall": 0.6401, "lr": 8.84e-05, "saved_best": False},
        {"epoch": 8, "train_loss": 0.1408, "val_iou": 0.4222, "val_f1": 0.5937, "val_precision": 0.5792, "val_recall": 0.6090, "lr": 8.51e-05, "saved_best": False},
        {"epoch": 9, "train_loss": 0.1220, "val_iou": 0.4207, "val_f1": 0.5922, "val_precision": 0.6754, "val_recall": 0.5272, "lr": 8.15e-05, "saved_best": False},
        {"epoch": 10, "train_loss": 0.1126, "val_iou": 0.4296, "val_f1": 0.6010, "val_precision": 0.7136, "val_recall": 0.5191, "lr": 7.75e-05, "saved_best": False},
        {"epoch": 11, "train_loss": 0.1095, "val_iou": 0.4964, "val_f1": 0.6634, "val_precision": 0.7687, "val_recall": 0.5835, "lr": 7.33e-05, "saved_best": False},
        {"epoch": 12, "train_loss": 0.1077, "val_iou": 0.4895, "val_f1": 0.6572, "val_precision": 0.8094, "val_recall": 0.5533, "lr": 6.89e-05, "saved_best": False},
        {"epoch": 13, "train_loss": 0.1040, "val_iou": 0.4735, "val_f1": 0.6427, "val_precision": 0.7832, "val_recall": 0.5449, "lr": 6.44e-05, "saved_best": False},
        {"epoch": 14, "train_loss": 0.0987, "val_iou": 0.4668, "val_f1": 0.6365, "val_precision": 0.8866, "val_recall": 0.4964, "lr": 5.97e-05, "saved_best": False},
        {"epoch": 15, "train_loss": 0.0921, "val_iou": 0.5239, "val_f1": 0.6876, "val_precision": 0.8247, "val_recall": 0.5895, "lr": 5.50e-05, "saved_best": True},
        {"epoch": 16, "train_loss": 0.0853, "val_iou": 0.4320, "val_f1": 0.6033, "val_precision": 0.6639, "val_recall": 0.5529, "lr": 5.03e-05, "saved_best": False},
        {"epoch": 17, "train_loss": 0.0865, "val_iou": 0.5122, "val_f1": 0.6774, "val_precision": 0.8057, "val_recall": 0.5844, "lr": 4.56e-05, "saved_best": False},
        {"epoch": 18, "train_loss": 0.0816, "val_iou": 0.4789, "val_f1": 0.6476, "val_precision": 0.7833, "val_recall": 0.5520, "lr": 4.11e-05, "saved_best": False},
        {"epoch": 19, "train_loss": 0.0858, "val_iou": 0.5321, "val_f1": 0.6946, "val_precision": 0.8356, "val_recall": 0.5944, "lr": 3.67e-05, "saved_best": True},
        {"epoch": 20, "train_loss": 0.0827, "val_iou": 0.4896, "val_f1": 0.6574, "val_precision": 0.6962, "val_recall": 0.6227, "lr": 3.25e-05, "saved_best": False},
        {"epoch": 21, "train_loss": 0.0810, "val_iou": 0.5187, "val_f1": 0.6830, "val_precision": 0.8095, "val_recall": 0.5907, "lr": 2.85e-05, "saved_best": False},
        {"epoch": 22, "train_loss": 0.0721, "val_iou": 0.5166, "val_f1": 0.6812, "val_precision": 0.8294, "val_recall": 0.5780, "lr": 2.49e-05, "saved_best": False},
        {"epoch": 23, "train_loss": 0.0729, "val_iou": 0.5358, "val_f1": 0.6977, "val_precision": 0.7954, "val_recall": 0.6214, "lr": 2.16e-05, "saved_best": True},
        {"epoch": 24, "train_loss": 0.0742, "val_iou": 0.4932, "val_f1": 0.6606, "val_precision": 0.7390, "val_recall": 0.5973, "lr": 1.86e-05, "saved_best": False},
        {"epoch": 25, "train_loss": 0.0702, "val_iou": 0.5123, "val_f1": 0.6775, "val_precision": 0.7826, "val_recall": 0.5973, "lr": 1.60e-05, "saved_best": False},
        {"epoch": 26, "train_loss": 0.0749, "val_iou": 0.4918, "val_f1": 0.6593, "val_precision": 0.6970, "val_recall": 0.6255, "lr": 1.39e-05, "saved_best": False},
        {"epoch": 27, "train_loss": 0.0713, "val_iou": 0.5404, "val_f1": 0.7016, "val_precision": 0.7712, "val_recall": 0.6435, "lr": 1.22e-05, "saved_best": True},
        {"epoch": 28, "train_loss": 0.0678, "val_iou": 0.5150, "val_f1": 0.6799, "val_precision": 0.7323, "val_recall": 0.6345, "lr": 1.10e-05, "saved_best": False},
        {"epoch": 29, "train_loss": 0.0645, "val_iou": 0.5039, "val_f1": 0.6701, "val_precision": 0.7537, "val_recall": 0.6033, "lr": 1.02e-05, "saved_best": False},
        {"epoch": 30, "train_loss": 0.0660, "val_iou": 0.5084, "val_f1": 0.6741, "val_precision": 0.7418, "val_recall": 0.6177, "lr": 1.00e-05, "saved_best": False},
    ],
    "reproduction_cvpr2023": {
        "upstream_commit": "2d53389932f72941575adbb595377955d366881c",
        "gpu": "NVIDIA A100-SXM4-80GB",
        "torch": "2.7.1+cu128",
        "python": "3.10.19",
        "total_images_per_qf": 50000,
        "total_evaluations": 200000,
        "metric_aggregation": "Giao thức đánh giá chính thức từ repo qcf-568/DocTamper (IoU tính trên lớp tampered).",
        "table3": [
            {"split": "FCD", "quality": 75, "samples": 2000, "tampered_iou": 0.7497, "paper_iou": 0.749, "precision": 0.8492, "paper_precision": 0.849, "recall": 0.7863, "paper_recall": 0.786, "f1": 0.8165, "paper_f1": 0.816, "images_per_sec": 64.85},
            {"split": "SCD", "quality": 75, "samples": 18000, "tampered_iou": 0.6919, "paper_iou": 0.691, "precision": 0.7452, "paper_precision": 0.745, "recall": 0.7629, "paper_recall": 0.762, "f1": 0.7540, "paper_f1": 0.754, "images_per_sec": 65.32},
            {"split": "TestingSet", "quality": 75, "samples": 30000, "tampered_iou": 0.8287, "paper_iou": 0.828, "precision": 0.8143, "paper_precision": 0.814, "recall": 0.7719, "paper_recall": 0.771, "f1": 0.7925, "paper_f1": 0.792, "images_per_sec": 65.66},
        ],
        "table5": [
            {"split": "FCD", "quality": 75, "samples": 2000, "tampered_iou": 0.7497, "paper_iou": 0.75, "f1": 0.8165},
            {"split": "FCD", "quality": 90, "samples": 2000, "tampered_iou": 0.8278, "paper_iou": 0.83, "f1": 0.8768},
            {"split": "SCD", "quality": 75, "samples": 18000, "tampered_iou": 0.6919, "paper_iou": 0.69, "f1": 0.7540},
            {"split": "SCD", "quality": 90, "samples": 18000, "tampered_iou": 0.7806, "paper_iou": 0.78, "f1": 0.8364},
            {"split": "TestingSet", "quality": 75, "samples": 30000, "tampered_iou": 0.8287, "paper_iou": 0.83, "f1": 0.7925},
            {"split": "TestingSet", "quality": 90, "samples": 30000, "tampered_iou": 0.8938, "paper_iou": 0.89, "f1": 0.8837},
        ],
        "table7": [
            {"split": "FCD", "quality": 75, "samples": 2000, "tampered_iou": 0.7497, "paper_iou": 0.75, "f1": 0.8165, "images_per_sec": 64.85},
            {"split": "FCD", "quality": 80, "samples": 2000, "tampered_iou": 0.7850, "paper_iou": 0.79, "f1": 0.8475, "images_per_sec": 64.25},
            {"split": "FCD", "quality": 85, "samples": 2000, "tampered_iou": 0.8047, "paper_iou": 0.80, "f1": 0.8611, "images_per_sec": 65.33},
            {"split": "FCD", "quality": 90, "samples": 2000, "tampered_iou": 0.8278, "paper_iou": 0.83, "f1": 0.8768, "images_per_sec": 64.88},
            {"split": "SCD", "quality": 75, "samples": 18000, "tampered_iou": 0.6919, "paper_iou": 0.69, "f1": 0.7540, "images_per_sec": 65.32},
            {"split": "SCD", "quality": 80, "samples": 18000, "tampered_iou": 0.7161, "paper_iou": 0.72, "f1": 0.7758, "images_per_sec": 65.41},
            {"split": "SCD", "quality": 85, "samples": 18000, "tampered_iou": 0.7474, "paper_iou": 0.75, "f1": 0.8047, "images_per_sec": 65.60},
            {"split": "SCD", "quality": 90, "samples": 18000, "tampered_iou": 0.7806, "paper_iou": 0.78, "f1": 0.8364, "images_per_sec": 65.63},
            {"split": "TestingSet", "quality": 75, "samples": 30000, "tampered_iou": 0.8287, "paper_iou": 0.83, "f1": 0.7925, "images_per_sec": 65.66},
            {"split": "TestingSet", "quality": 80, "samples": 30000, "tampered_iou": 0.8483, "paper_iou": 0.85, "f1": 0.8167, "images_per_sec": 65.70},
            {"split": "TestingSet", "quality": 85, "samples": 30000, "tampered_iou": 0.8708, "paper_iou": 0.87, "f1": 0.8525, "images_per_sec": 65.18},
            {"split": "TestingSet", "quality": 90, "samples": 30000, "tampered_iou": 0.8938, "paper_iou": 0.89, "f1": 0.8837, "images_per_sec": 65.55},
        ],
    },
    "application_scope": {
        "intended_users": [
            "Nhân viên thẩm định hồ sơ, kế toán và kiểm toán nội bộ cần sàng lọc nhanh hóa đơn, chứng từ, văn bản hành chính tiếng Việt.",
            "Sinh viên và nhà nghiên cứu thị giác máy tính / pháp y tài liệu muốn đối chiếu trực tiếp hai checkpoint Pretrained vs Fine-tuned trên cùng một ảnh.",
        ],
        "practical_contribution": (
            "Đưa mô hình DTD hai nhánh RGB + DCT từ môi trường notebook Colab thành công cụ kiểm định trực quan "
            "có kiểm soát định dạng JPEG/DCT, báo cáo độ trễ thực đo, hiển thị rõ checkpoint tạo ra kết quả "
            "và tách bạch cảnh báo báo động giả thay vì chỉ là giao diện tải ảnh đơn thuần."
        ),
        "limitations": [
            "Ảnh PNG/WEBP không có hệ số DCT JPEG gốc; hệ thống phải chuyển sang JPEG Q=95 tạm thời nên tín hiệu nén gốc không còn nguyên vẹn.",
            "Trên 815 ảnh sạch VN-DocTampered, bản Fine-tuned vẫn có 12.27% ảnh bị gắn cờ ở ngưỡng diện tích >0.1%; kết quả chỉ có giá trị hỗ trợ sàng lọc, không phải kết luận pháp lý.",
            "Ảnh có kích thước khác 512×512 được cắt ô trượt 512×512 (stride 384) hoặc đệm biên để khớp đầu vào Swin/VPH.",
        ],
    },
}
