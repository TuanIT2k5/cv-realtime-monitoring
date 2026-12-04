# Báo Cáo Đánh Giá Mô Hình (T2.2) — `ppe_test_eval`

- **Ngày đánh giá:** 2026-12-04 20:43:00
- **Trọng số:** `weights/yolo11s_ppe_best.pt` (`imgsz=640`, split=`test`)
- **Kiểm tra DoD:** mAP@0.5 ≥ 0.85: **PASS ✅** (`0.9402`) | Recall lớp vi phạm (`Non-Helmet`) ≥ 0.85: **PASS ✅** (`0.855`)

## 1. Chỉ số Tổng thể trên tập Test

| Chỉ số | Giá trị | Mục tiêu DoD |
| :--- | :---: | :---: |
| **mAP@0.5** | **`0.9402`** | `≥ 0.85` |
| **mAP@0.5:0.95** | **`0.7130`** | — |
| **Precision** | `0.9498` | Tránh báo động giả |
| **Recall** | `0.8936` | Tránh bỏ sót vi phạm |
| **F1-Score** | `0.9208` | — |

## 2. Chỉ số Chi tiết theo từng Lớp (Per-Class Metrics)

| Class ID | Tên lớp | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | FN (Bỏ sót) | FP (Báo nhầm) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `Gloves` | `0.9684` | **0.8955** | **0.9444** | `0.6711` | 251 | 97 |
| `1` | `Helmet` | `0.9632` | **0.9474** | **0.9764** | `0.7313` | 56 | 62 |
| `2` | `Non-Helmet` | `0.9208` | **0.8550** | **0.9088** | `0.7063` | 64 | 37 |
| `3` | `Person` | `0.9411` | **0.9419** | **0.9672** | `0.8033` | 167 | 217 |
| `4` | `Shoes` | `0.9759` | **0.9152** | **0.9585** | `0.7119` | 170 | 53 |
| `5` | `Vest` | `0.9426` | **0.9674** | **0.9823** | `0.8218` | 72 | 173 |
| `6` | `bare-arms` | `0.9364` | **0.7332** | **0.8436** | `0.5452` | 128 | 37 |

## 3. Phân tích lỗi (Error Analysis)

- Tổng số ảnh Test quét: **1,044** (số ảnh có ít nhất 1 lỗi FN/FP ở `conf=0.35`: **595**).
- Tổng **False Negatives (bỏ sót):** `908` | Tổng **False Positives (báo nhầm):** `676`.
- Biểu đồ lưới mẫu lỗi: `error_analysis_grid.png`
- Ma trận nhầm lẫn: `confusion_matrix.png` & `confusion_matrix_normalized.png`.
