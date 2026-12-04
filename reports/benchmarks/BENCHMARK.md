# Bảng Theo Dõi Benchmark Hiệu Năng (Sprint 1 Baseline → Sprint 3 Optimization)

- **Cập nhật lúc:** 2026-12-04 21:37:52
- **Phần cứng:** `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MB VRAM) | CPU: `12th Gen Intel Core i5-12500H` | OS: `Windows 11`
- **Mô hình đo:** `yolo11s_ppe_best` (`imgsz=640`, 150 frames `1280×720` từ `ppe_site_1.mp4` + `ppe_site_2.mp4`)

## 1. Mốc Baseline — PyTorch `.pt` đơn luồng có đọc đĩa (Sprint 1 — T1.8)

| Video Test | Độ phân giải | Frames | Inference Mean (ms) | Inference FPS | **E2E Pipeline FPS** | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `traffic_highway_day.mp4` *(gốc 4K)* | `1280×720` | 150 | `12.40 ms` | **80.7 FPS** | **24.4 FPS** | `114.4 MB` |
| `traffic_angle_2.mp4` *(gốc 1080p)* | `1280×720` | 150 | `14.77 ms` | **67.7 FPS** | **32.2 FPS** | `114.3 MB` |
| **Trung bình Baseline (T1.8)** | `1280×720` | 150 | **`13.59 ms`** | **`74.2 FPS`** | **`28.3 FPS`** | **`114.4 MB`** |

## 2. So Sánh Tối Ưu Hóa Mô Hình (Sprint 3 — T3.2, đo trên cùng 150 frames đã tách I/O đĩa)

| Runtime / Định dạng | Thiết bị | Inference Mean (ms) | Inference P95 (ms) | **Inference FPS** | **E2E Pipeline FPS** | Tăng tốc vs ONNX CPU | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ONNX Runtime (`.onnx`)** | `CPU (i5-12500H)` | `96.82 ms` | `134.85 ms` | **10.3 FPS** | **8.3 FPS** | `1.00x` | `29.0 MB` |
| **PyTorch `.pt` (CUDA FP32)** | `RTX 3050 (CUDA)` | **`10.31 ms`** | **`12.78 ms`** | **`97.0 FPS`** | **`62.2 FPS`** | **`9.42x`** | `93.9 MB` |
| **PyTorch `.pt` (CUDA FP16)** | `RTX 3050 (CUDA)` | `11.02 ms` | `14.09 ms` | **90.8 FPS** | **59.1 FPS** | **`8.82x`** | **`68.6 MB`** |
| *ONNX GPU / TensorRT FP16 (`.engine`)* | *Docker NVIDIA (CUDA 12/13)* | *~5–7 ms (dự kiến)* | — | *~140–180 FPS* | *≥ 65 FPS* | *~14x+* | *~80 MB* |

## 3. Phân tích & Kết luận Kỹ thuật (T3.2)

1. **Vượt xa KPI Real-time (`≥ 25–30 FPS`):** Khi tách bỏ nghẽn cổ chai đọc đĩa (I/O), đường ống đầy đủ (`Detect + ByteTrack + SpatialAnalyzer + Annotate`) đạt **`62.2 FPS` E2E** (**tăng `2.20×`** so với mốc Baseline `28.3 FPS` ở T1.8), với độ trễ suy luận trung bình chỉ **`10.31 ms`** (`P95 = 12.78 ms`).
2. **Tiết kiệm VRAM với FP16:** Chế độ CUDA FP16 giảm mức tiêu thụ VRAM xuống còn **`68.6 MB`** (tiết kiệm 27% so với FP32 `93.9 MB`), rất phù hợp khi chạy đa camera ($2\times 2$) trên GPU 4GB VRAM.
3. **Lưu ý môi trường Windows cho ONNX GPU / TensorRT:** `onnxruntime-gpu 1.32.0` yêu cầu `CUDA 13 / cuDNN 9` (`cublasLt64_13.dll`) chưa cài trên host Windows (đang dùng PyTorch CUDA 11.8), nên bản `.onnx` tự fallback an toàn về CPU (`10.3 FPS`). Khi đóng gói container NVIDIA ở Sprint 4 (`T4.6`), `CUDAExecutionProvider` và `TensorRT FP16 (.engine)` sẽ chạy trực tiếp trên GPU mà không phụ thuộc thư viện host Windows.
