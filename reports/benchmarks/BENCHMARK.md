# Bảng Theo Dõi Benchmark Hiệu Năng (Sprint 1 Baseline → Sprint 3 Optimization)

- **Ngày đo:** 2026-12-03 01:45:41
- **Phần cứng:** `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MB VRAM) | CPU: `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` | OS: `Windows 11`
- **Runtime:** Python `3.13.12` | PyTorch `2.7.1+cu118` | Model: `weights/yolo11s.pt` (`imgsz=640`)

## 1. Kết quả Baseline (PyTorch `.pt` — Sprint 1, T1.8)

| Video Test | Độ phân giải | Frames | Inference Mean (ms) | Inference P95 (ms) | Inference FPS | Track+Line (ms) | Annotate (ms) | **E2E Pipeline FPS** | Peak VRAM (MB) | IN / OUT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `traffic_highway_day.mp4` | `1280x720` | 150 | 12.4 | 14.71 | **80.66** | 0.78 | 3.5 | **24.43** | 114.4 | 2 / 3 |
| `traffic_angle_2.mp4` | `1280x720` | 150 | 14.77 | 16.21 | **67.71** | 1.47 | 4.15 | **32.23** | 114.3 | 2 / 0 |

## 2. Bảng So Sánh Tối Ưu Hóa (Cập nhật ở Sprint 3 — T3.2)

| Định dạng Mô hình | Inference Mean (ms) | E2E Pipeline FPS | Peak VRAM (MB) | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| **PyTorch `.pt` (Baseline — T1.8)** | `13.59` | **`28.33`** | `114.4` | Mốc gốc Sprint 1 |
| ONNX Runtime GPU (`.onnx`) | *TBD (Sprint 3)* | *TBD* | *TBD* | Mục tiêu tăng tốc 1.5x–2x |
| NVIDIA TensorRT FP16 (`.engine`) | *TBD (Sprint 3)* | *TBD* | *TBD* | Mục tiêu tăng tốc 2x–4x |
