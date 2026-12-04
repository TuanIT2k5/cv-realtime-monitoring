# Báo Cáo Thử Nghiệm Tối Ưu Cấu Hình (Sprint 2 — T2.3)

- **Ngày thực hiện:** 2026-12-04 20:52:25
- **Phần cứng:** `NVIDIA GeForce RTX 3050 Laptop GPU`

## 1. Thử nghiệm A — Đánh đổi Độ phân giải `imgsz=640` vs `imgsz=1280` (`yolo11s_ppe_best.pt`, Tập Test 1,044 ảnh)

| `imgsz` | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | `Non-Helmet` Recall | `Gloves` Recall | `bare-arms` Recall | Inference (b=1) | **Inference FPS** | Peak VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`640`** | **0.9402** | `0.7130` | `0.9498` | `0.8936` | **0.855** | `0.8955` | `0.7332` | `11.12 ms` | **89.9 FPS** | `482.2 MB` |
| **`1280`** | **0.8774** | `0.5587` | `0.8703` | `0.8195` | **0.7684** | `0.8284` | `0.552` | `25.05 ms` | **39.9 FPS** | `928.9 MB` |

## 2. Thử nghiệm B — So sánh Multi-Object Tracker: `ByteTrack` vs `BoT-SORT`

| Kịch bản Video | Frames | Tracker | Tổng Unique IDs | ID nhiễu (≤3f) | Tuổi thọ TB (frames) | Tuổi thọ Max | Tracker Overhead | **Det+Trk FPS** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PPE Site (ppe_site_1.mp4)` | 150 | **`bytetrack`** | 7 | 0 | **70.29** | 150 | `1.0 ms` | **45.2 FPS** |
| `PPE Site (ppe_site_1.mp4)` | 150 | **`botsort`** | 7 | 0 | **70.29** | 150 | `12.35 ms` | **29.9 FPS** |
| `Crowded Scene (crowd_angle_square.mp4)` | 150 | **`bytetrack`** | 6 | 0 | **15.5** | 38 | `0.57 ms` | **28.4 FPS** |
| `Crowded Scene (crowd_angle_square.mp4)` | 150 | **`botsort`** | 6 | 0 | **15.5** | 38 | `25.84 ms` | **16.5 FPS** |
| `Highway Traffic (traffic_highway_day.mp4)` | 150 | **`bytetrack`** | 8 | 0 | **77.0** | 150 | `1.05 ms` | **48.2 FPS** |
| `Highway Traffic (traffic_highway_day.mp4)` | 150 | **`botsort`** | 8 | 0 | **77.12** | 150 | `12.15 ms` | **31.4 FPS** |

## 3. Kết luận & Cấu hình Tối ưu Đề xuất cho Production

- **Model Size:** `yolo11s (yolo11s_ppe_best.pt / yolo11s_traffic_best.pt)`
- **Độ phân giải suy luận (`imgsz`):** `640` — Model train ở 640 đạt mAP@0.5=0.9402 (vs 1280: 0.8774) với tốc độ nhanh hơn rõ rệt (89.9 FPS vs 39.9 FPS).
- **Tracker mặc định:** `bytetrack` — ByteTrack cực nhẹ (overhead TB 0.87 ms/frame vs BoT-SORT 16.78 ms/frame do Optical Flow GMC), giữ FPS real-time ổn định cho camera cố định CCTV; giữ sẵn tùy chọn chuyển sang `botsort` trong model_config.yaml cho camera rung lắc.
