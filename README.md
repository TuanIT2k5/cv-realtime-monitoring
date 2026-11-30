# Hệ thống Giám sát Giao thông & An toàn Lao động Thời gian thực

Real-Time Computer Vision Monitoring System: Object Detection (YOLOv8/YOLOv11), Multi-Object Tracking (ByteTrack/BoT-SORT), Spatial Analytics (LineZone, PolygonZone, Homography), FastAPI + WebSocket Backend & Dark-First Control Room UI.

## Cấu trúc thư mục

```text
cv-realtime-monitoring/
├── backend/
│   ├── configs/          # camera_zones.yaml, model_config.yaml
│   ├── src/              # core/, pipeline/, database/, api/
│   ├── scripts/          # train.py, export_model.py, calibrate_zones.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   └── Dockerfile        # Giao diện Control Room (ReactJS + TailwindCSS + Vite)
├── data/
│   ├── raw_videos/       # Video test offline & demo
│   └── violation_snapshots/
├── weights/              # Trọng số .pt / .onnx / .engine
├── notebooks/            # Jupyter Notebooks (.ipynb) EDA & tiền xử lý dữ liệu
└── docker-compose.yml
```

## Thiết lập nhanh (Backend)

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
