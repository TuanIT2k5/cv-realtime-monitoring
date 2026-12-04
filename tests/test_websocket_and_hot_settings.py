"""Kiểm thử nghiệm thu T3.7 & T3.8: WebSocket streaming JPEG+metadata & chỉnh nóng tham số AI không restart."""

import base64
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.api.main import create_app  # noqa: E402


def _build_client(tmp_path: Path) -> TestClient:
    db_url = f"sqlite:///{(tmp_path / 'ws_test.db').as_posix()}"
    zones_copy = tmp_path / "camera_zones.yaml"
    shutil.copy2(PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml", zones_copy)
    app = create_app(
        database_url=db_url,
        zones_config_path=zones_copy,
        snapshots_dir=tmp_path / "snapshots",
    )
    return TestClient(app)


def test_t37_t38_websocket_stream_and_hot_settings(tmp_path: Path):
    """Khởi chạy Demo 1-click, nhận khung hình JPEG+JSON qua WebSocket và chỉnh nóng Confidence ngay lúc chạy."""
    with _build_client(tmp_path) as client:
        # 1. Liệt kê video & weights có sẵn
        r_assets = client.get("/videos")
        assert r_assets.status_code == 200
        assert len(r_assets.json()["videos"]) >= 3
        assert "yolo11s_ppe_best.pt" in r_assets.json()["weights"]

        # 2. Bấm chạy Video Demo mẫu (PPE) 1-click
        r_demo = client.post("/stream/demo", json={"profile": "ppe"})
        assert r_demo.status_code == 200
        assert r_demo.json()["profile"] == "ppe"

        # 3. Kết nối WebSocket /ws/stream nhận ít nhất 3 khung hình JPEG hợp lệ + metadata
        received_frames = 0
        with client.websocket_connect("/ws/stream") as ws:
            for _ in range(25):
                pkt = ws.receive_json()
                if pkt.get("frame_b64"):
                    raw = base64.b64decode(pkt["frame_b64"])
                    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    assert img is not None and img.shape[0] > 0 and img.shape[1] > 0
                    meta = pkt["meta"]
                    assert meta["fps"] > 0
                    assert meta["inference_ms"] > 0
                    received_frames += 1
                    if received_frames >= 3:
                        break
        assert received_frames >= 3, "Không nhận được đủ khung hình JPEG qua WebSocket /ws/stream"

        # 4. T3.8: Chỉnh nóng Confidence, Debouncing, Privacy Blur, Overlay ngay lúc luồng đang chạy
        r_patch = client.patch(
            "/settings",
            json={
                "conf_threshold": 0.55,
                "debounce_frames": 20,
                "privacy_blur": True,
                "show_traces": False,
            },
        )
        assert r_patch.status_code == 200
        s = r_patch.json()
        assert s["conf_threshold"] == 0.55
        assert s["debounce_frames"] == 20
        assert s["privacy_blur"] is True
        assert s["show_traces"] is False

        # Xác nhận tham số đã có hiệu lực ngay lập tức trên detector & analyzer đang chạy
        mgr = client.app.state.stream_manager
        assert mgr.detector.conf_threshold == 0.55
        assert mgr.analyzer.debouncer.debounce_frames == 20

        # 5. Kiểm tra lấy ảnh tĩnh /stream/snapshot cho Zone Calibration Studio
        r_snap = client.get("/stream/snapshot")
        assert r_snap.status_code == 200
        assert r_snap.headers["content-type"] == "image/jpeg"
        assert len(r_snap.content) > 5_000

        # 6. Dừng luồng sạch sẽ
        r_stop = client.post("/stream/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["status"] == "STOPPED"
