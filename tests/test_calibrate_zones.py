"""Kiểm thử nghiệm thu T2.5: Công cụ `backend/scripts/calibrate_zones.py` chuẩn hóa tọa độ (0.0–1.0) & lưu YAML."""

from pathlib import Path
import sys
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "scripts"))

from calibrate_zones import ZoneCalibrator, load_reference_frame  # noqa: E402


def test_load_reference_frame_from_video():
    video = PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4"
    frame = load_reference_frame(str(video), frame_index=10, max_width=1280)
    assert frame is not None and frame.shape[1] == 1280 and frame.shape[0] == 720


def test_calibrator_click_normalize_undo_and_save_yaml(tmp_path: Path):
    cfg_path = tmp_path / "camera_zones.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"camera_id": "cam_test", "mode": "traffic", "homography": {"target_width_meters": 12.0, "target_height_meters": 30.0}}),
        encoding="utf-8",
    )

    frame = np.zeros((500, 1000, 3), dtype=np.uint8)
    cal = ZoneCalibrator(frame=frame, config_path=cfg_path)

    # 1. Chọn 2 điểm LineZone
    cal.set_mode("line")
    cal.add_point(100, 300)
    cal.add_point(900, 300)

    # 2. Chọn 4 điểm PolygonZone + thử Undo
    cal.set_mode("polygon")
    cal.add_point(200, 100)
    cal.add_point(800, 100)
    cal.add_point(800, 400)
    cal.add_point(200, 400)
    cal.add_point(500, 450)
    cal.undo()
    assert len(cal.points["polygon"]) == 4

    # 3. Chọn 4 điểm Homography
    cal.set_mode("homography")
    cal.add_point(350, 200)
    cal.add_point(650, 200)
    cal.add_point(900, 450)
    cal.add_point(100, 450)

    # 4. Render canvas không lỗi
    canvas = cal.render_canvas()
    assert canvas.shape == frame.shape

    # 5. Lưu YAML và xác minh toàn bộ tọa độ chuẩn hóa trong [0.0, 1.0] & giữ nguyên trường cũ
    cal.save_to_yaml()
    saved = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert saved["camera_id"] == "cam_test"
    assert saved["line_zone"]["start"] == [0.1, 0.6]
    assert saved["line_zone"]["end"] == [0.9, 0.6]
    assert saved["polygon_zone"]["enabled"] is True
    assert len(saved["polygon_zone"]["points"]) == 4
    assert saved["homography"]["enabled"] is True
    assert saved["homography"]["target_width_meters"] == 12.0
    assert saved["homography"]["source_points"] == [[0.35, 0.4], [0.65, 0.4], [0.9, 0.9], [0.1, 0.9]]
