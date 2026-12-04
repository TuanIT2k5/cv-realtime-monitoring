"""Kiểm thử nghiệm thu T2.6: Ma trận Homography & ước lượng vận tốc km/h ổn định với Moving Average."""

from pathlib import Path
import sys
import numpy as np
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.detector import ObjectDetector  # noqa: E402
from backend.src.core.perspective import SpeedEstimator, ViewTransformer  # noqa: E402
from backend.src.core.tracker import ObjectTracker  # noqa: E402


def test_homography_constant_speed_accuracy():
    """Xe di chuyển đều 10 m/s (= 36.0 km/h) trên mặt phẳng chuẩn hóa phải ước lượng chính xác ~36.0 km/h."""
    # Vùng hình chữ nhật chuẩn hóa trùng khớp kích thước ảnh 1000x1000 -> 10m x 30m
    est = SpeedEstimator(
        frame_width=1000,
        frame_height=1000,
        source_points_norm=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        target_width_meters=10.0,
        target_height_meters=30.0,
        fps=30.0,
        speed_limit_kmh=60.0,
        position_window=8,
        smoothing_window=6,
    )

    # 10 m/s trên 30m chiều cao = 1/3 chiều cao mỗi giây -> 1000 / (3 * 30) = 11.111 px/frame
    px_per_frame = 1000.0 / 90.0
    speeds = []
    for f in range(30):
        y_bottom = 100.0 + f * px_per_frame
        det = sv.Detections(
            xyxy=np.array([[450.0, y_bottom - 40.0, 550.0, y_bottom]], dtype=np.float32),
            confidence=np.array([0.95], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            tracker_id=np.array([1], dtype=int),
        )
        sp = est.update(det, frame_idx=f)
        if 1 in sp:
            speeds.append(sp[1])

    assert len(speeds) >= 20
    assert abs(speeds[-1] - 36.0) < 0.8, f"Kỳ vọng ~36.0 km/h, nhận được {speeds[-1]}"
    assert not est.is_overspeed(1)


def test_moving_average_suppresses_box_jitter_and_detects_overspeed():
    """Khi bounding box bị rung ngẫu nhiên ±3px, tốc độ vẫn ổn định không nhảy vọt bất thường."""
    rng = np.random.default_rng(42)
    est = SpeedEstimator(
        frame_width=1000,
        frame_height=1000,
        source_points_norm=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        target_width_meters=10.0,
        target_height_meters=30.0,
        fps=30.0,
        speed_limit_kmh=60.0,
        position_window=8,
        smoothing_window=8,
    )

    # ID 1 chạy 72 km/h (= 20 m/s -> 22.222 px/frame) kèm nhiễu rung ±3px; ID 2 đứng yên kèm nhiễu rung ±1px
    px_per_frame_fast = (20.0 / 30.0) * (1000.0 / 30.0)
    fast_speeds = []
    still_speeds = []
    for f in range(40):
        jitter_fast = float(rng.uniform(-3.0, 3.0))
        jitter_still = float(rng.uniform(-1.0, 1.0))
        y_fast = 50.0 + f * px_per_frame_fast + jitter_fast
        y_still = 500.0 + jitter_still
        det = sv.Detections(
            xyxy=np.array(
                [
                    [200.0, y_fast - 40.0, 280.0, y_fast],
                    [700.0, y_still - 40.0, 780.0, y_still],
                ],
                dtype=np.float32,
            ),
            confidence=np.array([0.92, 0.92], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
            tracker_id=np.array([1, 2], dtype=int),
        )
        sp = est.update(det, frame_idx=f)
        if f >= 15:
            fast_speeds.append(sp[1])
            still_speeds.append(sp[2])

    assert float(np.std(fast_speeds)) < 3.0, f"Tốc độ bị rung mạnh: std={np.std(fast_speeds):.2f}"
    assert abs(float(np.mean(fast_speeds)) - 72.0) < 4.0
    assert est.is_overspeed(1) is True
    assert float(np.mean(still_speeds)) < 2.0
    assert est.is_overspeed(2) is False


def test_speed_estimator_on_real_highway_video():
    """Chạy SpeedEstimator cùng Detector + ByteTrack trên traffic_highway_day.mp4 và vẽ nhãn km/h."""
    detector = ObjectDetector.from_config(PROJECT_ROOT / "backend" / "configs" / "model_config.yaml", profile=None)
    detector.update_params(target_classes=["car", "motorcycle", "bus", "truck"])
    tracker = ObjectTracker.from_config(PROJECT_ROOT / "backend" / "configs" / "model_config.yaml")

    est = SpeedEstimator.from_config(
        PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml",
        frame_width=1280,
        frame_height=720,
        fps=25.0,
    )
    est.enabled = True

    import cv2

    cap = cv2.VideoCapture(str(PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4"))
    observed_speeds = []
    for f in range(40):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
        det = detector.detect(frame)
        tracked = tracker.update(det, frame=frame)
        sp = est.update(tracked, frame_idx=f)
        observed_speeds.extend(sp.values())
        annotated = est.annotate(frame, tracked, speeds=sp, show_homography_zone=True)
        assert annotated.shape == frame.shape
    cap.release()

    assert len(observed_speeds) > 0
    assert all(0.0 <= s <= 180.0 for s in observed_speeds)
