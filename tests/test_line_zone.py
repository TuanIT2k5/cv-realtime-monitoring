"""Kiểm thử nghiệm thu T1.7: Đếm vượt vạch `sv.LineZone` (IN/OUT), lưu YAML và xuất video kết quả MVP."""

from pathlib import Path
import sys
import cv2
import numpy as np
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.analyzer import SpatialAnalyzer  # noqa: E402
from backend.src.core.detector import ObjectDetector  # noqa: E402
from backend.src.core.tracker import ObjectTracker  # noqa: E402
from backend.src.pipeline.processor import MVPVideoProcessor  # noqa: E402


def test_line_zone_synthetic_in_out_accuracy():
    """Kiểm chứng bộ đếm vượt vạch IN/OUT đạt độ chính xác 100% trên 2 đối tượng đi ngược chiều."""
    analyzer = SpatialAnalyzer(
        frame_width=640,
        frame_height=480,
        line_start_norm=(0.0, 0.5),
        line_end_norm=(1.0, 0.5),
    )

    # ID 1 đi từ trên xuống dưới (y: 120 -> 360), ID 2 đi từ dưới lên trên (y: 360 -> 120)
    last = None
    for step in range(25):
        y1_bottom = 120 + step * 10
        y2_bottom = 360 - step * 10
        det = sv.Detections(
            xyxy=np.array(
                [
                    [100, y1_bottom - 40, 160, y1_bottom],
                    [400, y2_bottom - 40, 460, y2_bottom],
                ],
                dtype=np.float32,
            ),
            confidence=np.array([0.95, 0.95], dtype=np.float32),
            class_id=np.array([2, 2], dtype=int),
            tracker_id=np.array([1, 2], dtype=int),
        )
        last = analyzer.update(det)

    assert last is not None
    assert last.in_count == 1 and last.out_count == 1, f"Kỳ vọng IN=1, OUT=1; nhận được IN={last.in_count}, OUT={last.out_count}"


def test_save_and_reload_line_zone_yaml(tmp_path: Path):
    cfg = tmp_path / "camera_zones.yaml"
    SpatialAnalyzer.save_line_zone_to_config(cfg, [0.15, 0.6], [0.85, 0.6])
    analyzer = SpatialAnalyzer.from_config(cfg, frame_width=1000, frame_height=500)
    assert analyzer.line_start_norm == (0.15, 0.6)
    assert analyzer.line_end_norm == (0.85, 0.6)


def test_mvp_video_export_with_line_crossing():
    """Chạy full MVP Pipeline trên video mẫu và xác nhận video output hiển thị rõ kèm đếm vượt vạch > 0."""
    detector = ObjectDetector.from_config(PROJECT_ROOT / "backend" / "configs" / "model_config.yaml")
    detector.update_params(target_classes=["car", "motorcycle", "bus", "truck"])
    detector.warmup(iterations=2)

    tracker = ObjectTracker.from_config(PROJECT_ROOT / "backend" / "configs" / "model_config.yaml")
    processor = MVPVideoProcessor(
        detector=detector,
        tracker=tracker,
        zones_config_path=PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml",
    )

    out_video = PROJECT_ROOT / "reports" / "mvp_demo_traffic.mp4"
    summary = processor.process_video(
        video_path=PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4",
        output_path=out_video,
        max_frames=120,  # ~5 giây video cao tốc đủ nhiều xe vượt vạch
        resize_width=1280,
    )

    assert out_video.is_file() and out_video.stat().st_size > 100_000
    assert summary["frames_processed"] == 120
    assert summary["total_crossed"] > 0, f"Kỳ vọng có xe vượt vạch trên traffic_highway_day.mp4, summary={summary}"

    # Kiểm tra video output đọc lại được bằng OpenCV
    cap = cv2.VideoCapture(str(out_video))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None and frame.shape[1] == 1280
