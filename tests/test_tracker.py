"""Kiểm thử nghiệm thu T1.6: Module `backend/src/core/tracker.py` (ByteTrack + Tracker ID ổn định + TraceAnnotator)."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from src.core.detector import ObjectDetector  # noqa: E402
from src.core.tracker import ObjectTracker  # noqa: E402


def test_tracker_from_config_and_reset():
    cfg_path = PROJECT_ROOT / "backend" / "configs" / "model_config.yaml"
    tracker = ObjectTracker.from_config(cfg_path, frame_rate=30)
    assert tracker.tracker_type == "bytetrack"
    tracker.reset()


def test_synthetic_object_keeps_stable_tracker_id():
    """Đối tượng di chuyển đều không bị che khuất phải giữ nguyên đúng 1 Tracker ID xuyên suốt 15 frames."""
    tracker = ObjectTracker(tracker_type="bytetrack", frame_rate=30)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    observed_ids = []
    for step in range(15):
        x1 = 50 + step * 8
        y1 = 100 + step * 3
        det = sv.Detections(
            xyxy=np.array([[x1, y1, x1 + 60, y1 + 40]], dtype=np.float32),
            confidence=np.array([0.92], dtype=np.float32),
            class_id=np.array([2], dtype=int),
        )
        tracked = tracker.update(det, frame=frame)
        assert len(tracked) == 1
        assert tracked.tracker_id is not None
        observed_ids.append(int(tracked.tracker_id[0]))

        annotated = tracker.annotate(frame, tracked, class_names={2: "car"})
        assert annotated.shape == frame.shape

    assert len(set(observed_ids)) == 1, f"Tracker ID bị nhảy dù không bị che khuất: {observed_ids}"


def test_detector_plus_tracker_on_real_video():
    """Chạy Detector + ByteTrack trên 20 frame liên tiếp của traffic_highway_day.mp4 và kiểm tra độ ổn định ID."""
    detector = ObjectDetector(
        weights_path=PROJECT_ROOT / "weights" / "yolo11s.pt",
        device="cuda",
        imgsz=640,
        conf_threshold=0.35,
        target_classes=["car", "motorcycle", "bus", "truck"],
    )
    tracker = ObjectTracker(tracker_type="bytetrack", frame_rate=25)

    video_path = PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4"
    id_lifespans: Counter[int] = Counter()

    for _, frame, detections in detector.detect_video(video_path, max_frames=20):
        tracked = tracker.update(detections, frame=frame)
        assert isinstance(tracked, sv.Detections)
        if tracked.tracker_id is not None:
            for tid in tracked.tracker_id:
                id_lifespans[int(tid)] += 1
        annotated = tracker.annotate(frame, tracked, class_names=detector.class_names)
        assert annotated.shape == frame.shape

    # Phải có ít nhất 1 phương tiện được theo dõi xuyên suốt >= 10/20 khung hình liên tiếp
    longest_track = max(id_lifespans.values(), default=0)
    assert longest_track >= 10, f"Không có đối tượng nào giữ ID đủ lâu (longest={longest_track}, counts={id_lifespans})"
