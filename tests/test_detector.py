"""Kiểm thử nghiệm thu T1.5: Module `backend/src/core/detector.py` (YOLO11s + sv.Detections)."""

from pathlib import Path
import sys
import supervision as sv
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from src.core.detector import ObjectDetector  # noqa: E402


@pytest.fixture(scope="module")
def detector() -> ObjectDetector:
    det = ObjectDetector(
        weights_path=PROJECT_ROOT / "weights" / "yolo11s.pt",
        device="cuda",
        imgsz=640,
        conf_threshold=0.35,
        iou_threshold=0.45,
    )
    det.warmup(iterations=2)
    return det


def test_detector_from_config():
    cfg_path = PROJECT_ROOT / "backend" / "configs" / "model_config.yaml"
    det = ObjectDetector.from_config(cfg_path)
    assert det.imgsz == 640
    assert det.conf_threshold == 0.35
    assert det.iou_threshold == 0.45
    assert len(det.class_names) == 80  # COCO pre-trained


def test_detect_on_image_returns_sv_detections(detector: ObjectDetector):
    sample_img = next((PROJECT_ROOT / "data" / "datasets" / "traffic-detection-v1" / "test" / "images").glob("*.jpg"))
    frame, detections = detector.detect_image(sample_img)

    assert frame is not None and frame.ndim == 3
    assert isinstance(detections, sv.Detections)
    assert detections.xyxy.ndim == 2 and detections.xyxy.shape[1] == 4
    if len(detections) > 0:
        assert float(detections.confidence.min()) >= detector.conf_threshold - 1e-6


def test_filter_by_target_classes_and_hot_update(detector: ObjectDetector):
    sample_img = next((PROJECT_ROOT / "data" / "datasets" / "traffic-detection-v1" / "test" / "images").glob("*.jpg"))

    # Lọc theo tên lớp COCO (car=2, motorcycle=3)
    detector.update_params(conf_threshold=0.25, target_classes=["car", "motorcycle"])
    assert detector.target_class_ids == [2, 3]

    _, detections = detector.detect_image(sample_img)
    assert isinstance(detections, sv.Detections)
    if len(detections) > 0:
        assert set(detections.class_id.tolist()).issubset({2, 3})
        assert float(detections.confidence.min()) >= 0.25 - 1e-6

    # Khôi phục bộ lọc về mặc định
    detector.update_params(conf_threshold=0.35, clear_target_classes=True)
    assert detector.target_class_ids is None


def test_detect_on_video_returns_sv_detections(detector: ObjectDetector):
    video_path = PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4"
    frames_processed = 0
    total_objects = 0

    for idx, frame, detections in detector.detect_video(video_path, max_frames=5):
        assert idx == frames_processed
        assert isinstance(detections, sv.Detections)
        assert detector.last_inference_ms > 0
        total_objects += len(detections)
        frames_processed += 1

    assert frames_processed == 5
    assert total_objects > 0, "Kỳ vọng phát hiện được phương tiện trên traffic_highway_day.mp4"
