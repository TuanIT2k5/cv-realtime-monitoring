"""Kiểm thử nghiệm thu T3.1: Xác minh file ONNX đã xuất chạy mượt với ObjectDetector và sai số mAP <= 0.5%."""

import json
from pathlib import Path
import sys
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.detector import ObjectDetector  # noqa: E402


def test_onnx_model_exists_and_runs_inference():
    onnx_path = PROJECT_ROOT / "weights" / "yolo11s_ppe_best.onnx"
    assert onnx_path.is_file() and onnx_path.stat().st_size > 10_000_000

    det = ObjectDetector(weights_path=onnx_path, device="cpu", imgsz=640, conf_threshold=0.30)
    sample_img = next((PROJECT_ROOT / "data" / "datasets" / "ppe-construction-safety-v1" / "test" / "images").glob("*.jpg"))
    frame, detections = det.detect_image(sample_img)

    assert frame is not None
    assert isinstance(detections, sv.Detections)
    assert len(det.class_names) == 7


def test_t31_export_verification_report_passes_dod():
    report_path = PROJECT_ROOT / "reports" / "benchmarks" / "t31_export_verification.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "onnx" in report["exported"]
    assert report["verification"]["onnx"]["dod_pass_drop_le_0_5pct"] is True
