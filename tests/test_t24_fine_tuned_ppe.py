"""Kiểm thử nghiệm thu T2.4: Nạp linh hoạt trọng số fine-tune PPE, ánh xạ màu An toàn/Vi phạm & test video thực tế."""

from pathlib import Path
import sys
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.detector import ObjectDetector  # noqa: E402
from backend.src.core.tracker import ObjectTracker  # noqa: E402


def test_ppe_profile_loading_and_semantic_colors():
    cfg_path = PROJECT_ROOT / "backend" / "configs" / "model_config.yaml"
    det = ObjectDetector.from_config(cfg_path, profile="ppe")

    assert det.profile_name == "ppe"
    assert "yolo11s_ppe_best.pt" in det.weights_path
    assert len(det.class_names) == 7

    # Kiểm tra ánh xạ màu ngữ nghĩa (An toàn: Xanh lá #10B981, Vi phạm: Đỏ #EF4444, Cảnh báo: Vàng cam #F59E0B)
    helmet_style = det.get_label_style("Helmet")
    assert helmet_style.group == "safe" and helmet_style.hex_color == "#10B981" and not helmet_style.is_violation

    non_helmet_style = det.get_label_style("Non-Helmet")
    assert non_helmet_style.group == "violation" and non_helmet_style.hex_color == "#EF4444" and non_helmet_style.is_violation

    bare_arms_style = det.get_label_style("bare-arms")
    assert bare_arms_style.group == "warning" and bare_arms_style.hex_color == "#F59E0B" and bare_arms_style.is_violation


def test_dynamic_switch_weights():
    det = ObjectDetector.from_config(PROJECT_ROOT / "backend" / "configs" / "model_config.yaml", profile="ppe")
    assert len(det.class_names) == 7

    det.switch_weights(PROJECT_ROOT / "weights" / "yolo11s.pt")
    assert len(det.class_names) == 80  # Chuyển nóng sang COCO thành công

    det.switch_weights(PROJECT_ROOT / "weights" / "yolo11s_ppe_best.pt")
    assert len(det.class_names) == 7


def test_fine_tuned_ppe_on_real_video_and_export_demo():
    """So sánh trực tiếp trọng số fine-tune mới vs COCO Tuần 2 trên ppe_site_1.mp4 và xuất video màu An toàn/Vi phạm."""
    cfg_path = PROJECT_ROOT / "backend" / "configs" / "model_config.yaml"
    ppe_det = ObjectDetector.from_config(cfg_path, profile="ppe")
    ppe_det.warmup(iterations=2)

    coco_det = ObjectDetector.from_config(cfg_path, profile=None)
    coco_det.warmup(iterations=2)

    tracker = ObjectTracker.from_config(cfg_path)
    video_path = PROJECT_ROOT / "data" / "raw_videos" / "ppe_site_1.mp4"
    out_video = PROJECT_ROOT / "reports" / "ppe_demo_site1.mp4"
    out_video.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    ppe_gear_detections = 0
    coco_gear_detections = 0
    frames = 0

    try:
        while frames < 90:
            ok, frame = cap.read()
            if not ok:
                break

            det_ppe = ppe_det.detect(frame)
            tracked = tracker.update(det_ppe, frame=frame)
            annotated = tracker.annotate(
                frame,
                tracked,
                class_names=ppe_det.class_names,
                label_style_fn=ppe_det.get_label_style,
            )
            writer.write(annotated)

            for cid in det_ppe.class_id:
                cname = ppe_det.class_names[int(cid)]
                if cname in ("Helmet", "Non-Helmet", "Vest", "Gloves", "Shoes"):
                    ppe_gear_detections += 1

            det_coco = coco_det.detect(frame)
            for cid in det_coco.class_id:
                cname = coco_det.class_names[int(cid)]
                if cname in ("Helmet", "Non-Helmet", "Vest", "Gloves", "Shoes"):
                    coco_gear_detections += 1

            frames += 1
    finally:
        cap.release()
        writer.release()

    assert out_video.is_file() and out_video.stat().st_size > 100_000
    assert coco_gear_detections == 0
    assert ppe_gear_detections > 50, f"Kỳ vọng phát hiện rõ trang bị PPE trên ppe_site_1.mp4, nhận được {ppe_gear_detections}"
