"""Kiểm thử nghiệm thu T2.7 & T2.8: PolygonZone, PPE/Overspeed, Debouncing (>= N frames), Cooldown (30s) & Snapshot."""

from pathlib import Path
import sys
import cv2
import numpy as np
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.analyzer import SpatialAnalyzer  # noqa: E402


def _make_det(xyxy, cls_id, tid, conf=0.92):
    return sv.Detections(
        xyxy=np.array([xyxy], dtype=np.float32),
        confidence=np.array([conf], dtype=np.float32),
        class_id=np.array([cls_id], dtype=int),
        tracker_id=np.array([tid], dtype=int),
    )


def test_t27_detects_polygon_intrusion_ppe_and_overspeed(tmp_path: Path):
    """Nhận diện chính xác cả 3 nhóm sự kiện: Xâm nhập PolygonZone, Vi phạm PPE và Vượt tốc độ."""
    analyzer = SpatialAnalyzer(
        frame_width=1000,
        frame_height=1000,
        polygon_points_norm=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        polygon_enabled=True,
        speed_limit_kmh=60.0,
        debounce_frames=3,
        cooldown_seconds=30.0,
        save_snapshots=True,
        snapshots_dir=tmp_path,
    )
    frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
    names = {1: "Helmet", 2: "Non-Helmet", 3: "Person"}

    # Đối tượng ID 10 là Non-Helmet đứng giữa vùng cấm (500, 500) và chạy 75 km/h trong 3 frames liên tiếp
    det = _make_det([450, 400, 550, 500], cls_id=2, tid=10)
    events = []
    for i in range(3):
        res = analyzer.update(det, class_names=names, speeds={10: 75.0}, frame=frame, now_ts=100.0 + i * 0.033)
        events.extend(res.confirmed_events)

    vtypes = {e.violation_type for e in events}
    assert vtypes == {"INTRUSION", "PPE_NO_HELMET", "OVERSPEED"}, f"Thiếu sự kiện: {vtypes}"

    # Kiểm tra ảnh bằng chứng full-frame & crop đã được lưu và đọc lại bằng OpenCV
    for ev in events:
        assert ev.full_snapshot_path and Path(ev.full_snapshot_path).is_file()
        assert ev.crop_snapshot_path and Path(ev.crop_snapshot_path).is_file()
        assert cv2.imread(ev.full_snapshot_path) is not None
        assert cv2.imread(ev.crop_snapshot_path) is not None

    vis = analyzer.annotate(frame, analytics=res, fps=30.0)
    assert vis.shape == frame.shape


def test_t28_debouncing_eliminates_flicker_false_alarms(tmp_path: Path):
    """Nhiễu nhận diện nhầm 1–2 frame (10 đợt nháy giả) phải bị Debouncing (N=15) loại bỏ 100% (>80% DoD)."""
    analyzer = SpatialAnalyzer(
        frame_width=640,
        frame_height=480,
        debounce_frames=15,
        cooldown_seconds=30.0,
        save_snapshots=True,
        snapshots_dir=tmp_path,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    names = {1: "Helmet", 2: "Non-Helmet"}

    total_events = 0
    t = 0.0
    for burst in range(10):
        # 2 frame nhận nhầm Non-Helmet
        for _ in range(2):
            res = analyzer.update(_make_det([100, 100, 180, 180], cls_id=2, tid=5), class_names=names, frame=frame, now_ts=t)
            total_events += len(res.confirmed_events)
            t += 0.033
        # 3 frame bình thường (Helmet)
        for _ in range(3):
            res = analyzer.update(_make_det([100, 100, 180, 180], cls_id=1, tid=5), class_names=names, frame=frame, now_ts=t)
            total_events += len(res.confirmed_events)
            t += 0.033

    assert total_events == 0, f"Kỳ vọng 0 báo động giả, nhưng có {total_events}"
    assert analyzer.debouncer.total_suppressed_flickers == 10
    assert list(tmp_path.glob("*.jpg")) == []


def test_t28_cooldown_prevents_duplicate_spam_then_refires(tmp_path: Path):
    """Cùng 1 ID vi phạm liên tục 50 frames chỉ bắn đúng 1 cảnh báo + 1 cặp ảnh trong 30s Cooldown, sau 30s mới bắn lại."""
    analyzer = SpatialAnalyzer(
        frame_width=640,
        frame_height=480,
        debounce_frames=15,
        cooldown_seconds=30.0,
        save_snapshots=True,
        snapshots_dir=tmp_path,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    names = {2: "Non-Helmet"}
    det = _make_det([200, 150, 280, 230], cls_id=2, tid=7)

    # 50 frames liên tiếp ở 30 FPS (~1.67 giây, nằm trọn trong cửa sổ Cooldown 30s)
    fired = []
    for f in range(50):
        res = analyzer.update(det, class_names=names, frame=frame, now_ts=10.0 + f / 30.0)
        fired.extend(res.confirmed_events)

    assert len(fired) == 1, f"Kỳ vọng đúng 1 cảnh báo trong 30s cooldown, nhận được {len(fired)}"
    assert len(list(tmp_path.glob("*.jpg"))) == 2  # 1 full + 1 crop

    # Nhảy thời gian qua mốc +31 giây -> được phép ghi nhận lại sự kiện mới
    res_after = analyzer.update(det, class_names=names, frame=frame, now_ts=45.0)
    assert len(res_after.confirmed_events) == 1
    assert len(list(tmp_path.glob("*.jpg"))) == 4  # 2 full + 2 crop
