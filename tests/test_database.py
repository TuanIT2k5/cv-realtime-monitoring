"""Kiểm thử nghiệm thu T3.5: SQLAlchemy ViolationLog CRUD & Background Worker bất đồng bộ (không chặn FPS)."""

from pathlib import Path
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.analyzer import ViolationEvent  # noqa: E402
from backend.src.database.crud import (  # noqa: E402
    ViolationBackgroundWorker,
    create_violation,
    get_violation,
    get_violation_stats,
    list_violations,
    update_violation_status,
)
from backend.src.database.models import init_db  # noqa: E402


def test_t35_database_auto_init_and_crud(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'test_monitoring.db').as_posix()}"
    engine, SessionLocal = init_db(db_url)

    try:
        with SessionLocal() as session:
            v1 = create_violation(
                session,
                camera_id="cam_01",
                violation_type="PPE_NO_HELMET",
                tracker_id=12,
                confidence=0.91,
                label="Non-Helmet",
                image_path="data/violation_snapshots/a_full.jpg",
            )
            v2 = create_violation(
                session,
                camera_id="cam_02",
                violation_type="OVERSPEED",
                tracker_id=25,
                confidence=0.88,
                label="Overspeed 78.2 km/h",
                speed_kmh=78.2,
            )

            assert v1.id is not None and v2.id is not None
            fetched = get_violation(session, v1.id)
            assert fetched is not None and fetched.status == "UNRESOLVED"

            # Lọc theo camera_id và cập nhật trạng thái
            items_cam1, total_cam1 = list_violations(session, camera_id="cam_01")
            assert total_cam1 == 1 and items_cam1[0].tracker_id == 12

            updated = update_violation_status(session, v1.id, "RESOLVED")
            assert updated is not None and updated.status == "RESOLVED"

            stats = get_violation_stats(session)
            assert stats["total"] == 2
            assert stats["today_count"] == 2
            assert stats["by_type"]["PPE_NO_HELMET"] == 1
            assert stats["by_status"]["RESOLVED"] == 1
            assert stats["by_status"]["UNRESOLVED"] == 1
    finally:
        engine.dispose()


def test_t35_background_worker_non_blocking_db_and_snapshots(tmp_path: Path):
    """Đẩy 10 sự kiện vi phạm qua Background Worker: enqueue < 5ms (không chặn FPS), đủ 10 log DB + 20 ảnh JPEG."""
    db_url = f"sqlite:///{(tmp_path / 'worker_test.db').as_posix()}"
    snap_dir = tmp_path / "snapshots"
    engine, SessionLocal = init_db(db_url)
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)

    try:
        enqueue_times_ms = []
        with ViolationBackgroundWorker(SessionLocal, snapshots_dir=snap_dir) as worker:
            for i in range(10):
                ev = ViolationEvent(
                    event_id=f"ev_{i:02d}",
                    timestamp="2026-12-04T21:45:00",
                    camera_id="cam_01",
                    tracker_id=100 + i,
                    violation_type="PPE_NO_HELMET",
                    severity="danger",
                    label="Non-Helmet",
                    confidence=0.93,
                    bbox=(100, 100, 220, 220),
                )
                t0 = time.perf_counter()
                ok = worker.enqueue(ev, frame=frame)
                enqueue_times_ms.append((time.perf_counter() - t0) * 1000.0)
                assert ok is True

        assert worker.processed_count == 10
        assert worker.error_count == 0
        assert float(np.mean(enqueue_times_ms)) < 5.0, f"enqueue() quá chậm: {np.mean(enqueue_times_ms):.2f} ms"

        # Xác nhận đủ 10 bản ghi trong DB và mỗi bản ghi có cả ảnh full-frame & crop hợp lệ
        with SessionLocal() as session:
            items, total = list_violations(session, limit=20)
            assert total == 10
            for item in items:
                assert item.image_path and Path(item.image_path).is_file()
                assert item.crop_path and Path(item.crop_path).is_file()
                assert cv2.imread(item.image_path) is not None
    finally:
        engine.dispose()
