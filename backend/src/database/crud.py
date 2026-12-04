"""Thao tác CRUD trên `ViolationLog` và Background Worker ghi DB + lưu ảnh bằng chứng bất đồng bộ (Sprint 3 — T3.5)."""

from __future__ import annotations

import queue
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, sessionmaker

from backend.src.core.analyzer import ViolationEvent, save_evidence_snapshots
from backend.src.database.models import ViolationLog

VALID_STATUSES = {"UNRESOLVED", "RESOLVED", "FALSE_ALARM"}


def create_violation(
    session: Session,
    *,
    camera_id: str,
    violation_type: str,
    tracker_id: int,
    confidence: float,
    image_path: str | None = None,
    crop_path: str | None = None,
    severity: str = "danger",
    label: str = "",
    speed_kmh: float | None = None,
    status: str = "UNRESOLVED",
    timestamp: datetime | None = None,
) -> ViolationLog:
    record = ViolationLog(
        timestamp=timestamp or datetime.now(),
        camera_id=camera_id,
        violation_type=violation_type,
        severity=severity,
        label=label,
        tracker_id=int(tracker_id),
        confidence=float(confidence),
        speed_kmh=float(speed_kmh) if speed_kmh is not None else None,
        image_path=image_path,
        crop_path=crop_path,
        status=status,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_violation(session: Session, violation_id: int) -> ViolationLog | None:
    return session.get(ViolationLog, int(violation_id))


def list_violations(
    session: Session,
    *,
    camera_id: str | None = None,
    violation_type: str | None = None,
    status: str | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[ViolationLog], int]:
    """Truy vấn lịch sử vi phạm có lọc đa tiêu chí & phân trang; trả về `(items, total_count)`."""
    filters = []
    if camera_id:
        filters.append(ViolationLog.camera_id == camera_id)
    if violation_type:
        filters.append(ViolationLog.violation_type == violation_type)
    if status:
        filters.append(ViolationLog.status == status)
    if start_date:
        filters.append(ViolationLog.timestamp >= start_date)
    if end_date:
        filters.append(ViolationLog.timestamp <= end_date)

    count_stmt = select(func.count(ViolationLog.id)).where(*filters)
    total = int(session.scalar(count_stmt) or 0)

    items_stmt = (
        select(ViolationLog)
        .where(*filters)
        .order_by(desc(ViolationLog.timestamp), desc(ViolationLog.id))
        .limit(max(1, int(limit)))
        .offset(max(0, int(offset)))
    )
    items = list(session.scalars(items_stmt).all())
    return items, total


def update_violation_status(session: Session, violation_id: int, new_status: str) -> ViolationLog | None:
    """Cập nhật trạng thái xử lý (`UNRESOLVED` / `RESOLVED` / `FALSE_ALARM`)."""
    norm_status = new_status.strip().upper()
    if norm_status not in VALID_STATUSES:
        raise ValueError(f"Trạng thái không hợp lệ '{new_status}'. Hợp lệ: {sorted(VALID_STATUSES)}")
    record = session.get(ViolationLog, int(violation_id))
    if record is None:
        return None
    record.status = norm_status
    session.commit()
    session.refresh(record)
    return record


def get_violation_stats(session: Session, camera_id: str | None = None) -> dict:
    """Tổng hợp số liệu cho KPI Cards, Donut Chart (theo loại) và Bar Chart (theo giờ)."""
    stmt = select(ViolationLog)
    if camera_id:
        stmt = stmt.where(ViolationLog.camera_id == camera_id)
    rows = list(session.scalars(stmt).all())

    today = datetime.now().date()
    by_type: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    by_hour: Counter[int] = Counter()
    today_count = 0

    for r in rows:
        by_type[r.violation_type] += 1
        by_status[r.status] += 1
        if r.timestamp:
            by_hour[r.timestamp.hour] += 1
            if r.timestamp.date() == today:
                today_count += 1

    return {
        "total": len(rows),
        "today_count": today_count,
        "by_type": dict(by_type),
        "by_status": dict(by_status),
        "by_hour": {f"{h:02d}:00": by_hour.get(h, 0) for h in range(24)},
    }


class ViolationBackgroundWorker:
    """Worker chạy luồng nền chuyên lưu ảnh bằng chứng (full-frame + crop) và ghi `ViolationLog` vào DB
    mà hoàn toàn không chặn (non-blocking) luồng suy luận AI / FPS chính.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        snapshots_dir: str | Path = "data/violation_snapshots",
        max_queue_size: int = 256,
    ) -> None:
        self.session_factory = session_factory
        self.snapshots_dir = Path(snapshots_dir)
        self._queue: queue.Queue[tuple[ViolationEvent, np.ndarray | None] | None] = queue.Queue(maxsize=max_queue_size)
        self._thread: threading.Thread | None = None
        self._running = False

        self.processed_count: int = 0
        self.dropped_count: int = 0
        self.error_count: int = 0

    def start(self) -> "ViolationBackgroundWorker":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, name="ViolationDBWorker", daemon=True)
        self._thread.start()
        return self

    def stop(self, flush: bool = True, timeout: float = 5.0) -> None:
        if not self._running:
            return
        self._running = False
        if flush:
            self._queue.put(None)  # Sentinel để xử lý nốt toàn bộ mục còn trong hàng đợi
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def __enter__(self) -> "ViolationBackgroundWorker":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop(flush=True)

    def enqueue(self, event: ViolationEvent, frame: np.ndarray | None = None) -> bool:
        """Đẩy sự kiện vi phạm vào hàng đợi nền (non-blocking, trả về ngay < 0.5ms)."""
        frame_copy = frame.copy() if frame is not None else None
        try:
            self._queue.put_nowait((event, frame_copy))
            return True
        except queue.Full:
            self.dropped_count += 1
            return False

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            event, frame = item
            try:
                full_path = event.full_snapshot_path
                crop_path = event.crop_snapshot_path
                if frame is not None and (not full_path or not crop_path):
                    full_path, crop_path = save_evidence_snapshots(
                        frame=frame,
                        bbox=event.bbox,
                        violation_type=event.violation_type,
                        tracker_id=event.tracker_id,
                        label=event.label,
                        snapshots_dir=self.snapshots_dir,
                    )

                ts = datetime.fromisoformat(event.timestamp) if event.timestamp else datetime.now()
                with self.session_factory() as session:
                    create_violation(
                        session,
                        camera_id=event.camera_id,
                        violation_type=event.violation_type,
                        severity=event.severity,
                        label=event.label,
                        tracker_id=event.tracker_id,
                        confidence=event.confidence,
                        speed_kmh=event.speed_kmh,
                        image_path=full_path,
                        crop_path=crop_path,
                        status="UNRESOLVED",
                        timestamp=ts,
                    )
                self.processed_count += 1
            except Exception:
                self.error_count += 1
            finally:
                self._queue.task_done()
