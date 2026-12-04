"""ORM Schema (SQLAlchemy 2.0) cho hệ thống giám sát — bảng `ViolationLog` (Sprint 3 — T3.5).

Hỗ trợ tự động khởi tạo bảng với cả SQLite (Dev: `sqlite:///data/monitoring.db`)
và PostgreSQL (Prod: qua biến môi trường `DATABASE_URL`).
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from sqlalchemy import DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "monitoring.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


class Base(DeclarativeBase):
    pass


class ViolationLog(Base):
    """Bảng lưu lịch sử sự kiện vi phạm (PPE, Xâm nhập vùng cấm, Vượt tốc độ)."""

    __tablename__ = "violation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True, nullable=False)
    camera_id: Mapped[str] = mapped_column(String(64), default="cam_01", index=True, nullable=False)
    violation_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default="danger", nullable=False)
    label: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    tracker_id: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    crop_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="UNRESOLVED", index=True, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(timespec="seconds") if self.timestamp else None,
            "camera_id": self.camera_id,
            "violation_type": self.violation_type,
            "severity": self.severity,
            "label": self.label,
            "tracker_id": self.tracker_id,
            "confidence": round(float(self.confidence), 3),
            "speed_kmh": round(float(self.speed_kmh), 1) if self.speed_kmh is not None else None,
            "image_path": self.image_path,
            "crop_path": self.crop_path,
            "status": self.status,
        }


def create_db_engine(database_url: str | None = None):
    """Khởi tạo SQLAlchemy Engine hỗ trợ SQLite (đa luồng) và PostgreSQL."""
    url = database_url or os.getenv("DATABASE_URL") or DEFAULT_DATABASE_URL
    connect_args = {}
    if url.startswith("sqlite:///"):
        db_file = Path(url.replace("sqlite:///", "", 1))
        if str(db_file) != ":memory:":
            db_file.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False}
    return create_engine(url, connect_args=connect_args, future=True)


def init_db(database_url: str | None = None) -> tuple[object, sessionmaker[Session]]:
    """Tự động tạo bảng trong DB và trả về `(engine, SessionLocal)`."""
    engine = create_db_engine(database_url)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    return engine, session_factory
