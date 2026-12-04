"""REST API quản lý lịch sử vi phạm, cấu hình vùng giám sát (zones) và thống kê (Sprint 3 — T3.6).

Toàn bộ dữ liệu đầu vào/đầu ra được validate chặt chẽ bằng Pydantic v2 và tự động sinh Swagger UI tại `/docs`.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.src.database.crud import (
    get_violation,
    get_violation_stats,
    list_violations,
    update_violation_status,
)

router = APIRouter(tags=["Monitoring REST API"])


# ---------------------------------------------------------------------------
# Pydantic Schemas (Validation & Swagger Documentation)
# ---------------------------------------------------------------------------

class ViolationItem(BaseModel):
    id: int
    timestamp: str | None
    camera_id: str
    violation_type: str
    severity: str
    label: str
    tracker_id: int
    confidence: float
    speed_kmh: float | None = None
    image_path: str | None = None
    crop_path: str | None = None
    status: str


class ViolationListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ViolationItem]


class ViolationStatusUpdate(BaseModel):
    status: Literal["UNRESOLVED", "RESOLVED", "FALSE_ALARM"] = Field(
        ..., description="Trạng thái xử lý: UNRESOLVED, RESOLVED hoặc FALSE_ALARM"
    )


def _validate_norm_point(pt: list[float]) -> list[float]:
    if len(pt) != 2:
        raise ValueError("Mỗi tọa độ phải gồm đúng 2 giá trị [x, y]")
    x, y = float(pt[0]), float(pt[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"Tọa độ chuẩn hóa phải nằm trong [0.0, 1.0], nhận được [{x}, {y}]")
    return [round(x, 4), round(y, 4)]


class LineZoneSchema(BaseModel):
    start: list[float] = Field(..., min_length=2, max_length=2)
    end: list[float] = Field(..., min_length=2, max_length=2)

    @field_validator("start", "end")
    @classmethod
    def check_point(cls, v: list[float]) -> list[float]:
        return _validate_norm_point(v)


class PolygonZoneSchema(BaseModel):
    enabled: bool = False
    points: list[list[float]] = Field(default_factory=list)

    @field_validator("points")
    @classmethod
    def check_points(cls, v: list[list[float]]) -> list[list[float]]:
        return [_validate_norm_point(p) for p in v]


class HomographySchema(BaseModel):
    enabled: bool = False
    source_points: list[list[float]] = Field(default_factory=list)
    target_width_meters: float = Field(10.0, gt=0.0, le=500.0)
    target_height_meters: float = Field(25.0, gt=0.0, le=1000.0)
    speed_limit_kmh: float = Field(60.0, gt=1.0, le=300.0)

    @field_validator("source_points")
    @classmethod
    def check_source_points(cls, v: list[list[float]]) -> list[list[float]]:
        if v and len(v) != 4:
            raise ValueError("Homography yêu cầu đúng 4 điểm hình thang (TL, TR, BR, BL)")
        return [_validate_norm_point(p) for p in v]


class CameraZonesPayload(BaseModel):
    camera_id: str = Field("cam_01", min_length=1, max_length=64)
    mode: Literal["traffic", "ppe"] = "ppe"
    line_zone: LineZoneSchema
    polygon_zone: PolygonZoneSchema
    homography: HomographySchema


class StatsResponse(BaseModel):
    total: int
    today_count: int
    by_type: dict[str, int]
    by_status: dict[str, int]
    by_hour: dict[str, int]


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

def get_db(request: Request):
    session_factory = request.app.state.session_factory
    with session_factory() as session:
        yield session


def get_zones_path(request: Request) -> Path:
    return Path(request.app.state.zones_config_path)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/health", summary="Kiểm tra trạng thái Backend")
def health_check() -> dict:
    return {"status": "ok", "service": "cv-realtime-monitoring"}


@router.get("/violations", response_model=ViolationListResponse, summary="Lấy danh sách lịch sử vi phạm (lọc & phân trang)")
def api_list_violations(
    camera_id: str | None = Query(None, description="Lọc theo mã camera (ví dụ cam_01)"),
    violation_type: str | None = Query(None, description="Lọc theo loại vi phạm (PPE_NO_HELMET, INTRUSION, OVERSPEED...)"),
    status: Literal["UNRESOLVED", "RESOLVED", "FALSE_ALARM"] | None = Query(None, description="Lọc theo trạng thái xử lý"),
    start_date: datetime | None = Query(None, description="Từ thời điểm (ISO-8601, VD: 2026-12-01T00:00:00)"),
    end_date: datetime | None = Query(None, description="Đến thời điểm (ISO-8601)"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> ViolationListResponse:
    items, total = list_violations(
        db,
        camera_id=camera_id,
        violation_type=violation_type,
        status=status,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
        offset=offset,
    )
    return ViolationListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[ViolationItem(**r.to_dict()) for r in items],
    )


@router.get("/violations/export/csv", summary="Xuất lịch sử vi phạm ra file CSV")
def api_export_violations_csv(
    camera_id: str | None = Query(None),
    violation_type: str | None = Query(None),
    status: Literal["UNRESOLVED", "RESOLVED", "FALSE_ALARM"] | None = Query(None),
    db: Session = Depends(get_db),
):
    items, _ = list_violations(
        db,
        camera_id=camera_id,
        violation_type=violation_type,
        status=status,
        limit=5000,
        offset=0,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "timestamp", "camera_id", "violation_type", "severity", "label", "tracker_id", "confidence", "speed_kmh", "status", "image_path"])
    for r in items:
        d = r.to_dict()
        writer.writerow([d["id"], d["timestamp"], d["camera_id"], d["violation_type"], d["severity"], d["label"], d["tracker_id"], d["confidence"], d["speed_kmh"], d["status"], d["image_path"]])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=violations_export.csv"},
    )


@router.get("/violations/{violation_id}", response_model=ViolationItem, summary="Xem chi tiết 1 bản ghi vi phạm")
def api_get_violation(violation_id: int, db: Session = Depends(get_db)) -> ViolationItem:
    rec = get_violation(db, violation_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy vi phạm ID={violation_id}")
    return ViolationItem(**rec.to_dict())


@router.patch("/violations/{violation_id}", response_model=ViolationItem, summary="Đánh dấu đã xử lý / báo nhầm cho vi phạm")
def api_patch_violation_status(
    violation_id: int,
    payload: ViolationStatusUpdate,
    db: Session = Depends(get_db),
) -> ViolationItem:
    updated = update_violation_status(db, violation_id, payload.status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy vi phạm ID={violation_id}")
    return ViolationItem(**updated.to_dict())


@router.get("/zones", response_model=CameraZonesPayload, summary="Đọc cấu hình vùng giám sát hiện tại từ camera_zones.yaml")
def api_get_zones(zones_path: Path = Depends(get_zones_path)) -> CameraZonesPayload:
    if not zones_path.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file cấu hình vùng: {zones_path}")
    cfg = yaml.safe_load(zones_path.read_text(encoding="utf-8")) or {}
    return CameraZonesPayload(**cfg)


@router.post("/zones", response_model=CameraZonesPayload, summary="Cập nhật tọa độ LineZone, PolygonZone & Homography vào camera_zones.yaml")
def api_update_zones(
    payload: CameraZonesPayload,
    request: Request,
    zones_path: Path = Depends(get_zones_path),
) -> CameraZonesPayload:
    zones_path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.model_dump()
    zones_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # Nếu đang có live pipeline chạy nền (T3.7/T3.8), thông báo reload vùng ngay lập tức
    manager = getattr(request.app.state, "stream_manager", None)
    if manager is not None and hasattr(manager, "reload_zones"):
        manager.reload_zones()

    return payload


@router.get("/stats", response_model=StatsResponse, summary="Lấy thống kê KPI, biểu đồ theo giờ & tỷ lệ loại vi phạm")
def api_get_stats(
    camera_id: str | None = Query(None, description="Lọc thống kê theo mã camera"),
    db: Session = Depends(get_db),
) -> StatsResponse:
    stats = get_violation_stats(db, camera_id=camera_id)
    return StatsResponse(**stats)
