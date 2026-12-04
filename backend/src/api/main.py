"""Điểm khởi tạo ứng dụng FastAPI (Sprint 3 — T3.6, T3.7 & T3.8).

Chạy server phát triển (từ thư mục gốc cv-realtime-monitoring/):
    uvicorn backend.src.api.main:app --host 0.0.0.0 --port 8000 --reload
Swagger UI: http://localhost:8000/docs
WebSocket : ws://localhost:8000/ws/stream
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.src.api.routes import router as rest_router
from backend.src.api.websocket import LiveStreamManager, router as ws_router
from backend.src.database.models import init_db

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def create_app(
    database_url: str | None = None,
    zones_config_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
    snapshots_dir: str | Path | None = None,
) -> FastAPI:
    """Factory khởi tạo FastAPI app (dễ dàng test độc lập với DB/config tạm)."""
    zones_path = Path(zones_config_path) if zones_config_path else (PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml")
    model_path = Path(model_config_path) if model_config_path else (PROJECT_ROOT / "backend" / "configs" / "model_config.yaml")
    snap_dir = Path(snapshots_dir) if snapshots_dir else (PROJECT_ROOT / "data" / "violation_snapshots")
    snap_dir.mkdir(parents=True, exist_ok=True)

    engine, session_factory = init_db(database_url)
    stream_manager = LiveStreamManager(
        project_root=PROJECT_ROOT,
        session_factory=session_factory,
        zones_config_path=zones_path,
        model_config_path=model_path,
        snapshots_dir=snap_dir,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        yield
        stream_manager.stop()
        engine.dispose()

    application = FastAPI(
        title="Real-Time CV Monitoring System API",
        description="REST API & WebSocket Backend cho Hệ thống Giám sát Giao thông & An toàn Lao động Thời gian thực.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.zones_config_path = zones_path
    application.state.model_config_path = model_path
    application.state.snapshots_dir = snap_dir
    application.state.stream_manager = stream_manager

    application.include_router(rest_router)
    application.include_router(ws_router)
    application.mount("/snapshots", StaticFiles(directory=str(snap_dir)), name="snapshots")
    return application


app = create_app()
