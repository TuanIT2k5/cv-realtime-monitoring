"""WebSocket Streaming (JPEG 75–80% + JSON metadata) & API chỉnh nóng tham số AI (Sprint 3 — T3.7 & T3.8).

Thiết kế chống rò rỉ bộ nhớ (Zero Memory Leak):
  - Luồng xử lý nền duy nhất chỉ giữ đúng 1 khung hình JPEG mới nhất (`latest_frame_b64`) và 1 gói metadata
    mới nhất + hàng đợi cố định `deque(maxlen=20)` cho cảnh báo gần nhất.
  - Nhiều client WebSocket có thể kết nối/ngắt kết nối tự do mà không nhân bản suy luận GPU hay phình RAM.
"""

from __future__ import annotations

import asyncio
import base64
import threading
import time
from collections import deque
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend.src.core.analyzer import SpatialAnalyzer
from backend.src.core.detector import ObjectDetector
from backend.src.core.perspective import SpeedEstimator
from backend.src.core.tracker import ObjectTracker
from backend.src.database.crud import ViolationBackgroundWorker
from backend.src.pipeline.video_stream import VideoStreamReader, apply_privacy_blur

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
WEIGHT_EXTS = {".pt", ".onnx", ".engine"}

router = APIRouter(tags=["Live Stream & Hot Settings"])


# ---------------------------------------------------------------------------
# Pydantic Schemas (T3.8 Hot-Control API)
# ---------------------------------------------------------------------------

class HotSettingsPatch(BaseModel):
    conf_threshold: float | None = Field(None, ge=0.05, le=0.95)
    iou_threshold: float | None = Field(None, ge=0.05, le=0.95)
    debounce_frames: int | None = Field(None, ge=1, le=300)
    cooldown_seconds: float | None = Field(None, ge=0.0, le=600.0)
    speed_limit_kmh: float | None = Field(None, ge=5.0, le=300.0)
    privacy_blur: bool | None = None
    show_boxes: bool | None = None
    show_labels: bool | None = None
    show_traces: bool | None = None
    show_line: bool | None = None
    show_polygon: bool | None = None
    show_speed: bool | None = None
    jpeg_quality: int | None = Field(None, ge=50, le=95)
    paused: bool | None = None
    weights_path: str | None = None
    profile: Literal["ppe", "traffic"] | None = None


class StartStreamRequest(BaseModel):
    source: str = Field(..., description="Tên file trong data/raw_videos/, đường dẫn tuyệt đối, RTSP URL hoặc '0' (webcam)")
    profile: Literal["ppe", "traffic"] = "ppe"


class DemoStreamRequest(BaseModel):
    profile: Literal["ppe", "traffic"] = "ppe"


# ---------------------------------------------------------------------------
# LiveStreamManager (Thread-safe, Zero Memory Leak)
# ---------------------------------------------------------------------------

class LiveStreamManager:
    """Quản lý vòng đời đường ống AI thời gian thực, phục vụ WebSocket & chỉnh nóng tham số không restart."""

    def __init__(
        self,
        project_root: Path,
        session_factory,
        zones_config_path: Path,
        model_config_path: Path,
        snapshots_dir: Path,
    ) -> None:
        self.project_root = project_root
        self.session_factory = session_factory
        self.zones_config_path = zones_config_path
        self.model_config_path = model_config_path
        self.snapshots_dir = snapshots_dir

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._stream: VideoStreamReader | None = None
        self._db_worker: ViolationBackgroundWorker | None = None
        self.detector: ObjectDetector | None = None
        self.tracker: ObjectTracker | None = None
        self.analyzer: SpatialAnalyzer | None = None
        self.speed_estimator: SpeedEstimator | None = None

        # Cấu hình chỉnh nóng (T3.8)
        self.profile: str = "ppe"
        self.source: str | None = None
        self.conf_threshold: float = 0.30
        self.iou_threshold: float = 0.45
        self.debounce_frames: int = 15
        self.cooldown_seconds: float = 30.0
        self.speed_limit_kmh: float = 60.0
        self.privacy_blur: bool = False
        self.show_boxes: bool = True
        self.show_labels: bool = True
        self.show_traces: bool = True
        self.show_line: bool = True
        self.show_polygon: bool = True
        self.show_speed: bool = True
        self.jpeg_quality: int = 78
        self.paused: bool = False

        # Bộ đệm duy nhất cho khung hình mới nhất (triệt tiêu memory leak)
        self._latest_jpeg_bytes: bytes | None = None
        self._latest_frame_b64: str | None = None
        self._latest_frame_seq: int = 0
        self._latest_meta: dict = {
            "status": "IDLE",
            "source": None,
            "profile": self.profile,
            "fps": 0.0,
            "inference_ms": 0.0,
            "queue_latency_ms": 0.0,
            "tracked_count": 0,
            "in_count": 0,
            "out_count": 0,
            "intrusion_count": 0,
            "frame_index": 0,
            "latest_alerts": [],
        }
        self._recent_alerts: deque[dict] = deque(maxlen=20)
        self._needs_zone_reload: bool = False

    def _resolve_source(self, source: str) -> str:
        s = source.strip()
        if s.isdigit() or s.lower().startswith(("rtsp://", "http://", "https://")):
            return s
        p = Path(s)
        if p.is_file():
            return str(p.resolve())
        candidate = self.project_root / "data" / "raw_videos" / s
        if candidate.is_file():
            return str(candidate.resolve())
        raise FileNotFoundError(f"Không tìm thấy nguồn video: {source}")

    def _ensure_detector(self, profile: str) -> None:
        if self.detector is None or self.detector.profile_name != profile:
            self.detector = ObjectDetector.from_config(self.model_config_path, profile=profile)
            self.conf_threshold = self.detector.conf_threshold
            self.iou_threshold = self.detector.iou_threshold
            self.detector.warmup(iterations=2)

    def start_stream(self, source: str, profile: str = "ppe") -> dict:
        resolved = self._resolve_source(source)
        self.stop()

        self.profile = profile
        self.source = resolved
        self.paused = False
        self._ensure_detector(profile)
        self.tracker = ObjectTracker.from_config(self.model_config_path)

        self._db_worker = ViolationBackgroundWorker(
            session_factory=self.session_factory,
            snapshots_dir=self.snapshots_dir,
        ).start()

        self._stream = VideoStreamReader(
            source=resolved,
            queue_size=2,
            resize_width=1280,
            loop_file=True,
            reconnect_interval=5.0,
            pace_file_fps=True,
        ).start()

        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._processing_loop, name="LiveAIPipeline", daemon=True)
        self._worker_thread.start()

        return self.get_settings()

    def start_demo(self, profile: str = "ppe") -> dict:
        raw_dir = self.project_root / "data" / "raw_videos"
        preferred = (
            ["ppe_site_1.mp4", "ppe_site_2.mp4", "ppe_hardhat_site.mp4"]
            if profile == "ppe"
            else ["traffic_highway_day.mp4", "traffic_angle_2.mp4"]
        )
        for name in preferred:
            if (raw_dir / name).is_file():
                return self.start_stream(name, profile=profile)
        # Fallback chọn video đầu tiên có sẵn
        any_vid = next((p.name for p in sorted(raw_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS), None)
        if not any_vid:
            raise FileNotFoundError("Không có video demo mẫu nào trong data/raw_videos/")
        return self.start_stream(any_vid, profile=profile)

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None

        if self._stream is not None:
            self._stream.stop()
            self._stream = None

        if self._db_worker is not None:
            self._db_worker.stop(flush=True)
            self._db_worker = None

        with self._lock:
            self._latest_meta["status"] = "IDLE"
            self._latest_meta["fps"] = 0.0

    def reload_zones(self) -> None:
        self._needs_zone_reload = True

    def update_settings(self, patch: HotSettingsPatch) -> dict:
        """Cập nhật nóng tham số AI & Overlay ngay lập tức không cần restart server (T3.8)."""
        data = patch.model_dump(exclude_none=True)

        if "profile" in data and data["profile"] != self.profile:
            self.profile = data["profile"]
            if self.detector is not None:
                self.detector = ObjectDetector.from_config(self.model_config_path, profile=self.profile)
                self.conf_threshold = self.detector.conf_threshold
                self.iou_threshold = self.detector.iou_threshold

        if "weights_path" in data:
            w = Path(data["weights_path"])
            if not w.is_file():
                cand = self.project_root / "weights" / w.name
                if cand.is_file():
                    w = cand
                else:
                    raise FileNotFoundError(f"Không tìm thấy file trọng số: {data['weights_path']}")
            if self.detector is None:
                self.detector = ObjectDetector(weights_path=w)
            else:
                self.detector.switch_weights(w)

        if "conf_threshold" in data:
            self.conf_threshold = float(data["conf_threshold"])
            if self.detector is not None:
                self.detector.update_params(conf_threshold=self.conf_threshold)

        if "iou_threshold" in data:
            self.iou_threshold = float(data["iou_threshold"])
            if self.detector is not None:
                self.detector.update_params(iou_threshold=self.iou_threshold)

        if "debounce_frames" in data:
            self.debounce_frames = int(data["debounce_frames"])
        if "cooldown_seconds" in data:
            self.cooldown_seconds = float(data["cooldown_seconds"])
        if "speed_limit_kmh" in data:
            self.speed_limit_kmh = float(data["speed_limit_kmh"])

        if self.analyzer is not None:
            self.analyzer.update_alert_params(
                debounce_frames=self.debounce_frames,
                cooldown_seconds=self.cooldown_seconds,
                speed_limit_kmh=self.speed_limit_kmh,
            )
        if self.speed_estimator is not None:
            self.speed_estimator.speed_limit_kmh = self.speed_limit_kmh

        for attr in ("privacy_blur", "show_boxes", "show_labels", "show_traces", "show_line", "show_polygon", "show_speed", "jpeg_quality", "paused"):
            if attr in data:
                setattr(self, attr, data[attr])

        return self.get_settings()

    def get_settings(self) -> dict:
        with self._lock:
            status = self._latest_meta.get("status", "IDLE")
        return {
            "status": status,
            "source": Path(self.source).name if self.source and Path(self.source).is_file() else self.source,
            "profile": self.profile,
            "weights_path": Path(self.detector.weights_path).name if self.detector else None,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "debounce_frames": self.debounce_frames,
            "cooldown_seconds": self.cooldown_seconds,
            "speed_limit_kmh": self.speed_limit_kmh,
            "privacy_blur": self.privacy_blur,
            "show_boxes": self.show_boxes,
            "show_labels": self.show_labels,
            "show_traces": self.show_traces,
            "show_line": self.show_line,
            "show_polygon": self.show_polygon,
            "show_speed": self.show_speed,
            "jpeg_quality": self.jpeg_quality,
            "paused": self.paused,
        }

    def get_latest_packet(self) -> tuple[int, str | None, dict]:
        with self._lock:
            return self._latest_frame_seq, self._latest_frame_b64, dict(self._latest_meta)

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg_bytes

    def _init_spatial_modules(self, width: int, height: int, fps: float) -> None:
        self.analyzer = SpatialAnalyzer.from_config(
            self.zones_config_path,
            frame_width=width,
            frame_height=height,
            model_config_path=self.model_config_path,
        )
        self.analyzer.save_snapshots = False  # Lưu ảnh do ViolationBackgroundWorker đảm nhiệm (non-blocking!)
        self.analyzer.update_alert_params(
            debounce_frames=self.debounce_frames,
            cooldown_seconds=self.cooldown_seconds,
            speed_limit_kmh=self.speed_limit_kmh,
        )
        self.speed_estimator = SpeedEstimator.from_config(
            self.zones_config_path,
            frame_width=width,
            frame_height=height,
            fps=fps,
        )
        self.speed_estimator.speed_limit_kmh = self.speed_limit_kmh
        self._needs_zone_reload = False

    def _processing_loop(self) -> None:
        fps_ema = 0.0
        frame_idx = 0

        while not self._stop_event.is_set() and self._stream is not None:
            if self.paused:
                time.sleep(0.05)
                continue

            ok, frame = self._stream.read(timeout=0.5)
            if not ok or frame is None:
                with self._lock:
                    self._latest_meta["status"] = self._stream.status if self._stream else "IDLE"
                continue

            h, w = frame.shape[:2]
            if self.analyzer is None or self.analyzer.frame_width != w or self.analyzer.frame_height != h or self._needs_zone_reload:
                self._init_spatial_modules(w, h, self._stream.source_fps)

            t0 = time.perf_counter()
            assert self.detector is not None and self.tracker is not None and self.analyzer is not None and self.speed_estimator is not None

            detections = self.detector.detect(frame)
            tracked = self.tracker.update(detections, frame=frame)
            speeds = self.speed_estimator.update(tracked, frame_idx=frame_idx) if self.profile == "traffic" else {}
            analytics = self.analyzer.update(
                tracked,
                class_names=self.detector.class_names,
                speeds=speeds,
                frame=None,
            )

            # Đẩy các vi phạm đã xác nhận sang Background Worker (không chặn FPS)
            for ev in analytics.confirmed_events:
                if self._db_worker is not None:
                    self._db_worker.enqueue(ev, frame=frame)
                self._recent_alerts.appendleft({
                    "event_id": ev.event_id,
                    "timestamp": ev.timestamp,
                    "camera_id": ev.camera_id,
                    "tracker_id": ev.tracker_id,
                    "violation_type": ev.violation_type,
                    "severity": ev.severity,
                    "label": ev.label,
                    "confidence": ev.confidence,
                })

            # Vẽ Privacy Blur + HUD Overlay
            vis = apply_privacy_blur(frame, detections=tracked, class_names=self.detector.class_names, enabled=self.privacy_blur)
            vis = self.tracker.annotate(
                vis,
                tracked,
                class_names=self.detector.class_names,
                show_boxes=self.show_boxes,
                show_labels=self.show_labels,
                show_traces=self.show_traces,
                label_style_fn=self.detector.get_label_style,
            )
            if self.show_speed and speeds:
                vis = self.speed_estimator.annotate(vis, tracked, speeds=speeds)

            inst_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)
            vis = self.analyzer.annotate(
                vis,
                analytics=analytics,
                fps=fps_ema,
                show_line=self.show_line,
                show_polygon=self.show_polygon,
                show_hud=True,
            )

            # Nén JPEG chất lượng 75–80% đẩy qua WebSocket
            ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.jpeg_quality)])
            if ok_enc:
                jpeg_bytes = buf.tobytes()
                b64_str = base64.b64encode(jpeg_bytes).decode("ascii")
                frame_idx += 1
                with self._lock:
                    self._latest_jpeg_bytes = jpeg_bytes
                    self._latest_frame_b64 = b64_str
                    self._latest_frame_seq = frame_idx
                    self._latest_meta = {
                        "status": self._stream.status if self._stream else "LIVE",
                        "source": Path(self.source).name if self.source and Path(self.source).is_file() else self.source,
                        "profile": self.profile,
                        "fps": round(fps_ema, 1),
                        "inference_ms": round(self.detector.last_inference_ms, 2),
                        "queue_latency_ms": self._stream.last_queue_latency_ms if self._stream else 0.0,
                        "tracked_count": analytics.tracked_count,
                        "in_count": analytics.in_count,
                        "out_count": analytics.out_count,
                        "intrusion_count": analytics.intrusion_count,
                        "frame_index": frame_idx,
                        "latest_alerts": list(self._recent_alerts)[:10],
                    }


# ---------------------------------------------------------------------------
# REST & WebSocket Endpoints (T3.7 & T3.8)
# ---------------------------------------------------------------------------

def _get_manager(request: Request) -> LiveStreamManager:
    mgr = getattr(request.app.state, "stream_manager", None)
    if mgr is None:
        raise HTTPException(status_code=503, detail="LiveStreamManager chưa được khởi tạo")
    return mgr


@router.get("/videos", summary="Liệt kê danh sách video mẫu & trọng số hiện có")
def api_list_assets(request: Request) -> dict:
    mgr = _get_manager(request)
    raw_dir = mgr.project_root / "data" / "raw_videos"
    weights_dir = mgr.project_root / "weights"
    videos = sorted(p.name for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS) if raw_dir.is_dir() else []
    weights = sorted(p.name for p in weights_dir.iterdir() if p.is_file() and p.suffix.lower() in WEIGHT_EXTS) if weights_dir.is_dir() else []
    return {"videos": videos, "weights": weights}


@router.get("/settings", summary="Lấy tham số AI & Overlay đang áp dụng trên luồng live")
def api_get_settings(request: Request) -> dict:
    return _get_manager(request).get_settings()


@router.patch("/settings", summary="Chỉnh nóng tham số AI (Confidence, Debouncing, Overlay, Privacy Blur) không cần restart")
def api_patch_settings(payload: HotSettingsPatch, request: Request) -> dict:
    try:
        return _get_manager(request).update_settings(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/stream/start", summary="Khởi chạy hoặc chuyển nguồn video/RTSP trên luồng live")
def api_start_stream(payload: StartStreamRequest, request: Request) -> dict:
    try:
        return _get_manager(request).start_stream(source=payload.source, profile=payload.profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/stream/demo", summary="Chạy ngay Video Demo mẫu 1-click (PPE hoặc Giao thông)")
def api_start_demo(payload: DemoStreamRequest, request: Request) -> dict:
    try:
        return _get_manager(request).start_demo(profile=payload.profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/stream/stop", summary="Dừng luồng video đang chạy")
def api_stop_stream(request: Request) -> dict:
    mgr = _get_manager(request)
    mgr.stop()
    return {"status": "STOPPED"}


@router.get("/stream/snapshot", summary="Lấy 1 khung hình JPEG tĩnh làm nền cho Zone Calibration Studio")
def api_stream_snapshot(request: Request):
    mgr = _get_manager(request)
    jpeg = mgr.get_latest_jpeg()
    if jpeg is None:
        # Nếu chưa bật stream, đọc nhanh frame đầu của 1 video mẫu để vẽ vùng
        raw_dir = mgr.project_root / "data" / "raw_videos"
        sample = next((p for p in sorted(raw_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTS), None) if raw_dir.is_dir() else None
        if sample is None:
            raise HTTPException(status_code=404, detail="Chưa có khung hình nào từ luồng live hoặc video mẫu.")
        cap = cv2.VideoCapture(str(sample))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise HTTPException(status_code=500, detail="Không đọc được khung hình tĩnh.")
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, (1280, int(round(frame.shape[0] * 1280 / frame.shape[1]))))
        _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        jpeg = buf.tobytes()
    return Response(content=jpeg, media_type="image/jpeg")


@router.websocket("/ws/stream")
async def websocket_video_stream(websocket: WebSocket):
    """WebSocket đẩy liên tục khung hình JPEG (base64) + JSON metadata thời gian thực (T3.7)."""
    await websocket.accept()
    mgr: LiveStreamManager = websocket.app.state.stream_manager
    last_sent_seq = -1

    try:
        while True:
            seq, frame_b64, meta = mgr.get_latest_packet()
            if frame_b64 is not None and seq != last_sent_seq:
                await websocket.send_json({"frame_b64": frame_b64, "meta": meta})
                last_sent_seq = seq
            else:
                # Gửi heartbeat trạng thái nếu luồng đang IDLE / RECONNECTING
                if meta.get("status") != "LIVE":
                    await websocket.send_json({"frame_b64": None, "meta": meta})
                    await asyncio.sleep(0.25)
                    continue
            await asyncio.sleep(0.02)
    except WebSocketDisconnect:
        return
    except Exception:
        return
