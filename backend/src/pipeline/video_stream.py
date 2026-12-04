"""Đọc luồng video RTSP / Webcam / File đa luồng theo mô hình Producer-Consumer (Sprint 3 — T3.3 & T3.4).

Tính năng cốt lõi:
  - Luồng riêng (`Producer Thread`) đọc khung hình liên tục và đẩy vào `Queue(maxsize=2)`.
  - Chủ động **Drop Frame** cũ nhất khi hàng đợi đầy, triệt tiêu độ trễ tích tụ (giữ latency < 200ms).
  - Cơ chế **Auto-Reconnect** (mặc định thử lại mỗi 5 giây) giúp tiến trình Python không bị crash khi
    rớt mạng RTSP hoặc rút camera, tự hồi phục ngay khi tín hiệu trở lại.
  - Tùy chọn **Privacy Blur** (Gaussian Blur) làm mờ vùng đầu/khuôn mặt theo thời gian thực.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import supervision as sv


@dataclass
class FramePacket:
    """Gói khung hình kèm dấu thời gian (monotonic) để đo chính xác độ trễ hàng đợi (queue latency)."""

    frame: np.ndarray
    captured_at: float
    frame_index: int


class VideoStreamReader:
    """Bộ đọc luồng video đa luồng (Producer-Consumer + Drop Frame + Auto-Reconnect RTSP)."""

    def __init__(
        self,
        source: str | int,
        queue_size: int = 2,
        resize_width: int | None = 1280,
        loop_file: bool = True,
        reconnect_interval: float = 5.0,
        max_reconnect_attempts: int | None = None,
        pace_file_fps: bool = True,
        capture_factory: Callable[[str | int], cv2.VideoCapture] | None = None,
    ) -> None:
        self.source: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_file_source: bool = isinstance(self.source, str) and Path(self.source).is_file()
        self.queue_size = max(1, int(queue_size))
        self.resize_width = resize_width
        self.loop_file = bool(loop_file)
        self.reconnect_interval = max(0.05, float(reconnect_interval))
        self.max_reconnect_attempts = max_reconnect_attempts
        self.pace_file_fps = bool(pace_file_fps)
        self._capture_factory = capture_factory or cv2.VideoCapture

        self._queue: queue.Queue[FramePacket] = queue.Queue(maxsize=self.queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Trạng thái thời gian thực (an toàn đọc từ FastAPI / WebSocket)
        self.status: str = "STOPPED"  # "CONNECTING" | "LIVE" | "RECONNECTING" | "STOPPED"
        self.source_fps: float = 25.0
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.frames_read: int = 0
        self.dropped_frames: int = 0
        self.reconnect_attempts: int = 0
        self.last_queue_latency_ms: float = 0.0

    def start(self) -> "VideoStreamReader":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self.status = "CONNECTING"
        self._thread = threading.Thread(target=self._producer_loop, name="VideoStreamProducer", daemon=True)
        self._thread.start()
        return self

    def stop(self, join_timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        self._drain_queue()
        self.status = "STOPPED"

    def __enter__(self) -> "VideoStreamReader":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _interruptible_sleep(self, seconds: float) -> None:
        end_t = time.monotonic() + seconds
        while not self._stop_event.is_set() and time.monotonic() < end_t:
            time.sleep(min(0.05, max(0.0, end_t - time.monotonic())))

    def _enqueue_latest(self, packet: FramePacket) -> None:
        """Đẩy frame mới nhất vào Queue(maxsize=2); nếu đầy thì chủ động vứt bỏ frame cũ nhất (Drop Frame)."""
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped_frames += 1
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            self.dropped_frames += 1

    def _producer_loop(self) -> None:
        cap = None
        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    self.status = "RECONNECTING" if self.reconnect_attempts > 0 else "CONNECTING"
                    cap = self._capture_factory(self.source)
                    if cap is None or not cap.isOpened():
                        self.reconnect_attempts += 1
                        if self.max_reconnect_attempts is not None and self.reconnect_attempts > self.max_reconnect_attempts:
                            break
                        self.status = "RECONNECTING"
                        self._interruptible_sleep(self.reconnect_interval)
                        continue

                    # Mở thành công nguồn video
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    self.source_fps = float(fps) if fps and 1.0 <= fps <= 120.0 else 25.0
                    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if self.resize_width and orig_w > self.resize_width:
                        self.frame_width = int(self.resize_width)
                        self.frame_height = int(round(orig_h * (self.frame_width / orig_w)))
                    else:
                        self.frame_width, self.frame_height = orig_w, orig_h
                    self.status = "LIVE"

                t_read = time.perf_counter()
                ok, frame = cap.read()

                if not ok or frame is None:
                    # Nếu là file video local và bật loop -> tua về đầu mượt mà
                    if self.is_file_source and self.loop_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok2, frame2 = cap.read()
                        if ok2 and frame2 is not None:
                            frame = frame2
                        else:
                            cap.release()
                            cap = None
                            self.reconnect_attempts += 1
                            self.status = "RECONNECTING"
                            self._interruptible_sleep(self.reconnect_interval)
                            continue
                    elif self.is_file_source and not self.loop_file:
                        break
                    else:
                        # Luồng RTSP / Camera bị đứt -> giải phóng và Auto-Reconnect sau reconnect_interval giây
                        cap.release()
                        cap = None
                        self.reconnect_attempts += 1
                        if self.max_reconnect_attempts is not None and self.reconnect_attempts > self.max_reconnect_attempts:
                            break
                        self.status = "RECONNECTING"
                        self._interruptible_sleep(self.reconnect_interval)
                        continue

                if self.resize_width and frame.shape[1] > self.resize_width:
                    new_h = int(round(frame.shape[0] * (self.resize_width / frame.shape[1])))
                    frame = cv2.resize(frame, (self.resize_width, new_h), interpolation=cv2.INTER_AREA)

                self.frames_read += 1
                self._enqueue_latest(
                    FramePacket(
                        frame=frame,
                        captured_at=time.monotonic(),
                        frame_index=self.frames_read,
                    )
                )

                # Nhịp đọc chuẩn FPS khi phát lại file local để mô phỏng luồng CCTV thực
                if self.is_file_source and self.pace_file_fps:
                    frame_period = 1.0 / self.source_fps
                    spent = time.perf_counter() - t_read
                    if spent < frame_period:
                        self._interruptible_sleep(frame_period - spent)
        finally:
            if cap is not None:
                cap.release()
            self.status = "STOPPED"

    def read(self, timeout: float = 1.0) -> tuple[bool, np.ndarray | None]:
        """Lấy khung hình mới nhất từ hàng đợi và cập nhật `last_queue_latency_ms`."""
        try:
            packet = self._queue.get(timeout=timeout)
            self.last_queue_latency_ms = round((time.monotonic() - packet.captured_at) * 1000.0, 2)
            return True, packet.frame
        except queue.Empty:
            return False, None

    def get_stats(self) -> dict:
        return {
            "source": str(self.source),
            "status": self.status,
            "source_fps": round(self.source_fps, 1),
            "resolution": f"{self.frame_width}x{self.frame_height}",
            "frames_read": self.frames_read,
            "dropped_frames": self.dropped_frames,
            "reconnect_attempts": self.reconnect_attempts,
            "queue_size": self._queue.qsize(),
            "queue_latency_ms": self.last_queue_latency_ms,
        }


_FACE_CASCADE: cv2.CascadeClassifier | None = None


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if xml_path.is_file():
            _FACE_CASCADE = cv2.CascadeClassifier(str(xml_path))
    return _FACE_CASCADE


def apply_privacy_blur(
    frame: np.ndarray,
    detections: sv.Detections | None = None,
    class_names: dict[int, str] | None = None,
    enabled: bool = True,
    kernel_size: int = 31,
) -> np.ndarray:
    """Làm mờ khuôn mặt/vùng đầu (Privacy Blur — T3.4) bảo vệ quyền riêng tư theo thời gian thực.

    - Ưu tiên làm mờ trực tiếp dựa trên tọa độ detection (`Person` lấy 35% phần đầu trên, `Helmet`/`Non-Helmet`
      lấy vùng khuôn mặt bên dưới) giúp tốn < 0.5 ms/frame.
    - Nếu không truyền `detections`, tự fallback sang OpenCV Haar Cascade.
    """
    if not enabled or frame is None or frame.size == 0:
        return frame

    out = frame.copy()
    h, w = out.shape[:2]
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    k = max(3, k)

    rois: list[tuple[int, int, int, int]] = []

    if detections is not None and len(detections) > 0:
        for idx in range(len(detections)):
            cid = int(detections.class_id[idx]) if detections.class_id is not None else -1
            cname = (class_names.get(cid, "") if class_names else "").strip().lower()
            x1, y1, x2, y2 = map(int, detections.xyxy[idx])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            if cname in ("person",):
                # 35% phần đầu trên của bounding box người
                head_y2 = min(y2, y1 + max(12, int((y2 - y1) * 0.35)))
                rois.append((x1, y1, x2, head_y2))
            elif cname in ("non-helmet", "no-hardhat", "helmet", "hardhat", "face"):
                rois.append((x1, y1, x2, y2))
    else:
        cascade = _get_face_cascade()
        if cascade is not None:
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
            for (fx, fy, fw, fh) in faces:
                rois.append((int(fx), int(fy), int(fx + fw), int(fy + fh)))

    for (rx1, ry1, rx2, ry2) in rois:
        roi = out[ry1:ry2, rx1:rx2]
        if roi.size > 0:
            out[ry1:ry2, rx1:rx2] = cv2.GaussianBlur(roi, (k, k), 0)

    return out
