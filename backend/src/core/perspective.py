"""Tính toán ma trận biến đổi phối cảnh (Homography) và ước lượng vận tốc phương tiện (km/h) — Sprint 2 (T2.6).

Quy đổi tọa độ chân đối tượng (`BOTTOM_CENTER`) từ mặt phẳng ảnh CCTV sang mặt phẳng nhìn từ trên xuống
(Bird's-Eye View, đơn vị mét) bằng `cv2.getPerspectiveTransform` + `cv2.perspectiveTransform`,
sau đó tính vận tốc `v = Δd / Δt` kết hợp bộ lọc Moving Average (5–10 frames) chống nhảy số khi box rung.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import supervision as sv
import yaml


class ViewTransformer:
    """Ánh xạ tọa độ điểm ảnh (pixel) sang tọa độ mặt đất thực tế (mét) qua ma trận Homography."""

    def __init__(
        self,
        source_points_px: Sequence[Sequence[float]],
        target_width_meters: float,
        target_height_meters: float,
    ) -> None:
        src = np.asarray(source_points_px, dtype=np.float32).reshape(4, 2)
        dst = np.array(
            [
                [0.0, 0.0],
                [float(target_width_meters), 0.0],
                [float(target_width_meters), float(target_height_meters)],
                [0.0, float(target_height_meters)],
            ],
            dtype=np.float32,
        )
        self.source_points_px = src
        self.target_width_meters = float(target_width_meters)
        self.target_height_meters = float(target_height_meters)
        self.matrix: np.ndarray = cv2.getPerspectiveTransform(src, dst)

    def transform_points(self, points_px: np.ndarray) -> np.ndarray:
        """Quy đổi mảng điểm `(N, 2)` từ pixel sang `(N, 2)` mét trên mặt phẳng thực tế."""
        pts = np.asarray(points_px, dtype=np.float32)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        reshaped = pts.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(reshaped, self.matrix)
        return transformed.reshape(-1, 2)


class SpeedEstimator:
    """Ước lượng vận tốc phương tiện (km/h) theo `tracker_id` kèm bộ lọc Moving Average (5–10 frames)."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        source_points_norm: Sequence[Sequence[float]],
        target_width_meters: float = 10.0,
        target_height_meters: float = 25.0,
        fps: float = 30.0,
        speed_limit_kmh: float = 60.0,
        position_window: int = 8,
        smoothing_window: int = 7,
        max_valid_speed_kmh: float = 180.0,
        stationary_deadzone_kmh: float = 1.5,
        enabled: bool = True,
    ) -> None:
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.fps = max(float(fps), 1.0)
        self.speed_limit_kmh = float(speed_limit_kmh)
        self.position_window = max(3, int(position_window))
        self.smoothing_window = max(3, int(smoothing_window))
        self.max_valid_speed_kmh = float(max_valid_speed_kmh)
        self.stationary_deadzone_kmh = float(stationary_deadzone_kmh)
        self.enabled = bool(enabled)

        src_px = [
            [float(p[0]) * self.frame_width, float(p[1]) * self.frame_height]
            for p in source_points_norm
        ]
        self.transformer = ViewTransformer(
            source_points_px=src_px,
            target_width_meters=target_width_meters,
            target_height_meters=target_height_meters,
        )

        # Lưu lịch sử tọa độ thực tế (frame_idx, x_m, y_m) và cửa sổ Moving Average vận tốc cho từng ID
        self._pos_history: dict[int, deque[tuple[int, float, float]]] = {}
        self._speed_history: dict[int, deque[float]] = {}
        self._current_speeds: dict[int, float] = {}
        self._last_seen_frame: dict[int, int] = {}
        self._frame_counter: int = 0

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        frame_width: int,
        frame_height: int,
        fps: float = 30.0,
    ) -> "SpeedEstimator":
        """Khởi tạo SpeedEstimator từ file `backend/configs/camera_zones.yaml`."""
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        hg = cfg.get("homography", {})
        return cls(
            frame_width=frame_width,
            frame_height=frame_height,
            source_points_norm=hg.get(
                "source_points",
                [[0.35, 0.45], [0.65, 0.45], [0.90, 0.90], [0.10, 0.90]],
            ),
            target_width_meters=hg.get("target_width_meters", 10.0),
            target_height_meters=hg.get("target_height_meters", 25.0),
            fps=fps,
            speed_limit_kmh=hg.get("speed_limit_kmh", 60.0),
            enabled=hg.get("enabled", True),
        )

    def reset(self) -> None:
        self._pos_history.clear()
        self._speed_history.clear()
        self._current_speeds.clear()
        self._last_seen_frame.clear()
        self._frame_counter = 0

    def update(self, detections: sv.Detections, frame_idx: int | None = None) -> dict[int, float]:
        """Cập nhật vị trí chân đối tượng (`BOTTOM_CENTER`) và trả về `{tracker_id: speed_kmh}` đã làm mượt."""
        self._frame_counter = int(frame_idx) if frame_idx is not None else (self._frame_counter + 1)
        if not self.enabled or detections is None or len(detections) == 0 or detections.tracker_id is None:
            return {}

        # Lấy tọa độ điểm chân giữa (bottom-center) của từng bounding box
        anchors_px = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        anchors_m = self.transformer.transform_points(anchors_px)

        active_speeds: dict[int, float] = {}
        for idx in range(len(detections)):
            tid = int(detections.tracker_id[idx])
            xm, ym = float(anchors_m[idx, 0]), float(anchors_m[idx, 1])

            if tid not in self._pos_history:
                self._pos_history[tid] = deque(maxlen=self.position_window)
                self._speed_history[tid] = deque(maxlen=self.smoothing_window)

            hist = self._pos_history[tid]
            hist.append((self._frame_counter, xm, ym))
            self._last_seen_frame[tid] = self._frame_counter

            if len(hist) >= 2:
                # Tính quãng đường dịch chuyển trên toàn cửa sổ (giảm nhiễu mạnh so với chỉ lấy 1 frame)
                f0, x0, y0 = hist[0]
                f1, x1, y1 = hist[-1]
                dt = (f1 - f0) / self.fps
                if dt > 0:
                    dist_m = float(np.hypot(x1 - x0, y1 - y0))
                    raw_kmh = (dist_m / dt) * 3.6
                    if raw_kmh < self.stationary_deadzone_kmh:
                        raw_kmh = 0.0
                    raw_kmh = float(np.clip(raw_kmh, 0.0, self.max_valid_speed_kmh))
                    self._speed_history[tid].append(raw_kmh)

            if self._speed_history[tid]:
                smoothed = float(np.mean(self._speed_history[tid]))
                self._current_speeds[tid] = round(smoothed, 1)
                active_speeds[tid] = self._current_speeds[tid]

        # Dọn định kỳ các ID đã biến mất > 150 frames để tránh phình RAM khi chạy 24/7
        if self._frame_counter % 100 == 0:
            self._prune_stale_tracks(max_age_frames=150)

        return active_speeds

    def _prune_stale_tracks(self, max_age_frames: int = 150) -> None:
        stale = [tid for tid, last_f in self._last_seen_frame.items() if (self._frame_counter - last_f) > max_age_frames]
        for tid in stale:
            self._pos_history.pop(tid, None)
            self._speed_history.pop(tid, None)
            self._current_speeds.pop(tid, None)
            self._last_seen_frame.pop(tid, None)

    def get_speed(self, tracker_id: int) -> float | None:
        return self._current_speeds.get(int(tracker_id))

    def is_overspeed(self, tracker_id: int) -> bool:
        spd = self._current_speeds.get(int(tracker_id))
        return spd is not None and spd > self.speed_limit_kmh

    def annotate(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        speeds: dict[int, float] | None = None,
        show_homography_zone: bool = False,
    ) -> np.ndarray:
        """Vẽ nhãn tốc độ (`km/h`) ổn định trên từng phương tiện; đổi sang đỏ nếu vượt quá `speed_limit_kmh`."""
        annotated = frame.copy()

        if show_homography_zone:
            poly = self.transformer.source_points_px.astype(np.int32)
            cv2.polylines(annotated, [poly], isClosed=True, color=(11, 158, 245), thickness=2)  # #F59E0B

        if detections is None or len(detections) == 0 or detections.tracker_id is None:
            return annotated

        speed_map = speeds if speeds is not None else self._current_speeds
        for idx in range(len(detections)):
            tid = int(detections.tracker_id[idx])
            spd = speed_map.get(tid)
            if spd is None:
                continue

            x1, y1, x2, y2 = map(int, detections.xyxy[idx])
            over = spd > self.speed_limit_kmh
            text = f"{spd:4.1f} km/h!" if over else f"{spd:4.1f} km/h"
            bg_color = (68, 68, 239) if over else (42, 23, 15)  # Đỏ #EF4444 nếu vượt tốc độ, nền tối #0F172A nếu bình thường
            border_color = (68, 68, 239) if over else (212, 182, 6)  # Cyan #06B6D4

            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            bx1 = x1
            by1 = min(annotated.shape[0] - th - 10, y2 + 4)
            cv2.rectangle(annotated, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), bg_color, -1)
            cv2.rectangle(annotated, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), border_color, 1)
            cv2.putText(
                annotated,
                text,
                (bx1 + 5, by1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (252, 250, 248),
                1 if not over else 2,
                cv2.LINE_AA,
            )

        return annotated
