"""Logic không gian: Đếm vượt vạch LineZone (IN/OUT), lưu/đọc tọa độ YAML và vẽ HUD Control Room.

(Sẽ được mở rộng thêm PolygonZone, kiểm tra PPE, Debouncing & Cooldown ở Sprint 2 - T2.7/T2.8.)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import supervision as sv
import yaml


@dataclass
class FrameAnalytics:
    """Kết quả phân tích không gian trên 1 khung hình."""

    in_count: int
    out_count: int
    crossed_in_now: int
    crossed_out_now: int
    tracked_count: int

    @property
    def total_crossed(self) -> int:
        return self.in_count + self.out_count


class SpatialAnalyzer:
    """Quản lý vùng đếm vượt vạch `sv.LineZone` theo tọa độ chuẩn hóa (0.0..1.0) từ `camera_zones.yaml`."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        line_start_norm: Sequence[float] = (0.1, 0.65),
        line_end_norm: Sequence[float] = (0.9, 0.65),
        minimum_crossing_threshold: int = 1,
    ) -> None:
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.line_start_norm = (float(line_start_norm[0]), float(line_start_norm[1]))
        self.line_end_norm = (float(line_end_norm[0]), float(line_end_norm[1]))
        self.minimum_crossing_threshold = int(minimum_crossing_threshold)

        start_pt = sv.Point(
            x=int(round(self.line_start_norm[0] * self.frame_width)),
            y=int(round(self.line_start_norm[1] * self.frame_height)),
        )
        end_pt = sv.Point(
            x=int(round(self.line_end_norm[0] * self.frame_width)),
            y=int(round(self.line_end_norm[1] * self.frame_height)),
        )

        # Dùng điểm chân giữa (BOTTOM_CENTER) để phương tiện/người chỉ kích hoạt đúng 1 lần khi chạm vạch
        self.line_zone = sv.LineZone(
            start=start_pt,
            end=end_pt,
            triggering_anchors=[sv.Position.BOTTOM_CENTER],
            minimum_crossing_threshold=self.minimum_crossing_threshold,
        )

        # Quy chuẩn UI/UX §7.4: Vạch đếm màu Cyan #06B6D4
        self.line_annotator = sv.LineZoneAnnotator(
            thickness=3,
            color=sv.Color.from_hex("#06B6D4"),
            text_thickness=2,
            text_color=sv.Color.from_hex("#0B1120"),
            text_scale=0.6,
            text_padding=8,
            custom_in_text="IN",
            custom_out_text="OUT",
        )

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        frame_width: int,
        frame_height: int,
    ) -> "SpatialAnalyzer":
        """Khởi tạo SpatialAnalyzer từ file `camera_zones.yaml`."""
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        lz = cfg.get("line_zone", {})
        return cls(
            frame_width=frame_width,
            frame_height=frame_height,
            line_start_norm=lz.get("start", [0.1, 0.65]),
            line_end_norm=lz.get("end", [0.9, 0.65]),
        )

    @staticmethod
    def save_line_zone_to_config(
        config_path: str | Path,
        line_start_norm: Sequence[float],
        line_end_norm: Sequence[float],
    ) -> None:
        """Lưu tọa độ chuẩn hóa (0.0..1.0) của LineZone vào `camera_zones.yaml`."""
        path = Path(config_path)
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        cfg.setdefault("line_zone", {})
        cfg["line_zone"]["start"] = [round(float(line_start_norm[0]), 4), round(float(line_start_norm[1]), 4)]
        cfg["line_zone"]["end"] = [round(float(line_end_norm[0]), 4), round(float(line_end_norm[1]), 4)]
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def update(self, detections: sv.Detections) -> FrameAnalytics:
        """Cập nhật bộ đếm vượt vạch với `sv.Detections` đã gắn `tracker_id`."""
        crossed_in_now = 0
        crossed_out_now = 0
        if detections is not None and len(detections) > 0 and detections.tracker_id is not None:
            crossed_in_mask, crossed_out_mask = self.line_zone.trigger(detections=detections)
            crossed_in_now = int(np.sum(crossed_in_mask))
            crossed_out_now = int(np.sum(crossed_out_mask))

        return FrameAnalytics(
            in_count=int(self.line_zone.in_count),
            out_count=int(self.line_zone.out_count),
            crossed_in_now=crossed_in_now,
            crossed_out_now=crossed_out_now,
            tracked_count=len(detections) if detections is not None else 0,
        )

    def annotate(
        self,
        frame: np.ndarray,
        analytics: FrameAnalytics | None = None,
        fps: float | None = None,
        show_line: bool = True,
        show_hud: bool = True,
    ) -> np.ndarray:
        """Vẽ vạch Cyan `LineZone` và thanh HUD góc trên-trái chuẩn Dark Control Room."""
        annotated = frame.copy()

        if show_line:
            annotated = self.line_annotator.annotate(frame=annotated, line_counter=self.line_zone)

        if show_hud:
            in_cnt = analytics.in_count if analytics else int(self.line_zone.in_count)
            out_cnt = analytics.out_count if analytics else int(self.line_zone.out_count)
            trk_cnt = analytics.tracked_count if analytics else 0
            fps_str = f"{fps:5.1f}" if fps is not None else "  -- "
            hud_text = f"FPS: {fps_str} | TRACKED: {trk_cnt:02d} | IN: {in_cnt:03d} | OUT: {out_cnt:03d}"

            # Nền bán trong suốt rgba(15, 23, 42, 0.78) theo quy chuẩn §7.4
            (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
            x1, y1, x2, y2 = 16, 16, 16 + tw + 24, 16 + th + 20
            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (42, 23, 15), -1)  # BGR của #0F172A
            cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (212, 182, 6), 1)  # Viền Cyan #06B6D4 (BGR)
            cv2.putText(
                annotated,
                hud_text,
                (x1 + 12, y2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (252, 250, 248),  # #F8FAFC
                2,
                cv2.LINE_AA,
            )

        return annotated
