"""Logic không gian toàn diện (Sprint 2 — T2.7 & T2.8):
  1. Đếm vượt vạch `sv.LineZone` (IN/OUT)
  2. Phát hiện xâm nhập vùng cấm `sv.PolygonZone` (đổi độ mờ α=0.20 -> 0.38 khi có xâm nhập)
  3. Kiểm tra vi phạm đồ bảo hộ PPE (`Non-Helmet`, `NO-Hardhat`, `NO-Safety Vest`, `bare-arms`)
     và phát hiện vượt quá tốc độ (`speed > speed_limit_kmh`)
  4. Bộ lọc chống báo động giả **Debouncing** (vi phạm liên tục >= N frames) + **Cooldown** (30s/ID)
     kèm tự động cắt lưu ảnh bằng chứng (full-frame & crop).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import supervision as sv
import yaml


@dataclass
class ViolationEvent:
    """Sự kiện vi phạm đã được xác nhận sau khi vượt qua bộ lọc Debouncing & Cooldown."""

    event_id: str
    timestamp: str
    camera_id: str
    tracker_id: int
    violation_type: str       # "INTRUSION" | "PPE_NO_HELMET" | "PPE_NO_VEST" | "PPE_BARE_ARMS" | "OVERSPEED"
    severity: str             # "danger" | "warning"
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    speed_kmh: float | None = None
    full_snapshot_path: str | None = None
    crop_snapshot_path: str | None = None


@dataclass
class FrameAnalytics:
    """Kết quả phân tích không gian trên 1 khung hình."""

    in_count: int
    out_count: int
    crossed_in_now: int
    crossed_out_now: int
    tracked_count: int
    intrusion_count: int = 0
    active_violation_ids: set[int] = field(default_factory=set)
    confirmed_events: list[ViolationEvent] = field(default_factory=list)
    suppressed_flickers: int = 0

    @property
    def total_crossed(self) -> int:
        return self.in_count + self.out_count


class ViolationDebouncer:
    """Cơ chế chống báo động giả: yêu cầu vi phạm liên tục >= `debounce_frames` và khóa lặp `cooldown_seconds`."""

    def __init__(
        self,
        debounce_frames: int = 15,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.debounce_frames = max(1, int(debounce_frames))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))

        self._streaks: dict[tuple[int, str], int] = {}
        self._last_fired: dict[tuple[int, str], float] = {}
        self.total_suppressed_flickers: int = 0
        self.total_suppressed_cooldown: int = 0

    def reset(self) -> None:
        self._streaks.clear()
        self._last_fired.clear()
        self.total_suppressed_flickers = 0
        self.total_suppressed_cooldown = 0

    def update(
        self,
        raw_candidates: list[dict],
        now_ts: float | None = None,
    ) -> tuple[list[dict], int]:
        """Lọc danh sách ứng viên vi phạm trong khung hình hiện tại.

        Trả về `(confirmed_candidates, suppressed_flickers_this_frame)`.
        """
        now = time.monotonic() if now_ts is None else float(now_ts)
        active_keys: set[tuple[int, str]] = set()
        confirmed: list[dict] = []

        for cand in raw_candidates:
            key = (int(cand["tracker_id"]), str(cand["violation_type"]))
            active_keys.add(key)
            self._streaks[key] = self._streaks.get(key, 0) + 1

            if self._streaks[key] >= self.debounce_frames:
                last_t = self._last_fired.get(key)
                if last_t is None or (now - last_t) >= self.cooldown_seconds:
                    self._last_fired[key] = now
                    confirmed.append(cand)
                else:
                    self.total_suppressed_cooldown += 1

        # Các cặp (ID, violation_type) không còn vi phạm ở frame này -> reset streak về 0 (loại bỏ nhiễu chớp nhoáng)
        suppressed_now = 0
        for key in list(self._streaks.keys()):
            if key not in active_keys:
                if 0 < self._streaks[key] < self.debounce_frames:
                    suppressed_now += 1
                    self.total_suppressed_flickers += 1
                del self._streaks[key]

        return confirmed, suppressed_now


def save_evidence_snapshots(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    violation_type: str,
    tracker_id: int,
    label: str,
    snapshots_dir: Path,
    pad_ratio: float = 0.15,
) -> tuple[str, str]:
    """Lưu đồng thời ảnh toàn cảnh (full-frame) và ảnh cắt đối tượng (crop) cho 1 sự kiện vi phạm."""
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base_name = f"{ts_slug}_{violation_type.lower()}_id{tracker_id}"
    full_path = snapshots_dir / f"{base_name}_full.jpg"
    crop_path = snapshots_dir / f"{base_name}_crop.jpg"

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1_c, y1_c = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2_c, y2_c = max(x1_c + 1, min(x2, w)), max(y1_c + 1, min(y2, h))

    # 1. Ảnh full-frame có vẽ khung đỏ nổi bật đối tượng vi phạm
    full_vis = frame.copy()
    cv2.rectangle(full_vis, (x1_c, y1_c), (x2_c, y2_c), (68, 68, 239), 3)
    tag = f"VIOLATION: {label} (#{tracker_id})"
    cv2.putText(full_vis, tag, (x1_c, max(20, y1_c - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (68, 68, 239), 2, cv2.LINE_AA)
    cv2.imwrite(str(full_path), full_vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # 2. Ảnh crop mở rộng padding 15% để nhìn rõ bối cảnh
    bw, bh = x2_c - x1_c, y2_c - y1_c
    px, py = int(bw * pad_ratio), int(bh * pad_ratio)
    cx1, cy1 = max(0, x1_c - px), max(0, y1_c - py)
    cx2, cy2 = min(w, x2_c + px), min(h, y2_c + py)
    crop_img = frame[cy1:cy2, cx1:cx2]
    if crop_img.size == 0:
        crop_img = frame
    cv2.imwrite(str(crop_path), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    return full_path.as_posix(), crop_path.as_posix()


PPE_VIOLATION_RULES: dict[str, tuple[str, str]] = {
    "non-helmet": ("PPE_NO_HELMET", "danger"),
    "no-hardhat": ("PPE_NO_HELMET", "danger"),
    "no-safety vest": ("PPE_NO_VEST", "warning"),
    "bare-arms": ("PPE_BARE_ARMS", "warning"),
}


class SpatialAnalyzer:
    """Bộ phân tích không gian & cảnh báo: LineZone + PolygonZone + PPE/Overspeed + Debouncing & Cooldown."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        line_start_norm: Sequence[float] = (0.1, 0.65),
        line_end_norm: Sequence[float] = (0.9, 0.65),
        minimum_crossing_threshold: int = 1,
        polygon_points_norm: Sequence[Sequence[float]] | None = None,
        polygon_enabled: bool = False,
        speed_limit_kmh: float = 60.0,
        debounce_frames: int = 15,
        cooldown_seconds: float = 30.0,
        save_snapshots: bool = False,
        snapshots_dir: str | Path = "data/violation_snapshots",
        camera_id: str = "cam_01",
    ) -> None:
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.camera_id = str(camera_id)
        self.line_start_norm = (float(line_start_norm[0]), float(line_start_norm[1]))
        self.line_end_norm = (float(line_end_norm[0]), float(line_end_norm[1]))
        self.minimum_crossing_threshold = int(minimum_crossing_threshold)
        self.speed_limit_kmh = float(speed_limit_kmh)
        self.save_snapshots = bool(save_snapshots)
        self.snapshots_dir = Path(snapshots_dir)

        # 1. LineZone (vượt vạch IN/OUT)
        start_pt = sv.Point(
            x=int(round(self.line_start_norm[0] * self.frame_width)),
            y=int(round(self.line_start_norm[1] * self.frame_height)),
        )
        end_pt = sv.Point(
            x=int(round(self.line_end_norm[0] * self.frame_width)),
            y=int(round(self.line_end_norm[1] * self.frame_height)),
        )
        self.line_zone = sv.LineZone(
            start=start_pt,
            end=end_pt,
            triggering_anchors=[sv.Position.BOTTOM_CENTER],
            minimum_crossing_threshold=self.minimum_crossing_threshold,
        )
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

        # 2. PolygonZone (xâm nhập vùng cấm)
        self.polygon_enabled = bool(polygon_enabled and polygon_points_norm and len(polygon_points_norm) >= 3)
        self.polygon_px: np.ndarray | None = None
        self.polygon_zone: sv.PolygonZone | None = None
        if polygon_points_norm and len(polygon_points_norm) >= 3:
            self.polygon_px = np.array(
                [
                    [int(round(float(p[0]) * self.frame_width)), int(round(float(p[1]) * self.frame_height))]
                    for p in polygon_points_norm
                ],
                dtype=np.int32,
            )
            self.polygon_zone = sv.PolygonZone(
                polygon=self.polygon_px,
                triggering_anchors=[sv.Position.BOTTOM_CENTER],
            )

        # 3. Bộ lọc Debouncing & Cooldown (T2.8)
        self.debouncer = ViolationDebouncer(
            debounce_frames=debounce_frames,
            cooldown_seconds=cooldown_seconds,
        )
        self._last_intrusion_active: bool = False

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        frame_width: int,
        frame_height: int,
        model_config_path: str | Path | None = None,
    ) -> "SpatialAnalyzer":
        """Khởi tạo SpatialAnalyzer từ `camera_zones.yaml` (và tùy chọn `model_config.yaml` cho Debouncing)."""
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        lz = cfg.get("line_zone", {})
        pz = cfg.get("polygon_zone", {})
        hg = cfg.get("homography", {})

        alert_cfg = {}
        if model_config_path and Path(model_config_path).is_file():
            mcfg = yaml.safe_load(Path(model_config_path).read_text(encoding="utf-8")) or {}
            alert_cfg = mcfg.get("alerting", {})

        return cls(
            frame_width=frame_width,
            frame_height=frame_height,
            line_start_norm=lz.get("start", [0.1, 0.65]),
            line_end_norm=lz.get("end", [0.9, 0.65]),
            polygon_points_norm=pz.get("points"),
            polygon_enabled=pz.get("enabled", False),
            speed_limit_kmh=hg.get("speed_limit_kmh", 60.0),
            debounce_frames=alert_cfg.get("debounce_frames", 15),
            cooldown_seconds=alert_cfg.get("cooldown_seconds", 30.0),
            save_snapshots=alert_cfg.get("save_snapshots", False),
            snapshots_dir=alert_cfg.get("snapshots_dir", "data/violation_snapshots"),
            camera_id=cfg.get("camera_id", "cam_01"),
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

    def update_alert_params(
        self,
        debounce_frames: int | None = None,
        cooldown_seconds: float | None = None,
        speed_limit_kmh: float | None = None,
    ) -> None:
        """Cho phép chỉnh nóng tham số chống báo động giả & giới hạn tốc độ mà không restart."""
        if debounce_frames is not None:
            self.debouncer.debounce_frames = max(1, int(debounce_frames))
        if cooldown_seconds is not None:
            self.debouncer.cooldown_seconds = max(0.0, float(cooldown_seconds))
        if speed_limit_kmh is not None:
            self.speed_limit_kmh = float(speed_limit_kmh)

    def update(
        self,
        detections: sv.Detections,
        class_names: dict[int, str] | None = None,
        speeds: dict[int, float] | None = None,
        frame: np.ndarray | None = None,
        now_ts: float | None = None,
    ) -> FrameAnalytics:
        """Phân tích đồng thời 3 nhóm sự kiện (LineZone, PolygonZone, PPE/Overspeed) qua Debouncing & Cooldown."""
        crossed_in_now = 0
        crossed_out_now = 0
        intrusion_count = 0
        raw_candidates: list[dict] = []
        active_violation_ids: set[int] = set()

        has_tracks = detections is not None and len(detections) > 0 and detections.tracker_id is not None

        if has_tracks:
            # 1. Line Crossing (IN / OUT)
            crossed_in_mask, crossed_out_mask = self.line_zone.trigger(detections=detections)
            crossed_in_now = int(np.sum(crossed_in_mask))
            crossed_out_now = int(np.sum(crossed_out_mask))

            # 2. PolygonZone Intrusion
            in_poly_mask = (
                self.polygon_zone.trigger(detections=detections)
                if (self.polygon_enabled and self.polygon_zone is not None)
                else np.zeros(len(detections), dtype=bool)
            )
            intrusion_count = int(np.sum(in_poly_mask))

            # 3. Kiểm tra từng đối tượng: Intrusion, PPE violation, Overspeed
            for idx in range(len(detections)):
                tid = int(detections.tracker_id[idx])
                cid = int(detections.class_id[idx]) if detections.class_id is not None else -1
                conf = float(detections.confidence[idx]) if detections.confidence is not None else 1.0
                x1, y1, x2, y2 = map(int, detections.xyxy[idx])
                bbox = (x1, y1, x2, y2)
                cname = class_names.get(cid, str(cid)) if class_names else str(cid)
                cname_low = cname.strip().lower()

                # 3a. Xâm nhập vùng cấm
                if bool(in_poly_mask[idx]):
                    active_violation_ids.add(tid)
                    raw_candidates.append({
                        "tracker_id": tid,
                        "violation_type": "INTRUSION",
                        "severity": "danger",
                        "label": f"Intrusion ({cname})",
                        "confidence": conf,
                        "bbox": bbox,
                        "speed_kmh": speeds.get(tid) if speeds else None,
                    })

                # 3b. Vi phạm PPE
                if cname_low in PPE_VIOLATION_RULES:
                    vtype, severity = PPE_VIOLATION_RULES[cname_low]
                    active_violation_ids.add(tid)
                    raw_candidates.append({
                        "tracker_id": tid,
                        "violation_type": vtype,
                        "severity": severity,
                        "label": cname,
                        "confidence": conf,
                        "bbox": bbox,
                        "speed_kmh": None,
                    })

                # 3c. Vượt tốc độ
                if speeds and tid in speeds and speeds[tid] > self.speed_limit_kmh:
                    active_violation_ids.add(tid)
                    raw_candidates.append({
                        "tracker_id": tid,
                        "violation_type": "OVERSPEED",
                        "severity": "danger",
                        "label": f"Overspeed {speeds[tid]:.1f} km/h",
                        "confidence": conf,
                        "bbox": bbox,
                        "speed_kmh": float(speeds[tid]),
                    })

        self._last_intrusion_active = intrusion_count > 0

        # 4. Chạy qua bộ lọc Debouncing & Cooldown
        confirmed_raw, suppressed_flickers = self.debouncer.update(raw_candidates, now_ts=now_ts)
        confirmed_events: list[ViolationEvent] = []

        for c in confirmed_raw:
            full_path, crop_path = None, None
            if self.save_snapshots and frame is not None:
                full_path, crop_path = save_evidence_snapshots(
                    frame=frame,
                    bbox=c["bbox"],
                    violation_type=c["violation_type"],
                    tracker_id=c["tracker_id"],
                    label=c["label"],
                    snapshots_dir=self.snapshots_dir,
                )

            confirmed_events.append(
                ViolationEvent(
                    event_id=uuid.uuid4().hex[:12],
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    camera_id=self.camera_id,
                    tracker_id=c["tracker_id"],
                    violation_type=c["violation_type"],
                    severity=c["severity"],
                    label=c["label"],
                    confidence=round(float(c["confidence"]), 3),
                    bbox=c["bbox"],
                    speed_kmh=c["speed_kmh"],
                    full_snapshot_path=full_path,
                    crop_snapshot_path=crop_path,
                )
            )

        return FrameAnalytics(
            in_count=int(self.line_zone.in_count),
            out_count=int(self.line_zone.out_count),
            crossed_in_now=crossed_in_now,
            crossed_out_now=crossed_out_now,
            tracked_count=len(detections) if detections is not None else 0,
            intrusion_count=intrusion_count,
            active_violation_ids=active_violation_ids,
            confirmed_events=confirmed_events,
            suppressed_flickers=suppressed_flickers,
        )

    def annotate(
        self,
        frame: np.ndarray,
        analytics: FrameAnalytics | None = None,
        fps: float | None = None,
        show_line: bool = True,
        show_polygon: bool = True,
        show_hud: bool = True,
    ) -> np.ndarray:
        """Vẽ PolygonZone (α=0.20 / 0.38), vạch Cyan `LineZone` và thanh HUD góc trên-trái."""
        annotated = frame.copy()

        # Vẽ vùng cấm PolygonZone theo quy chuẩn §7.4
        if show_polygon and self.polygon_enabled and self.polygon_px is not None:
            is_intruded = (analytics.intrusion_count > 0) if analytics is not None else self._last_intrusion_active
            alpha = 0.38 if is_intruded else 0.20
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [self.polygon_px], (68, 68, 239))  # #EF4444 (BGR)
            cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0, annotated)
            cv2.polylines(annotated, [self.polygon_px], isClosed=True, color=(68, 68, 239), thickness=2)
            p0 = tuple(self.polygon_px[0])
            zone_lbl = "DANGER ZONE: INTRUSION!" if is_intruded else "RESTRICTED ZONE"
            cv2.putText(annotated, zone_lbl, (int(p0[0]), max(20, int(p0[1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (68, 68, 239), 2, cv2.LINE_AA)

        if show_line:
            annotated = self.line_annotator.annotate(frame=annotated, line_counter=self.line_zone)

        if show_hud:
            in_cnt = analytics.in_count if analytics else int(self.line_zone.in_count)
            out_cnt = analytics.out_count if analytics else int(self.line_zone.out_count)
            trk_cnt = analytics.tracked_count if analytics else 0
            intr_cnt = analytics.intrusion_count if analytics else 0
            fps_str = f"{fps:5.1f}" if fps is not None else "  -- "
            hud_text = f"FPS: {fps_str} | TRK: {trk_cnt:02d} | IN: {in_cnt:03d} | OUT: {out_cnt:03d} | ZONE: {intr_cnt:02d}"

            (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.60, 2)
            x1, y1, x2, y2 = 16, 16, 16 + tw + 24, 16 + th + 20
            overlay = annotated.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (42, 23, 15), -1)  # #0F172A
            cv2.addWeighted(overlay, 0.78, annotated, 0.22, 0, annotated)
            border_col = (68, 68, 239) if intr_cnt > 0 else (212, 182, 6)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), border_col, 1)
            cv2.putText(
                annotated,
                hud_text,
                (x1 + 12, y2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (252, 250, 248),
                2,
                cv2.LINE_AA,
            )

        return annotated
