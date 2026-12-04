"""Quản lý Multi-Object Tracking (ByteTrack / BoT-SORT) và vẽ quỹ đạo di chuyển (TraceAnnotator).

Hoạt động độc lập trên đầu vào `sv.Detections` (tương thích cả PyTorch, ONNX và TensorRT),
trả về `sv.Detections` có gắn `tracker_id` cố định và cung cấp bộ vẽ HUD chuẩn Control Room.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import supervision as sv
import yaml
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker


class _DetectionsAdapter:
    """Adapter nhẹ chuyển `sv.Detections` sang giao diện `Boxes` mà Ultralytics BYTETracker/BOTSORT yêu cầu."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + w * 0.5
            cy = self.xyxy[:, 1] + h * 0.5
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_DetectionsAdapter":
        return _DetectionsAdapter(self.xyxy[mask], self.conf[mask], self.cls[mask])


class ObjectTracker:
    """Bộ theo dõi đa đối tượng tích hợp ByteTrack / BoT-SORT kèm TraceAnnotator."""

    def __init__(
        self,
        tracker_type: str = "bytetrack",
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
        trace_length: int = 20,
    ) -> None:
        self.tracker_type = tracker_type.lower().strip()
        if self.tracker_type not in ("bytetrack", "botsort"):
            raise ValueError(f"tracker_type phải là 'bytetrack' hoặc 'botsort', nhận được: {tracker_type}")

        self._args = SimpleNamespace(
            tracker_type=self.tracker_type,
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=int(track_buffer),
            match_thresh=float(match_thresh),
            fuse_score=True,
            # Tham số riêng cho BoT-SORT
            gmc_method="sparseOptFlow",
            proximity_thresh=0.5,
            appearance_thresh=0.25,
            with_reid=False,
            model="auto",
        )
        self.frame_rate = int(frame_rate)
        self.trace_length = int(trace_length)

        self._tracker = self._create_tracker()

        # Bộ vẽ HUD chuẩn Dark-First Control Room (Tongquan.md §7.4)
        self.box_annotator = sv.BoxCornerAnnotator(
            color=sv.Color.from_hex("#10B981"),
            thickness=2,
            corner_length=14,
            color_lookup=sv.ColorLookup.TRACK,
        )
        self.label_annotator = sv.LabelAnnotator(
            color=sv.Color.from_hex("#1E293B"),
            text_color=sv.Color.from_hex("#F8FAFC"),
            text_scale=0.45,
            text_thickness=1,
            text_padding=4,
            border_radius=4,
            color_lookup=sv.ColorLookup.TRACK,
        )
        self.trace_annotator = sv.TraceAnnotator(
            color=sv.Color.from_hex("#06B6D4"),
            position=sv.Position.BOTTOM_CENTER,
            trace_length=self.trace_length,
            thickness=2,
            smooth=True,
            color_lookup=sv.ColorLookup.TRACK,
        )

    def _create_tracker(self):
        if self.tracker_type == "botsort":
            return BOTSORT(self._args)
        return BYTETracker(self._args)

    @classmethod
    def from_config(cls, config_path: str | Path, frame_rate: int = 30) -> "ObjectTracker":
        """Khởi tạo ObjectTracker từ file YAML (ví dụ `backend/configs/model_config.yaml`)."""
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        t = cfg.get("tracker", {})
        return cls(
            tracker_type=t.get("type", "bytetrack"),
            track_buffer=t.get("track_buffer", 30),
            match_thresh=t.get("match_thresh", 0.8),
            frame_rate=frame_rate,
        )

    def reset(self) -> None:
        """Đặt lại toàn bộ trạng thái Tracker ID và lịch sử quỹ đạo (khi đổi video/camera)."""
        self._tracker = self._create_tracker()
        self.trace_annotator = sv.TraceAnnotator(
            color=sv.Color.from_hex("#06B6D4"),
            position=sv.Position.BOTTOM_CENTER,
            trace_length=self.trace_length,
            thickness=2,
            smooth=True,
            color_lookup=sv.ColorLookup.TRACK,
        )

    def update(self, detections: sv.Detections, frame: np.ndarray | None = None) -> sv.Detections:
        """Cập nhật Tracker với `sv.Detections` của khung hình hiện tại và trả về `sv.Detections` đã có `tracker_id`."""
        if detections is None or len(detections) == 0:
            adapter = _DetectionsAdapter(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        else:
            conf = detections.confidence if detections.confidence is not None else np.ones(len(detections), dtype=np.float32)
            cls = detections.class_id if detections.class_id is not None else np.zeros(len(detections), dtype=np.float32)
            adapter = _DetectionsAdapter(detections.xyxy, conf, cls)

        tracks = self._tracker.update(adapter, img=frame)
        if tracks is None or len(tracks) == 0:
            return sv.Detections.empty()

        # tracks shape: (N, 8) -> [x1, y1, x2, y2, track_id, score, cls, idx]
        tracks = np.asarray(tracks, dtype=np.float32)
        tracked = sv.Detections(
            xyxy=tracks[:, :4],
            confidence=tracks[:, 5],
            class_id=tracks[:, 6].astype(int),
            tracker_id=tracks[:, 4].astype(int),
        )
        return tracked

    def annotate(
        self,
        frame: np.ndarray,
        detections: sv.Detections,
        class_names: dict[int, str] | None = None,
        show_boxes: bool = True,
        show_labels: bool = True,
        show_traces: bool = True,
        label_style_fn=None,
    ) -> np.ndarray:
        """Vẽ Corner Box, nhãn `#ID class conf` và quỹ đạo di chuyển (`TraceAnnotator`) lên khung hình.

        Nếu truyền `label_style_fn` (ví dụ `detector.get_label_style`), hộp và nhãn sẽ tự tô màu theo nhóm:
          - An toàn (`safe`): Corner Box Xanh lá `#10B981`, dày 2px.
          - Cảnh báo (`warning`): Box Vàng cam `#F59E0B`, dày 2px.
          - Vi phạm (`violation`): Box Đỏ `#EF4444`, dày 3px, nhãn nền đỏ chữ trắng đậm.
        """
        import cv2

        annotated = frame.copy()
        if detections is None or len(detections) == 0:
            return annotated

        if show_traces and detections.tracker_id is not None:
            annotated = self.trace_annotator.annotate(scene=annotated, detections=detections)

        if label_style_fn is None:
            if show_boxes:
                annotated = self.box_annotator.annotate(scene=annotated, detections=detections)
            if show_labels:
                labels = []
                for idx in range(len(detections)):
                    tid = int(detections.tracker_id[idx]) if detections.tracker_id is not None else -1
                    cid = int(detections.class_id[idx]) if detections.class_id is not None else -1
                    conf = float(detections.confidence[idx]) if detections.confidence is not None else 0.0
                    cname = class_names.get(cid, str(cid)) if class_names else str(cid)
                    labels.append(f"#{tid} {cname} {conf:.2f}")
                annotated = self.label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
            return annotated

        # Vẽ phân cấp màu sắc ngữ nghĩa chuẩn Control Room (§7.4)
        for idx in range(len(detections)):
            x1, y1, x2, y2 = map(int, detections.xyxy[idx])
            tid = int(detections.tracker_id[idx]) if detections.tracker_id is not None else -1
            cid = int(detections.class_id[idx]) if detections.class_id is not None else -1
            conf = float(detections.confidence[idx]) if detections.confidence is not None else 0.0
            cname = class_names.get(cid, str(cid)) if class_names else str(cid)
            style = label_style_fn(cid)

            if show_boxes:
                if style.group == "violation":
                    # Box vi phạm: viền đỏ liền nét đậm 3px nổi bật tức thì
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), style.bgr_color, style.thickness)
                else:
                    # Box an toàn/cảnh báo: Corner Box 4 góc thoáng khung hình
                    cl = max(8, min(16, (x2 - x1) // 4, (y2 - y1) // 4))
                    c, t = style.bgr_color, style.thickness
                    cv2.line(annotated, (x1, y1), (x1 + cl, y1), c, t)
                    cv2.line(annotated, (x1, y1), (x1, y1 + cl), c, t)
                    cv2.line(annotated, (x2, y1), (x2 - cl, y1), c, t)
                    cv2.line(annotated, (x2, y1), (x2, y1 + cl), c, t)
                    cv2.line(annotated, (x1, y2), (x1 + cl, y2), c, t)
                    cv2.line(annotated, (x1, y2), (x1, y2 - cl), c, t)
                    cv2.line(annotated, (x2, y2), (x2 - cl, y2), c, t)
                    cv2.line(annotated, (x2, y2), (x2, y2 - cl), c, t)

            if show_labels:
                tag = f"#{tid} {cname.upper() if style.group == 'violation' else cname} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                bg_col = style.bgr_color if style.group in ("violation", "warning") else (59, 41, 30)  # #1E293B
                ty1 = max(0, y1 - th - 8)
                cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 8, ty1 + th + 6), bg_col, -1)
                cv2.putText(
                    annotated,
                    tag,
                    (x1 + 4, ty1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (252, 250, 248),
                    1 if style.group != "violation" else 2,
                    cv2.LINE_AA,
                )

        return annotated
