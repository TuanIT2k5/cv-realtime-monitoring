"""Wrapper cho mô hình phát hiện đối tượng (YOLOv8 / YOLOv11 / ONNX / TensorRT).

Trả về đối tượng `supervision.Detections` chuẩn, hỗ trợ lọc theo Confidence, IoU,
danh sách class (theo ID hoặc tên lớp), FP16 trên CUDA và cập nhật nóng tham số.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Generator, Iterable, Sequence

import cv2
import numpy as np
import supervision as sv
import torch
import yaml
from ultralytics import YOLO


class ObjectDetector:
    """Bộ phát hiện đối tượng bọc Ultralytics YOLO, chuẩn hóa đầu ra sang `sv.Detections`."""

    def __init__(
        self,
        weights_path: str | Path = "weights/yolo11s.pt",
        device: str = "cuda",
        imgsz: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        target_classes: Sequence[int | str] | None = None,
        half: bool | None = None,
    ) -> None:
        self.weights_path = str(weights_path)
        self.device = self._resolve_device(device)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)

        # Tự động bật FP16 khi chạy PyTorch (.pt) trên GPU CUDA để tăng FPS
        is_pt = self.weights_path.lower().endswith(".pt")
        self.half = (self.device.startswith("cuda") and is_pt) if half is None else bool(half)

        # Đảm bảo thư mục weights tồn tại nếu truyền đường dẫn tương đối như weights/yolo11s.pt
        w_path = Path(self.weights_path)
        if w_path.parent != Path("."):
            w_path.parent.mkdir(parents=True, exist_ok=True)

        self.model = YOLO(self.weights_path)
        self._names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        self._name_to_id: dict[str, int] = {v.lower(): k for k, v in self._names.items()}
        self.target_class_ids: list[int] | None = self._resolve_target_classes(target_classes)
        self.last_inference_ms: float = 0.0

    @classmethod
    def from_config(cls, config_path: str | Path) -> "ObjectDetector":
        """Khởi tạo ObjectDetector trực tiếp từ file YAML (ví dụ `backend/configs/model_config.yaml`)."""
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        m = cfg.get("model", {})
        return cls(
            weights_path=m.get("weights_path", "weights/yolo11s.pt"),
            device=m.get("device", "cuda"),
            imgsz=m.get("imgsz", 640),
            conf_threshold=m.get("conf_threshold", 0.35),
            iou_threshold=m.get("iou_threshold", 0.45),
            target_classes=m.get("target_classes") or None,
        )

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device

    def _resolve_target_classes(self, target_classes: Sequence[int | str] | None) -> list[int] | None:
        """Quy đổi danh sách class (ID hoặc tên chuỗi) thành list[int] hợp lệ; None nghĩa là lấy tất cả."""
        if not target_classes:
            return None
        resolved: list[int] = []
        for item in target_classes:
            if isinstance(item, int):
                if item not in self._names:
                    raise ValueError(f"Class ID {item} không tồn tại trong mô hình (hợp lệ: 0..{len(self._names)-1})")
                resolved.append(item)
            elif isinstance(item, str):
                key = item.strip().lower()
                if key not in self._name_to_id:
                    raise ValueError(f"Tên class '{item}' không tồn tại trong mô hình: {list(self._names.values())[:15]}")
                resolved.append(self._name_to_id[key])
            else:
                raise TypeError(f"Kiểu class không hỗ trợ: {type(item)}")
        return sorted(set(resolved))

    @property
    def class_names(self) -> dict[int, str]:
        """Trả về ánh xạ {class_id: class_name} của mô hình hiện tại."""
        return dict(self._names)

    def update_params(
        self,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        target_classes: Sequence[int | str] | None = None,
        clear_target_classes: bool = False,
    ) -> None:
        """Cập nhật nóng tham số lọc mà không cần khởi động lại mô hình."""
        if conf_threshold is not None:
            self.conf_threshold = float(np.clip(conf_threshold, 0.01, 0.99))
        if iou_threshold is not None:
            self.iou_threshold = float(np.clip(iou_threshold, 0.01, 0.99))
        if clear_target_classes:
            self.target_class_ids = None
        elif target_classes is not None:
            self.target_class_ids = self._resolve_target_classes(target_classes)

    def warmup(self, iterations: int = 2) -> None:
        """Chạy khởi động GPU với khung hình giả để ổn định thời gian suy luận (inference latency)."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(max(1, iterations)):
            self.detect(dummy)

    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Chạy suy luận trên 1 khung hình BGR (OpenCV) và trả về đối tượng `sv.Detections` chuẩn."""
        if frame is None or frame.size == 0:
            raise ValueError("Khung hình đầu vào rỗng (None hoặc kích thước 0).")

        t0 = time.perf_counter()
        predict_kwargs = dict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_class_ids,
            device=self.device,
            verbose=False,
        )
        results = self.model.predict(**predict_kwargs)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

        detections = sv.Detections.from_ultralytics(results[0])
        return detections

    def detect_image(self, image_path: str | Path) -> tuple[np.ndarray, sv.Detections]:
        """Đọc ảnh từ đường dẫn và trả về `(frame_bgr, sv.Detections)`."""
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Không đọc được ảnh từ: {image_path}")
        return frame, self.detect(frame)

    def detect_video(
        self,
        video_path: str | Path,
        max_frames: int | None = None,
    ) -> Generator[tuple[int, np.ndarray, sv.Detections], None, None]:
        """Duyệt từng khung hình của video và yield `(frame_index, frame_bgr, sv.Detections)`."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {video_path}")
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                detections = self.detect(frame)
                yield idx, frame, detections
                idx += 1
                if max_frames is not None and idx >= max_frames:
                    break
        finally:
            cap.release()
