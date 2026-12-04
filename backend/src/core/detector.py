"""Wrapper cho mô hình phát hiện đối tượng (YOLOv8 / YOLOv11 / ONNX / TensorRT).

Trả về đối tượng `supervision.Detections` chuẩn, hỗ trợ:
  - Nạp linh hoạt trọng số theo profile (`ppe` / `traffic`) hoặc đổi nóng trọng số (`switch_weights`).
  - Lọc theo Confidence, IoU và danh sách class (ID hoặc tên lớp).
  - Ánh xạ màu sắc & mức độ nghiêm trọng theo nhóm nhãn (An toàn: Xanh lá `#10B981`,
    Cảnh báo: Vàng cam `#F59E0B`, Vi phạm: Đỏ `#EF4444`, Trung tính: Cyan `#06B6D4`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Sequence

import cv2
import numpy as np
import supervision as sv
import torch
import yaml
from ultralytics import YOLO


@dataclass(frozen=True)
class LabelStyle:
    """Thông tin hiển thị & phân loại ngữ nghĩa cho một nhãn đối tượng."""

    group: str          # "safe" | "warning" | "violation" | "neutral"
    hex_color: str      # "#10B981" | "#F59E0B" | "#EF4444" | "#06B6D4"
    bgr_color: tuple[int, int, int]
    thickness: int
    is_violation: bool


DEFAULT_GROUP_COLORS: dict[str, tuple[str, int, bool]] = {
    "safe": ("#10B981", 2, False),
    "warning": ("#F59E0B", 2, True),
    "violation": ("#EF4444", 3, True),
    "neutral": ("#06B6D4", 2, False),
}


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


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
        label_groups: dict[str, dict] | None = None,
        profile_name: str = "default",
    ) -> None:
        self.profile_name = profile_name
        self.device = self._resolve_device(device)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.last_inference_ms: float = 0.0

        self._label_style_map: dict[str, LabelStyle] = {}
        self._build_label_style_map(label_groups)

        self.weights_path: str = ""
        self.model: YOLO | None = None
        self._names: dict[int, str] = {}
        self._name_to_id: dict[str, int] = {}
        self.target_class_ids: list[int] | None = None

        self.switch_weights(weights_path=weights_path, target_classes=target_classes)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        profile: str | None = None,
    ) -> "ObjectDetector":
        """Khởi tạo ObjectDetector từ `model_config.yaml`.

        - Nếu `profile=None`: dùng khối `model:` mặc định (tương thích ngược Sprint 1).
        - Nếu `profile="ppe"` hoặc `"traffic"`: nạp trọng số, ngưỡng & bảng màu của profile tương ứng
          (tự fallback về `fallback_weights` nếu file trọng số fine-tune chưa tồn tại).
        """
        cfg_path = Path(config_path)
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        base_model = cfg.get("model", {})
        project_root = cfg_path.resolve().parents[2] if len(cfg_path.resolve().parents) >= 3 else Path.cwd()

        if profile is None:
            weights = base_model.get("weights_path", "weights/yolo11s.pt")
            return cls(
                weights_path=cls._resolve_weights_path(weights, project_root),
                device=base_model.get("device", "cuda"),
                imgsz=base_model.get("imgsz", 640),
                conf_threshold=base_model.get("conf_threshold", 0.35),
                iou_threshold=base_model.get("iou_threshold", 0.45),
                target_classes=base_model.get("target_classes") or None,
                profile_name="default",
            )

        profiles = cfg.get("profiles", {})
        if profile not in profiles:
            raise ValueError(f"Profile '{profile}' không tồn tại trong {cfg_path} (hợp lệ: {list(profiles.keys())})")

        p = profiles[profile]
        primary_w = cls._resolve_weights_path(p.get("weights_path", "weights/yolo11s.pt"), project_root)
        fallback_w = cls._resolve_weights_path(p.get("fallback_weights", "weights/yolo11s.pt"), project_root)
        chosen_w = primary_w if Path(primary_w).is_file() else fallback_w

        return cls(
            weights_path=chosen_w,
            device=base_model.get("device", "cuda"),
            imgsz=p.get("imgsz", base_model.get("imgsz", 640)),
            conf_threshold=p.get("conf_threshold", base_model.get("conf_threshold", 0.35)),
            iou_threshold=p.get("iou_threshold", base_model.get("iou_threshold", 0.45)),
            target_classes=p.get("target_classes") or None,
            label_groups=p.get("label_groups"),
            profile_name=profile,
        )

    @staticmethod
    def _resolve_weights_path(weights: str | Path, project_root: Path) -> str:
        w = Path(weights)
        if w.is_absolute() or w.is_file():
            return str(w)
        candidate = project_root / w
        if candidate.is_file():
            return str(candidate)
        return str(w)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device

    def _build_label_style_map(self, label_groups: dict[str, dict] | None) -> None:
        self._label_style_map = {}
        if not label_groups:
            return
        for group_name, group_cfg in label_groups.items():
            default_hex, default_thick, default_viol = DEFAULT_GROUP_COLORS.get(group_name, ("#10B981", 2, False))
            hex_col = str(group_cfg.get("color", default_hex))
            style = LabelStyle(
                group=group_name,
                hex_color=hex_col,
                bgr_color=hex_to_bgr(hex_col),
                thickness=default_thick,
                is_violation=default_viol,
            )
            for cls_name in group_cfg.get("classes", []):
                self._label_style_map[str(cls_name).strip().lower()] = style

    def get_label_style(self, class_id_or_name: int | str) -> LabelStyle:
        """Trả về màu sắc & phân nhóm ngữ nghĩa (An toàn: Xanh lá, Vi phạm: Đỏ, Cảnh báo: Vàng cam)."""
        if isinstance(class_id_or_name, int):
            name = self._names.get(class_id_or_name, str(class_id_or_name))
        else:
            name = str(class_id_or_name)
        key = name.strip().lower()
        if key in self._label_style_map:
            return self._label_style_map[key]
        # Suy luận mặc định nếu nhãn chưa khai báo trong YAML
        if any(tok in key for tok in ("non-", "no-", "no_", "violation", "overspeed")):
            hex_c, thick, viol = DEFAULT_GROUP_COLORS["violation"]
            return LabelStyle("violation", hex_c, hex_to_bgr(hex_c), thick, viol)
        if "bare" in key:
            hex_c, thick, viol = DEFAULT_GROUP_COLORS["warning"]
            return LabelStyle("warning", hex_c, hex_to_bgr(hex_c), thick, viol)
        hex_c, thick, viol = DEFAULT_GROUP_COLORS["safe"]
        return LabelStyle("safe", hex_c, hex_to_bgr(hex_c), thick, viol)

    def switch_weights(
        self,
        weights_path: str | Path,
        target_classes: Sequence[int | str] | None = None,
        label_groups: dict[str, dict] | None = None,
    ) -> None:
        """Tải linh hoạt file trọng số mới (`.pt` / `.onnx` / `.engine`) lúc chạy."""
        self.weights_path = str(weights_path)
        w_path = Path(self.weights_path)
        if w_path.parent != Path("."):
            w_path.parent.mkdir(parents=True, exist_ok=True)

        self.model = YOLO(self.weights_path)
        self._names = {int(k): str(v) for k, v in self.model.names.items()}
        self._name_to_id = {v.lower(): k for k, v in self._names.items()}
        if label_groups is not None:
            self._build_label_style_map(label_groups)
        self.target_class_ids = self._resolve_target_classes(target_classes)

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
        assert self.model is not None

        t0 = time.perf_counter()
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_class_ids,
            device=self.device,
            verbose=False,
        )
        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0

        return sv.Detections.from_ultralytics(results[0])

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
