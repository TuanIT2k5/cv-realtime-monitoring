"""Công cụ hiệu chuẩn vùng giám sát bằng chuột trên OpenCV (Sprint 2 — T2.5).

Cho phép mở ảnh tĩnh, video hoặc camera/RTSP và click chuột lấy tọa độ chuẩn hóa (0.0 - 1.0) cho:
  [1] LineZone   : 2 điểm vạch đếm lưu lượng (Cyan #06B6D4)
  [2] PolygonZone: Đa giác vùng cấm xâm nhập >= 3 điểm (Đỏ #EF4444)
  [3] Homography : 4 điểm hình thang mặt đường TL -> TR -> BR -> BL (Vàng cam #F59E0B)

Phím tắt trong cửa sổ OpenCV:
  1 / 2 / 3   : Chuyển chế độ vẽ (Line / Polygon / Homography)
  u / Backspc : Hoàn tác (Undo) điểm vừa click ở chế độ hiện tại
  c           : Xóa toàn bộ điểm ở chế độ hiện tại
  s           : Lưu tọa độ chuẩn hóa (0.0–1.0) vào `backend/configs/camera_zones.yaml`
  q / ESC     : Thoát

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/calibrate_zones.py --source data/raw_videos/traffic_highway_day.mp4
    python backend/scripts/calibrate_zones.py --source data/raw_videos/ppe_site_1.mp4 --config backend/configs/camera_zones.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODES = {
    "line": {"key": "1", "label": "LineZone (2 diem)", "color_bgr": (212, 182, 6)},      # #06B6D4
    "polygon": {"key": "2", "label": "PolygonZone (>=3 diem)", "color_bgr": (68, 68, 239)},  # #EF4444
    "homography": {"key": "3", "label": "Homography (4 diem TL->TR->BR->BL)", "color_bgr": (11, 158, 245)},  # #F59E0B
}


def load_reference_frame(source: str, frame_index: int = 0, max_width: int = 1280) -> np.ndarray:
    """Đọc 1 khung hình chuẩn từ ảnh, video hoặc camera/RTSP và co giãn về max_width giữ tỷ lệ."""
    src_path = Path(source)
    if src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {source}")
    else:
        cap_src: int | str = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được nguồn video/camera: {source}")
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Không trích được khung hình #{frame_index} từ: {source}")

    h, w = frame.shape[:2]
    if max_width and w > max_width:
        new_h = int(round(h * (max_width / w)))
        frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return frame


class ZoneCalibrator:
    """Quản lý trạng thái điểm click, chuẩn hóa tọa độ (0.0–1.0), vẽ overlay & xuất YAML."""

    def __init__(self, frame: np.ndarray, config_path: Path | None = None) -> None:
        self.base_frame = frame.copy()
        self.height, self.width = self.base_frame.shape[:2]
        self.config_path = config_path or (PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml")

        self.active_mode: str = "line"
        self.points: dict[str, list[tuple[int, int]]] = {
            "line": [],
            "polygon": [],
            "homography": [],
        }
        self.status_message: str = "Click chuot trai de chon diem | Phim 1/2/3 doi che do | S de luu | Q de thoat"

        # Nạp sẵn tọa độ hiện có trong camera_zones.yaml nếu file tồn tại
        if self.config_path.is_file():
            self._load_existing_yaml(self.config_path)

    def _norm_to_px(self, pt: list[float] | tuple[float, float]) -> tuple[int, int]:
        x = int(round(float(np.clip(pt[0], 0.0, 1.0)) * self.width))
        y = int(round(float(np.clip(pt[1], 0.0, 1.0)) * self.height))
        return (x, y)

    def _px_to_norm(self, pt: tuple[int, int]) -> list[float]:
        nx = float(np.clip(pt[0] / max(self.width, 1), 0.0, 1.0))
        ny = float(np.clip(pt[1] / max(self.height, 1), 0.0, 1.0))
        return [round(nx, 4), round(ny, 4)]

    def _load_existing_yaml(self, path: Path) -> None:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        lz = cfg.get("line_zone", {})
        if "start" in lz and "end" in lz:
            self.points["line"] = [self._norm_to_px(lz["start"]), self._norm_to_px(lz["end"])]

        pz = cfg.get("polygon_zone", {})
        if pz.get("points"):
            self.points["polygon"] = [self._norm_to_px(p) for p in pz["points"]]

        hg = cfg.get("homography", {})
        if hg.get("source_points") and len(hg["source_points"]) == 4:
            self.points["homography"] = [self._norm_to_px(p) for p in hg["source_points"]]

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"Chế độ không hợp lệ: {mode}")
        self.active_mode = mode
        self.status_message = f"Che do: {MODES[mode]['label']}"

    def add_point(self, x: int, y: int) -> None:
        x = int(np.clip(x, 0, self.width - 1))
        y = int(np.clip(y, 0, self.height - 1))
        pts = self.points[self.active_mode]

        if self.active_mode == "line":
            if len(pts) >= 2:
                pts.clear()
            pts.append((x, y))
        elif self.active_mode == "homography":
            if len(pts) >= 4:
                pts.clear()
            pts.append((x, y))
        else:
            pts.append((x, y))

        nx, ny = self._px_to_norm((x, y))
        self.status_message = f"[{self.active_mode.upper()}] +({x}, {y}) -> norm=({nx:.4f}, {ny:.4f}) | Tong: {len(pts)}"

    def undo(self) -> None:
        pts = self.points[self.active_mode]
        if pts:
            pts.pop()
            self.status_message = f"[{self.active_mode.upper()}] Da hoan tac. Con lai {len(pts)} diem."

    def clear(self) -> None:
        self.points[self.active_mode].clear()
        self.status_message = f"[{self.active_mode.upper()}] Da xoa toan bo diem."

    def to_normalized_dict(self) -> dict:
        """Trả về cấu trúc tọa độ chuẩn hóa (0.0–1.0) sẵn sàng ghi vào `camera_zones.yaml`."""
        result: dict = {}

        if len(self.points["line"]) == 2:
            result["line_zone"] = {
                "start": self._px_to_norm(self.points["line"][0]),
                "end": self._px_to_norm(self.points["line"][1]),
            }

        if len(self.points["polygon"]) >= 3:
            result["polygon_zone"] = {
                "enabled": True,
                "points": [self._px_to_norm(p) for p in self.points["polygon"]],
            }

        if len(self.points["homography"]) == 4:
            result["homography"] = {
                "enabled": True,
                "source_points": [self._px_to_norm(p) for p in self.points["homography"]],
            }

        return result

    def save_to_yaml(self, target_path: Path | None = None) -> Path:
        """Gộp tọa độ chuẩn hóa (0.0–1.0) vào `camera_zones.yaml`, giữ nguyên các trường cấu hình khác."""
        path = target_path or self.config_path
        existing = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not isinstance(existing, dict):
            existing = {}

        updated = self.to_normalized_dict()
        for key in ("line_zone", "polygon_zone", "homography"):
            if key in updated:
                existing.setdefault(key, {})
                existing[key].update(updated[key])

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(existing, sort_keys=False, allow_unicode=True), encoding="utf-8")
        self.status_message = f"DA LUU THANH CONG -> {path.name}!"
        return path

    def render_canvas(self) -> np.ndarray:
        """Vẽ toàn bộ các vùng đã chọn (LineZone, PolygonZone, Homography) & thanh trạng thái HUD."""
        canvas = self.base_frame.copy()

        # 1. Vẽ PolygonZone (vùng cấm bán trong suốt đỏ #EF4444)
        poly_pts = self.points["polygon"]
        if len(poly_pts) >= 3:
            arr = np.array(poly_pts, dtype=np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [arr], MODES["polygon"]["color_bgr"])
            cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0, canvas)
            cv2.polylines(canvas, [arr], isClosed=True, color=MODES["polygon"]["color_bgr"], thickness=2)
        for i, pt in enumerate(poly_pts):
            cv2.circle(canvas, pt, 5, MODES["polygon"]["color_bgr"], -1)
            cv2.putText(canvas, f"P{i+1}", (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 2. Vẽ Homography (4 điểm hình thang vàng cam #F59E0B)
        hg_pts = self.points["homography"]
        hg_labels = ["H1:TL", "H2:TR", "H3:BR", "H4:BL"]
        if len(hg_pts) >= 2:
            arr_h = np.array(hg_pts, dtype=np.int32)
            cv2.polylines(canvas, [arr_h], isClosed=(len(hg_pts) == 4), color=MODES["homography"]["color_bgr"], thickness=2)
        for i, pt in enumerate(hg_pts):
            cv2.circle(canvas, pt, 6, MODES["homography"]["color_bgr"], -1)
            lbl = hg_labels[i] if i < 4 else f"H{i+1}"
            cv2.putText(canvas, lbl, (pt[0] + 7, pt[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, MODES["homography"]["color_bgr"], 2)

        # 3. Vẽ LineZone (vạch đếm Cyan #06B6D4)
        line_pts = self.points["line"]
        if len(line_pts) == 2:
            cv2.line(canvas, line_pts[0], line_pts[1], MODES["line"]["color_bgr"], 3)
            mid = ((line_pts[0][0] + line_pts[1][0]) // 2, (line_pts[0][1] + line_pts[1][1]) // 2)
            cv2.putText(canvas, "LINE ZONE", (mid[0] - 40, max(mid[1] - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, MODES["line"]["color_bgr"], 2)
        for i, pt in enumerate(line_pts):
            cv2.circle(canvas, pt, 6, MODES["line"]["color_bgr"], -1)
            cv2.putText(canvas, f"L{i+1}", (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # 4. Thanh HUD hướng dẫn phía trên (Dark Slate #0F172A)
        overlay_hud = canvas.copy()
        cv2.rectangle(overlay_hud, (0, 0), (self.width, 62), (42, 23, 15), -1)
        cv2.addWeighted(overlay_hud, 0.82, canvas, 0.18, 0, canvas)

        mode_bar = f"ACTIVE: [{MODES[self.active_mode]['key']}] {MODES[self.active_mode]['label']}  |  [1] Line  [2] Polygon  [3] Homography  [U] Undo  [C] Clear  [S] Save  [Q] Quit"
        cv2.putText(canvas, mode_bar, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, MODES[self.active_mode]["color_bgr"], 1, cv2.LINE_AA)
        cv2.putText(canvas, self.status_message, (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 250, 252), 1, cv2.LINE_AA)
        return canvas

    def run_interactive(self) -> None:
        """Mở cửa sổ OpenCV cho phép click chuột trực quan và lưu YAML."""
        win_name = "Zone & Homography Calibration Studio (T2.5)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, self.width, self.height)

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.add_point(x, y)

        cv2.setMouseCallback(win_name, on_mouse)

        while True:
            cv2.imshow(win_name, self.render_canvas())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == ord("1"):
                self.set_mode("line")
            elif key == ord("2"):
                self.set_mode("polygon")
            elif key == ord("3"):
                self.set_mode("homography")
            elif key in (ord("u"), 8):  # u or Backspace
                self.undo()
            elif key == ord("c"):
                self.clear()
            elif key == ord("s"):
                self.save_to_yaml()

        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Công cụ click chuột hiệu chuẩn LineZone, PolygonZone & Homography (T2.5).")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn ảnh, video (.mp4) hoặc camera ID/RTSP")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml", help="File YAML đầu ra")
    parser.add_argument("--frame-index", type=int, default=0, help="Chỉ số khung hình trích từ video")
    parser.add_argument("--max-width", type=int, default=1280, help="Chiều rộng tối đa cửa sổ hiển thị")
    args = parser.parse_args()

    frame = load_reference_frame(args.source, frame_index=args.frame_index, max_width=args.max_width)
    calibrator = ZoneCalibrator(frame=frame, config_path=args.config)
    calibrator.run_interactive()


if __name__ == "__main__":
    main()
