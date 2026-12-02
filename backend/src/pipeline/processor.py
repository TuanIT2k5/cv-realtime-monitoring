"""Điều phối đường ống xử lý MVP: Detect -> Track -> Analyze (LineZone) -> Annotate & Export Video.

Cách chạy CLI (từ thư mục gốc cv-realtime-monitoring/):
    python -m backend.src.pipeline.processor --video data/raw_videos/traffic_highway_day.mp4 --output reports/mvp_demo_traffic.mp4
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

import cv2

from backend.src.core.analyzer import SpatialAnalyzer
from backend.src.core.detector import ObjectDetector
from backend.src.core.tracker import ObjectTracker


class MVPVideoProcessor:
    """Pipeline MVP chạy tuần tự Detect -> Track -> LineZone và xuất video kết quả."""

    def __init__(
        self,
        detector: ObjectDetector,
        tracker: ObjectTracker,
        zones_config_path: str | Path = "backend/configs/camera_zones.yaml",
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.zones_config_path = Path(zones_config_path)

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        max_frames: int | None = None,
        resize_width: int | None = 1280,
        line_start_norm: Sequence[float] | None = None,
        line_end_norm: Sequence[float] | None = None,
    ) -> dict:
        """Chạy toàn bộ pipeline trên video local, xuất file `.mp4` (nếu có `output_path`) và trả về thống kê."""
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {video_path}")

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        # Thu nhỏ khung hình 4K về 1280px (giữ nguyên tỷ lệ) giúp encode video nhanh và hiển thị sắc nét
        if resize_width and orig_w > resize_width:
            out_w = int(resize_width)
            out_h = int(round(orig_h * (out_w / orig_w)))
        else:
            out_w, out_h = orig_w, orig_h

        self.tracker.reset()
        if line_start_norm is not None and line_end_norm is not None:
            analyzer = SpatialAnalyzer(out_w, out_h, line_start_norm=line_start_norm, line_end_norm=line_end_norm)
        else:
            analyzer = SpatialAnalyzer.from_config(self.zones_config_path, frame_width=out_w, frame_height=out_h)

        writer = None
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, src_fps, (out_w, out_h))

        frames_processed = 0
        total_inf_ms = 0.0
        last_analytics = None
        t_start = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                t_frame = time.perf_counter()
                detections = self.detector.detect(frame)
                tracked = self.tracker.update(detections, frame=frame)
                last_analytics = analyzer.update(tracked)

                inst_fps = 1.0 / max(time.perf_counter() - t_frame, 1e-6)
                annotated = self.tracker.annotate(frame, tracked, class_names=self.detector.class_names)
                annotated = analyzer.annotate(annotated, analytics=last_analytics, fps=inst_fps)

                if writer is not None:
                    writer.write(annotated)

                total_inf_ms += self.detector.last_inference_ms
                frames_processed += 1
                if max_frames is not None and frames_processed >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        avg_fps = frames_processed / elapsed
        avg_inf_ms = total_inf_ms / max(frames_processed, 1)

        return {
            "video": video_path.name,
            "resolution": f"{out_w}x{out_h}",
            "frames_processed": frames_processed,
            "elapsed_sec": round(elapsed, 2),
            "avg_fps": round(avg_fps, 2),
            "avg_inference_ms": round(avg_inf_ms, 2),
            "in_count": last_analytics.in_count if last_analytics else 0,
            "out_count": last_analytics.out_count if last_analytics else 0,
            "total_crossed": last_analytics.total_crossed if last_analytics else 0,
            "output_path": str(output_path) if output_path else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy MVP Pipeline: YOLO + ByteTrack + LineZone.")
    parser.add_argument("--video", type=Path, required=True, help="Đường dẫn video đầu vào")
    parser.add_argument("--output", type=Path, default=Path("reports/mvp_demo_output.mp4"), help="Video đầu ra (.mp4)")
    parser.add_argument("--model-config", type=Path, default=Path("backend/configs/model_config.yaml"))
    parser.add_argument("--zones-config", type=Path, default=Path("backend/configs/camera_zones.yaml"))
    parser.add_argument("--classes", nargs="*", default=["car", "motorcycle", "bus", "truck"], help="Danh sách class lọc")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame để test nhanh")
    parser.add_argument("--resize-width", type=int, default=1280)
    args = parser.parse_args()

    detector = ObjectDetector.from_config(args.model_config)
    if args.classes:
        detector.update_params(target_classes=args.classes)
    detector.warmup(iterations=2)

    tracker = ObjectTracker.from_config(args.model_config)
    processor = MVPVideoProcessor(detector=detector, tracker=tracker, zones_config_path=args.zones_config)
    summary = processor.process_video(
        video_path=args.video,
        output_path=args.output,
        max_frames=args.max_frames,
        resize_width=args.resize_width,
    )
    print("=== MVP PIPELINE SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:18s}: {v}")


if __name__ == "__main__":
    main()
