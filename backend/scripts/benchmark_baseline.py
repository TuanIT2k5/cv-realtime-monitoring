"""Script đo hiệu năng Baseline (T1.8) cho đường ống MVP PyTorch (.pt).

Đo tách biệt:
  - Pure Inference Latency (ms: Mean, P50, P95) & Inference FPS
  - Tracking + LineZone + Annotate Overhead (ms)
  - End-to-End Streaming FPS (Read -> Resize -> Detect -> Track -> LineZone -> Annotate)
  - Peak GPU VRAM (MB)

Xuất kết quả vào:
  - reports/benchmarks/baseline_pytorch_pt.json
  - reports/benchmarks/BENCHMARK.md

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/benchmark_baseline.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.analyzer import SpatialAnalyzer  # noqa: E402
from backend.src.core.detector import ObjectDetector  # noqa: E402
from backend.src.core.tracker import ObjectTracker  # noqa: E402


def benchmark_video(
    detector: ObjectDetector,
    tracker: ObjectTracker,
    zones_config: Path,
    video_path: Path,
    num_frames: int = 150,
    resize_width: int = 1280,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = min(orig_w, resize_width) if resize_width else orig_w
    out_h = int(round(orig_h * (out_w / orig_w)))

    tracker.reset()
    analyzer = SpatialAnalyzer.from_config(zones_config, frame_width=out_w, frame_height=out_h)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    inf_times: list[float] = []
    trk_times: list[float] = []
    ann_times: list[float] = []
    e2e_times: list[float] = []
    last_analytics = None

    frames_done = 0
    try:
        while frames_done < num_frames:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            detections = detector.detect(frame)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_inf = detector.last_inference_ms

            t1 = time.perf_counter()
            tracked = tracker.update(detections, frame=frame)
            last_analytics = analyzer.update(tracked)
            t_trk = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            inst_fps = 1000.0 / max(t_inf + t_trk, 1e-3)
            annotated = tracker.annotate(frame, tracked, class_names=detector.class_names)
            _ = analyzer.annotate(annotated, analytics=last_analytics, fps=inst_fps)
            t_ann = (time.perf_counter() - t2) * 1000.0

            t_e2e = (time.perf_counter() - t0) * 1000.0

            inf_times.append(t_inf)
            trk_times.append(t_trk)
            ann_times.append(t_ann)
            e2e_times.append(t_e2e)
            frames_done += 1
    finally:
        cap.release()

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if torch.cuda.is_available()
        else 0.0
    )

    mean_inf = float(np.mean(inf_times))
    p50_inf = float(np.percentile(inf_times, 50))
    p95_inf = float(np.percentile(inf_times, 95))
    mean_trk = float(np.mean(trk_times))
    mean_ann = float(np.mean(ann_times))
    mean_e2e = float(np.mean(e2e_times))

    return {
        "video": video_path.name,
        "resolution": f"{out_w}x{out_h}",
        "frames_benchmarked": frames_done,
        "inference_ms_mean": round(mean_inf, 2),
        "inference_ms_p50": round(p50_inf, 2),
        "inference_ms_p95": round(p95_inf, 2),
        "inference_fps": round(1000.0 / max(mean_inf, 1e-6), 2),
        "tracking_line_ms_mean": round(mean_trk, 2),
        "annotate_ms_mean": round(mean_ann, 2),
        "e2e_ms_mean": round(mean_e2e, 2),
        "e2e_fps": round(1000.0 / max(mean_e2e, 1e-6), 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "in_count": last_analytics.in_count if last_analytics else 0,
        "out_count": last_analytics.out_count if last_analytics else 0,
    }


def write_markdown_report(payload: dict, md_path: Path) -> None:
    hw = payload["hardware"]
    lines = [
        "# Bảng Theo Dõi Benchmark Hiệu Năng (Sprint 1 Baseline → Sprint 3 Optimization)",
        "",
        f"- **Ngày đo:** {payload['timestamp']}",
        f"- **Phần cứng:** `{hw['gpu']}` ({hw['gpu_vram_mb']} MB VRAM) | CPU: `{hw['cpu']}` | OS: `{hw['os']}`",
        f"- **Runtime:** Python `{hw['python']}` | PyTorch `{hw['torch']}` | Model: `{payload['model']}` (`imgsz={payload['imgsz']}`)",
        "",
        "## 1. Kết quả Baseline (PyTorch `.pt` — Sprint 1, T1.8)",
        "",
        "| Video Test | Độ phân giải | Frames | Inference Mean (ms) | Inference P95 (ms) | Inference FPS | Track+Line (ms) | Annotate (ms) | **E2E Pipeline FPS** | Peak VRAM (MB) | IN / OUT |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in payload["results"]:
        lines.append(
            f"| `{r['video']}` | `{r['resolution']}` | {r['frames_benchmarked']} | "
            f"{r['inference_ms_mean']} | {r['inference_ms_p95']} | **{r['inference_fps']}** | "
            f"{r['tracking_line_ms_mean']} | {r['annotate_ms_mean']} | **{r['e2e_fps']}** | "
            f"{r['peak_vram_mb']} | {r['in_count']} / {r['out_count']} |"
        )

    lines.extend([
        "",
        "## 2. Bảng So Sánh Tối Ưu Hóa (Cập nhật ở Sprint 3 — T3.2)",
        "",
        "| Định dạng Mô hình | Inference Mean (ms) | E2E Pipeline FPS | Peak VRAM (MB) | Ghi chú |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| **PyTorch `.pt` (Baseline — T1.8)** | `{payload['summary']['avg_inference_ms']}` | **`{payload['summary']['avg_e2e_fps']}`** | `{payload['summary']['max_vram_mb']}` | Mốc gốc Sprint 1 |",
        "| ONNX Runtime GPU (`.onnx`) | *TBD (Sprint 3)* | *TBD* | *TBD* | Mục tiêu tăng tốc 1.5x–2x |",
        "| NVIDIA TensorRT FP16 (`.engine`) | *TBD (Sprint 3)* | *TBD* | *TBD* | Mục tiêu tăng tốc 2x–4x |",
        "",
    ])
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo hiệu năng Baseline PyTorch (.pt) cho T1.8.")
    parser.add_argument("--frames", type=int, default=150, help="Số khung hình đo trên mỗi video")
    parser.add_argument("--resize-width", type=int, default=1280)
    args = parser.parse_args()

    model_cfg = PROJECT_ROOT / "backend" / "configs" / "model_config.yaml"
    zones_cfg = PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml"

    detector = ObjectDetector.from_config(model_cfg)
    detector.update_params(target_classes=["car", "motorcycle", "bus", "truck"])
    detector.warmup(iterations=5)
    tracker = ObjectTracker.from_config(model_cfg)

    videos = [
        PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4",
        PROJECT_ROOT / "data" / "raw_videos" / "traffic_angle_2.mp4",
    ]
    results = [
        benchmark_video(detector, tracker, zones_cfg, vp, num_frames=args.frames, resize_width=args.resize_width)
        for vp in videos
        if vp.exists()
    ]

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))
        if torch.cuda.is_available()
        else 0
    )

    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": detector.weights_path,
        "imgsz": detector.imgsz,
        "device": detector.device,
        "hardware": {
            "gpu": gpu_name,
            "gpu_vram_mb": gpu_vram_mb,
            "cpu": platform.processor() or platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "results": results,
        "summary": {
            "avg_inference_ms": round(float(np.mean([r["inference_ms_mean"] for r in results])), 2),
            "avg_inference_fps": round(float(np.mean([r["inference_fps"] for r in results])), 2),
            "avg_e2e_fps": round(float(np.mean([r["e2e_fps"] for r in results])), 2),
            "max_vram_mb": round(float(max(r["peak_vram_mb"] for r in results)), 1),
        },
    }

    out_dir = PROJECT_ROOT / "reports" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "baseline_pytorch_pt.json"
    md_path = out_dir / "BENCHMARK.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(payload, md_path)

    print("=== T1.8 BASELINE BENCHMARK SUMMARY ===")
    for r in results:
        print(
            f"  {r['video']:25s} | {r['resolution']} | Inf: {r['inference_ms_mean']:5.2f}ms ({r['inference_fps']:5.1f} FPS) "
            f"| E2E: {r['e2e_fps']:5.1f} FPS | VRAM: {r['peak_vram_mb']:5.1f}MB | IN={r['in_count']} OUT={r['out_count']}"
        )
    print(f"  Avg Inference: {payload['summary']['avg_inference_ms']} ms ({payload['summary']['avg_inference_fps']} FPS)")
    print(f"  Avg E2E FPS  : {payload['summary']['avg_e2e_fps']} FPS")
    print(f"  Saved JSON   : {json_path}")
    print(f"  Saved MD     : {md_path}")


if __name__ == "__main__":
    main()
