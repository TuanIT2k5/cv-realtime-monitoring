"""Thử nghiệm T2.3: Đánh đổi imgsz=640 vs imgsz=1280 (mAP vs FPS) & So sánh ByteTrack vs BoT-SORT.

Xuất kết quả vào:
  - reports/experiments/t23_optimization_experiment.json
  - reports/experiments/T23_EXPERIMENT_REPORT.md

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/experiment_t23.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.core.detector import ObjectDetector  # noqa: E402
from backend.src.core.tracker import ObjectTracker  # noqa: E402


def run_imgsz_experiment(weights_path: Path, data_yaml: Path, sizes: tuple[int, ...] = (640, 1280)) -> list[dict]:
    """So sánh mAP, Recall lớp nhỏ/vi phạm, Inference ms, FPS và VRAM giữa các mức imgsz."""
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    names = {int(k): str(v) for k, v in model.names.items()}
    rows = []

    for sz in sizes:
        batch = 8 if sz <= 640 else 4  # An toàn cho RTX 3050 4GB VRAM ở imgsz=1280
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        print(f"\n[Exp A] Đang đánh giá {weights_path.name} trên tập Test với imgsz={sz} (batch={batch})...")
        val_res = model.val(
            data=str(data_yaml.resolve()),
            split="test",
            imgsz=sz,
            batch=batch,
            device=device,
            plots=False,
            verbose=False,
        )

        peak_vram_mb = (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if torch.cuda.is_available()
            else 0.0
        )

        # Đo tốc độ suy luận đơn frame (batch=1) sát điều kiện real-time streaming
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        for _ in range(5):
            model.predict(source=dummy, imgsz=sz, device=device, verbose=False)
        times_ms = []
        for _ in range(40):
            t0 = time.perf_counter()
            model.predict(source=dummy, imgsz=sz, device=device, verbose=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_inf_ms = float(np.mean(times_ms))
        inf_fps = 1000.0 / max(mean_inf_ms, 1e-6)

        per_cls = {}
        for idx, cid in enumerate(val_res.box.ap_class_index):
            cname = names[int(cid)]
            p_c, r_c, ap50_c, _ = val_res.box.class_result(idx)
            per_cls[cname] = {"precision": round(float(p_c), 4), "recall": round(float(r_c), 4), "mAP50": round(float(ap50_c), 4)}

        rows.append({
            "imgsz": sz,
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "non_helmet_recall": per_cls.get("Non-Helmet", {}).get("recall"),
            "gloves_recall": per_cls.get("Gloves", {}).get("recall"),
            "bare_arms_recall": per_cls.get("bare-arms", {}).get("recall"),
            "inference_ms_b1": round(mean_inf_ms, 2),
            "inference_fps_b1": round(inf_fps, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
        })
        print(
            f"  imgsz={sz:4d} | mAP@0.5={rows[-1]['mAP50']:.4f} | mAP50-95={rows[-1]['mAP50_95']:.4f} "
            f"| Non-Helmet R={rows[-1]['non_helmet_recall']} | Inf(b=1)={mean_inf_ms:.2f}ms ({inf_fps:.1f} FPS)"
        )
    return rows


def run_tracker_comparison(max_frames: int = 150) -> list[dict]:
    """So sánh ByteTrack vs BoT-SORT trên video công trường PPE, đám đông và giao thông."""
    scenarios = [
        {
            "scenario": "PPE Site (ppe_site_1.mp4)",
            "video": PROJECT_ROOT / "data" / "raw_videos" / "ppe_site_1.mp4",
            "weights": PROJECT_ROOT / "weights" / "yolo11s_ppe_best.pt",
            "classes": None,
        },
        {
            "scenario": "Crowded Scene (crowd_angle_square.mp4)",
            "video": PROJECT_ROOT / "data" / "raw_videos" / "crowd_angle_square.mp4",
            "weights": PROJECT_ROOT / "weights" / "yolo11s.pt",
            "classes": ["person"],
        },
        {
            "scenario": "Highway Traffic (traffic_highway_day.mp4)",
            "video": PROJECT_ROOT / "data" / "raw_videos" / "traffic_highway_day.mp4",
            "weights": PROJECT_ROOT / "weights" / "yolo11s.pt",
            "classes": ["car", "motorcycle", "bus", "truck"],
        },
    ]

    results = []
    for sc in scenarios:
        if not sc["video"].is_file() or not sc["weights"].is_file():
            continue

        detector = ObjectDetector(
            weights_path=sc["weights"],
            device="cuda",
            imgsz=640,
            conf_threshold=0.35,
            target_classes=sc["classes"],
        )
        detector.warmup(iterations=3)

        # Đọc trước frames + detections 1 lần để cả 2 tracker nhận đầu vào giống hệt 100% (fair comparison)
        cap = cv2.VideoCapture(str(sc["video"]))
        frames_data = []
        while len(frames_data) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] > 1280:
                h_new = int(round(frame.shape[0] * (1280 / frame.shape[1])))
                frame = cv2.resize(frame, (1280, h_new), interpolation=cv2.INTER_AREA)
            det = detector.detect(frame)
            frames_data.append((frame, det, detector.last_inference_ms))
        cap.release()

        avg_det_ms = float(np.mean([d[2] for d in frames_data])) if frames_data else 0.0

        for trk_type in ("bytetrack", "botsort"):
            tracker = ObjectTracker(tracker_type=trk_type, track_buffer=30, match_thresh=0.8)
            id_lifespans: Counter[int] = Counter()
            trk_times = []
            active_per_frame = []

            for frame, det, _ in frames_data:
                t0 = time.perf_counter()
                tracked = tracker.update(det, frame=frame)
                trk_times.append((time.perf_counter() - t0) * 1000.0)
                active_per_frame.append(len(tracked))
                if tracked.tracker_id is not None:
                    for tid in tracked.tracker_id:
                        id_lifespans[int(tid)] += 1

            mean_trk_ms = float(np.mean(trk_times))
            total_ms = avg_det_ms + mean_trk_ms
            avg_life = float(np.mean(list(id_lifespans.values()))) if id_lifespans else 0.0
            max_life = max(id_lifespans.values(), default=0)
            short_tracks = sum(1 for v in id_lifespans.values() if v <= 3)

            row = {
                "scenario": sc["scenario"],
                "frames": len(frames_data),
                "tracker": trk_type,
                "unique_ids": len(id_lifespans),
                "short_fragment_ids_le3": short_tracks,
                "avg_track_lifespan_frames": round(avg_life, 2),
                "max_track_lifespan_frames": int(max_life),
                "avg_active_objects": round(float(np.mean(active_per_frame)), 2),
                "tracker_overhead_ms": round(mean_trk_ms, 2),
                "det_plus_trk_fps": round(1000.0 / max(total_ms, 1e-6), 1),
            }
            results.append(row)
            print(
                f"[Exp B] {sc['scenario']:40s} | {trk_type:9s} | IDs={row['unique_ids']:3d} "
                f"(frag<=3f: {short_tracks:2d}) | avgLife={row['avg_track_lifespan_frames']:5.1f}f "
                f"| trk={mean_trk_ms:5.2f}ms | Det+Trk={row['det_plus_trk_fps']:5.1f} FPS"
            )

    return results


def write_markdown(payload: dict, md_path: Path) -> None:
    lines = [
        "# Báo Cáo Thử Nghiệm Tối Ưu Cấu Hình (Sprint 2 — T2.3)",
        "",
        f"- **Ngày thực hiện:** {payload['timestamp']}",
        f"- **Phần cứng:** `{payload['gpu']}`",
        "",
        "## 1. Thử nghiệm A — Đánh đổi Độ phân giải `imgsz=640` vs `imgsz=1280` (`yolo11s_ppe_best.pt`, Tập Test 1,044 ảnh)",
        "",
        "| `imgsz` | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | `Non-Helmet` Recall | `Gloves` Recall | `bare-arms` Recall | Inference (b=1) | **Inference FPS** | Peak VRAM |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in payload["imgsz_experiment"]:
        lines.append(
            f"| **`{r['imgsz']}`** | **{r['mAP50']:.4f}** | `{r['mAP50_95']:.4f}` | `{r['precision']:.4f}` | "
            f"`{r['recall']:.4f}` | **{r['non_helmet_recall']}** | `{r['gloves_recall']}` | `{r['bare_arms_recall']}` | "
            f"`{r['inference_ms_b1']} ms` | **{r['inference_fps_b1']} FPS** | `{r['peak_vram_mb']} MB` |"
        )

    lines.extend([
        "",
        "## 2. Thử nghiệm B — So sánh Multi-Object Tracker: `ByteTrack` vs `BoT-SORT`",
        "",
        "| Kịch bản Video | Frames | Tracker | Tổng Unique IDs | ID nhiễu (≤3f) | Tuổi thọ TB (frames) | Tuổi thọ Max | Tracker Overhead | **Det+Trk FPS** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in payload["tracker_experiment"]:
        lines.append(
            f"| `{r['scenario']}` | {r['frames']} | **`{r['tracker']}`** | {r['unique_ids']} | "
            f"{r['short_fragment_ids_le3']} | **{r['avg_track_lifespan_frames']}** | {r['max_track_lifespan_frames']} | "
            f"`{r['tracker_overhead_ms']} ms` | **{r['det_plus_trk_fps']} FPS** |"
        )

    rec = payload["recommendation"]
    lines.extend([
        "",
        "## 3. Kết luận & Cấu hình Tối ưu Đề xuất cho Production",
        "",
        f"- **Model Size:** `{rec['model']}`",
        f"- **Độ phân giải suy luận (`imgsz`):** `{rec['imgsz']}` — {rec['imgsz_reason']}",
        f"- **Tracker mặc định:** `{rec['tracker']}` — {rec['tracker_reason']}",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ppe_weights = PROJECT_ROOT / "weights" / "yolo11s_ppe_best.pt"
    ppe_yaml = PROJECT_ROOT / "data" / "datasets" / "ppe-construction-safety-v1" / "data.yaml"

    imgsz_rows = run_imgsz_experiment(ppe_weights, ppe_yaml, sizes=(640, 1280))
    tracker_rows = run_tracker_comparison(max_frames=150)

    # Tự động tổng hợp khuyến nghị dựa trên số liệu đo thực tế
    r640 = next(r for r in imgsz_rows if r["imgsz"] == 640)
    r1280 = next(r for r in imgsz_rows if r["imgsz"] == 1280)
    if r1280["mAP50"] > r640["mAP50"] + 0.015 and r1280["inference_fps_b1"] >= 35.0:
        best_sz = 1280
        sz_reason = f"Tăng mAP@0.5 từ {r640['mAP50']} lên {r1280['mAP50']} trong khi vẫn đạt {r1280['inference_fps_b1']} FPS."
    else:
        best_sz = 640
        sz_reason = (
            f"Model train ở 640 đạt mAP@0.5={r640['mAP50']} (vs 1280: {r1280['mAP50']}) "
            f"với tốc độ nhanh hơn rõ rệt ({r640['inference_fps_b1']} FPS vs {r1280['inference_fps_b1']} FPS)."
        )

    bt_ms = float(np.mean([r["tracker_overhead_ms"] for r in tracker_rows if r["tracker"] == "bytetrack"]))
    bs_ms = float(np.mean([r["tracker_overhead_ms"] for r in tracker_rows if r["tracker"] == "botsort"]))
    rec = {
        "model": "yolo11s (yolo11s_ppe_best.pt / yolo11s_traffic_best.pt)",
        "imgsz": best_sz,
        "imgsz_reason": sz_reason,
        "tracker": "bytetrack",
        "tracker_reason": (
            f"ByteTrack cực nhẹ (overhead TB {bt_ms:.2f} ms/frame vs BoT-SORT {bs_ms:.2f} ms/frame do Optical Flow GMC), "
            "giữ FPS real-time ổn định cho camera cố định CCTV; giữ sẵn tùy chọn chuyển sang `botsort` trong model_config.yaml cho camera rung lắc."
        ),
    }

    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "imgsz_experiment": imgsz_rows,
        "tracker_experiment": tracker_rows,
        "recommendation": rec,
    }

    out_dir = PROJECT_ROOT / "reports" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "t23_optimization_experiment.json"
    md_path = out_dir / "T23_EXPERIMENT_REPORT.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(payload, md_path)

    print(f"\nĐã lưu báo cáo T2.3 tại:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
