"""Script chuyển đổi trọng số PyTorch (.pt) sang ONNX (.onnx) & NVIDIA TensorRT FP16 (.engine) — Sprint 3 (T3.1).

Tính năng:
  - Xuất `.onnx` (opset 17, simplify=True, tương thích ONNX Runtime GPU/CPU).
  - Xuất `.engine` (TensorRT FP16) khi máy có NVIDIA GPU + thư viện `tensorrt`; tự động báo fallback an toàn
    nếu chưa cài TensorRT trên Windows.
  - Tự động kiểm chứng độ chính xác trên tập Test (`--verify-data`): đảm bảo sai số mAP@0.5 giảm <= 0.5%
    so với bản PyTorch `.pt` gốc (DoD T3.1).
  - Xuất báo cáo JSON tại `reports/benchmarks/t31_export_verification.json`.

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/export_model.py --weights weights/yolo11s_ppe_best.pt --formats onnx --verify-data data/datasets/ppe-construction-safety-v1/data.yaml
    python backend/scripts/export_model.py --weights weights/yolo11s_ppe_best.pt --formats onnx engine --verify-data data/datasets/ppe-construction-safety-v1/data.yaml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import onnxruntime as ort
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def export_to_onnx(
    weights_path: Path,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
    dynamic: bool = False,
) -> Path:
    """Chuyển đổi `.pt` sang `.onnx` tối ưu suy luận."""
    model = YOLO(str(weights_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        half=False,  # FP32 ONNX tương thích tối đa cả CPU & CUDAExecutionProvider
    )
    return Path(exported)


def export_to_tensorrt(
    weights_path: Path,
    imgsz: int = 640,
    half: bool = True,
    workspace_gb: int = 2,
) -> Path | None:
    """Chuyển đổi `.pt` sang TensorRT `.engine` (FP16) nếu có CUDA GPU và thư viện `tensorrt`."""
    if not torch.cuda.is_available():
        print("  [SKIP TensorRT] Không phát hiện GPU CUDA trên máy.")
        return None
    if importlib.util.find_spec("tensorrt") is None:
        print("  [FALLBACK TensorRT] Chưa cài gói `tensorrt` trên Windows (dùng ONNX Runtime hoặc chạy trong Docker NVIDIA).")
        return None

    model = YOLO(str(weights_path))
    exported = model.export(
        format="engine",
        imgsz=imgsz,
        half=half,
        workspace=workspace_gb,
        device=0,
    )
    return Path(exported)


def verify_map_on_dataset(
    model_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 8,
) -> dict:
    """Đánh giá mAP@0.5, mAP@0.5:0.95, Precision, Recall cho một file trọng số (.pt / .onnx / .engine)."""
    is_onnx = model_path.suffix.lower() == ".onnx"
    has_ort_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    device = "0" if (torch.cuda.is_available() and (not is_onnx or has_ort_cuda)) else "cpu"

    model = YOLO(str(model_path), task="detect")
    val_res = model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=imgsz,
        batch=batch if not is_onnx else 1,  # ONNX static batch=1
        device=device,
        plots=False,
        verbose=False,
    )
    return {
        "device_used": device,
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "precision": round(float(val_res.box.mp), 4),
        "recall": round(float(val_res.box.mr), 4),
    }


def run_export_pipeline(
    weights_path: Path,
    formats: list[str],
    imgsz: int = 640,
    verify_data: Path | None = None,
    split: str = "test",
    baseline_map50: float | None = None,
    max_map_drop: float = 0.005,
) -> dict:
    if not weights_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy weights: {weights_path}")

    ort_providers = ort.get_available_providers()
    print(f"=== T3.1 MODEL EXPORT ({weights_path.name} | imgsz={imgsz}) ===")
    print(f"  ONNX Runtime providers: {ort_providers}")
    print(f"  TensorRT installed    : {importlib.util.find_spec('tensorrt') is not None}")

    exported_files: dict[str, dict] = {}

    if "onnx" in formats:
        print("\n[1] Đang xuất sang ONNX (.onnx)...")
        onnx_path = export_to_onnx(weights_path, imgsz=imgsz)
        exported_files["onnx"] = {
            "path": onnx_path.as_posix(),
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        }
        print(f"  -> Đã xuất: {onnx_path} ({exported_files['onnx']['size_mb']} MB)")

    if "engine" in formats:
        print("\n[2] Đang kiểm tra xuất sang TensorRT FP16 (.engine)...")
        trt_path = export_to_tensorrt(weights_path, imgsz=imgsz, half=True)
        if trt_path and trt_path.is_file():
            exported_files["engine"] = {
                "path": trt_path.as_posix(),
                "size_mb": round(trt_path.stat().st_size / (1024 * 1024), 2),
            }
            print(f"  -> Đã xuất: {trt_path} ({exported_files['engine']['size_mb']} MB)")

    verification: dict = {}
    if verify_data is not None and verify_data.is_file():
        if baseline_map50 is None:
            print(f"\n[Verify] Đang đo mAP chuẩn của bản PyTorch gốc ({weights_path.name})...")
            pt_metrics = verify_map_on_dataset(weights_path, verify_data, split=split, imgsz=imgsz)
            baseline_map50 = pt_metrics["mAP50"]
            verification["pytorch_pt"] = pt_metrics
        else:
            verification["pytorch_pt"] = {"mAP50": round(float(baseline_map50), 4), "source": "provided_baseline"}

        for fmt, info in exported_files.items():
            print(f"\n[Verify] Đang kiểm chứng sai số mAP cho bản .{fmt} trên tập {split}...")
            m = verify_map_on_dataset(Path(info["path"]), verify_data, split=split, imgsz=imgsz)
            drop = round(float(baseline_map50) - m["mAP50"], 4)
            m["map50_drop_vs_pt"] = drop
            m["dod_pass_drop_le_0_5pct"] = drop <= max_map_drop
            verification[fmt] = m
            status = "PASS ✅" if m["dod_pass_drop_le_0_5pct"] else "FAIL ❌"
            print(f"  .{fmt:6s} | mAP@0.5={m['mAP50']:.4f} | Drop vs .pt={drop:+.4f} ({drop*100:+.2f}%) -> {status}")

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_weights": weights_path.as_posix(),
        "imgsz": imgsz,
        "ort_providers": ort_providers,
        "tensorrt_available": importlib.util.find_spec("tensorrt") is not None,
        "exported": exported_files,
        "verification": verification,
    }

    out_dir = PROJECT_ROOT / "reports" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "t31_export_verification.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu báo cáo export T3.1 tại: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuyển đổi .pt -> .onnx / TensorRT .engine & xác minh sai số mAP (T3.1).")
    parser.add_argument("--weights", type=Path, required=True, help="File trọng số PyTorch .pt")
    parser.add_argument("--formats", nargs="+", choices=["onnx", "engine"], default=["onnx", "engine"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--verify-data", type=Path, default=None, help="File data.yaml để xác minh sai số mAP <= 0.5%")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--baseline-map50", type=float, default=None, help="Truyền sẵn mAP@0.5 của .pt để bỏ qua đo lại .pt")
    args = parser.parse_args()

    run_export_pipeline(
        weights_path=args.weights,
        formats=args.formats,
        imgsz=args.imgsz,
        verify_data=args.verify_data,
        split=args.split,
        baseline_map50=args.baseline_map50,
    )


if __name__ == "__main__":
    main()
