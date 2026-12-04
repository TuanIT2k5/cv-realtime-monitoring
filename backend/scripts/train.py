"""Script huấn luyện (fine-tune) YOLOv8s / YOLOv11s chuẩn Production (Sprint 2 — T2.1).

Đọc siêu tham số & pipeline Augmentation từ `backend/configs/train_config.yaml`,
hỗ trợ Early Stopping (`patience`), tự động chọn batch tối ưu cho Local (RTX 3050 4GB)
hoặc Google Colab/Kaggle (T4 15GB), tự copy `best.pt` vào `weights/` và xuất báo cáo JSON.

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    # Kiểm tra cấu hình trước khi train (Dry-run):
    python backend/scripts/train.py --profile traffic --dry-run
    python backend/scripts/train.py --profile ppe --dry-run

    # Chạy train thực tế trên GPU Local (RTX 3050 4GB):
    python backend/scripts/train.py --profile ppe --env local --epochs 80
    python backend/scripts/train.py --profile traffic --env local --epochs 80

    # Chạy trên Colab / Kaggle T4 (15GB VRAM):
    python backend/scripts/train.py --profile ppe --env colab --epochs 80
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_train_config(config_path: Path) -> dict:
    if not config_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình train: {config_path}")
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_train_args(
    cfg: dict,
    profile: str,
    env: str = "local",
    epochs: int | None = None,
    batch: int | None = None,
    imgsz: int | None = None,
    model_arch: str | None = None,
    patience: int | None = None,
    device: str | None = None,
    data_override: Path | None = None,
    resume: bool = False,
) -> tuple[str, dict]:
    """Tổng hợp từ điển tham số chuẩn truyền cho `YOLO(model).train(**kwargs)`."""
    if profile not in cfg.get("profiles", {}):
        raise ValueError(f"Profile '{profile}' không tồn tại trong train_config.yaml (hợp lệ: {list(cfg['profiles'].keys())})")

    common = cfg["common"]
    aug = common.get("augmentation", {})
    prof = cfg["profiles"][profile]

    arch = model_arch or common.get("model_arch", "yolo11s.pt")
    data_yaml = Path(data_override) if data_override else (PROJECT_ROOT / prof["data_yaml"])
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {data_yaml}")

    if batch is None:
        batch = prof.get("batch_colab_t4", 32) if env == "colab" else prof.get("batch_local_4gb", 8)

    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    train_kwargs = {
        "data": str(data_yaml.resolve()),
        "epochs": int(epochs if epochs is not None else common.get("epochs", 80)),
        "patience": int(patience if patience is not None else common.get("patience", 20)),
        "imgsz": int(imgsz if imgsz is not None else prof.get("imgsz", 640)),
        "batch": int(batch),
        "device": device,
        "workers": 2 if env == "colab" else int(common.get("workers", 4)),
        "optimizer": common.get("optimizer", "auto"),
        "lr0": float(common.get("lr0", 0.01)),
        "lrf": float(common.get("lrf", 0.01)),
        "cos_lr": bool(common.get("cos_lr", True)),
        "amp": bool(common.get("amp", True)),
        "seed": int(common.get("seed", 42)),
        "project": str((PROJECT_ROOT / prof["project"]).resolve()),
        "name": prof["name"],
        "exist_ok": True,
        "pretrained": True,
        "plots": True,
        "save": True,
        "resume": bool(resume),
        # Pipeline Data Augmentation (T1.4)
        "hsv_h": float(aug.get("hsv_h", 0.015)),
        "hsv_s": float(aug.get("hsv_s", 0.7)),
        "hsv_v": float(aug.get("hsv_v", 0.45)),
        "degrees": float(aug.get("degrees", 5.0)),
        "translate": float(aug.get("translate", 0.1)),
        "scale": float(aug.get("scale", 0.5)),
        "shear": float(aug.get("shear", 2.0)),
        "perspective": float(aug.get("perspective", 0.0005)),
        "fliplr": float(aug.get("fliplr", 0.5)),
        "flipud": float(aug.get("flipud", 0.0)),
        "mosaic": float(aug.get("mosaic", 1.0)),
        "close_mosaic": int(aug.get("close_mosaic", 10)),
        "mixup": float(aug.get("mixup", 0.1)),
        "copy_paste": float(aug.get("copy_paste", 0.1)),
        "erasing": float(aug.get("erasing", 0.15)),
    }
    return arch, train_kwargs


def run_training(
    profile: str,
    config_path: Path,
    env: str = "local",
    epochs: int | None = None,
    batch: int | None = None,
    imgsz: int | None = None,
    model_arch: str | None = None,
    patience: int | None = None,
    device: str | None = None,
    data_override: Path | None = None,
    resume: bool = False,
    dry_run: bool = False,
) -> dict:
    cfg = load_train_config(config_path)
    arch, train_kwargs = build_train_args(
        cfg=cfg,
        profile=profile,
        env=env,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        model_arch=model_arch,
        patience=patience,
        device=device,
        data_override=data_override,
        resume=resume,
    )

    # Ưu tiên nạp trọng số pre-trained đã tải sẵn trong weights/
    local_pretrained = PROJECT_ROOT / "weights" / Path(arch).name
    model_source = str(local_pretrained) if local_pretrained.is_file() else arch

    print(f"=== T2.1 FINE-TUNE CONFIGURATION [{profile.upper()} | {env.upper()}] ===")
    print(f"  Model source : {model_source}")
    print(f"  Dataset YAML : {train_kwargs['data']}")
    print(f"  Epochs       : {train_kwargs['epochs']} (Early Stopping patience={train_kwargs['patience']})")
    print(f"  Batch / ImgSz: batch={train_kwargs['batch']} | imgsz={train_kwargs['imgsz']} | amp={train_kwargs['amp']}")
    print(f"  Device       : {train_kwargs['device']} (CUDA={torch.cuda.is_available()})")
    print(f"  Output dir   : {train_kwargs['project']}/{train_kwargs['name']}")

    if dry_run:
        print("  [DRY-RUN] Cấu hình hợp lệ! Bỏ cờ --dry-run để bắt đầu huấn luyện.")
        return {"status": "dry_run_ok", "model_source": model_source, "train_kwargs": train_kwargs}

    model = YOLO(model_source)
    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir)
    best_src = save_dir / "weights" / "best.pt"
    weights_dir = PROJECT_ROOT / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_dst = weights_dir / f"{Path(arch).stem}_{profile}_best.pt"

    if best_src.is_file():
        shutil.copy2(best_src, best_dst)
        print(f"  Đã lưu checkpoint tốt nhất tại: {best_dst}")

    metrics = getattr(results, "results_dict", {}) or {}
    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "profile": profile,
        "env": env,
        "model_arch": arch,
        "epochs_configured": train_kwargs["epochs"],
        "patience": train_kwargs["patience"],
        "imgsz": train_kwargs["imgsz"],
        "batch": train_kwargs["batch"],
        "save_dir": save_dir.as_posix(),
        "best_weights_path": best_dst.as_posix() if best_dst.is_file() else None,
        "loss_plot_path": (save_dir / "results.png").as_posix(),
        "confusion_matrix_path": (save_dir / "confusion_matrix.png").as_posix(),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items() if isinstance(v, (int, float))},
    }

    report_dir = PROJECT_ROOT / "reports" / "training"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / f"{profile}_train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Đã lưu báo cáo huấn luyện tại : {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8s/YOLOv11s cho bài toán Giao thông hoặc PPE.")
    parser.add_argument("--profile", choices=["traffic", "ppe"], required=True, help="Chọn bài toán cần train")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "backend" / "configs" / "train_config.yaml")
    parser.add_argument("--env", choices=["local", "colab"], default="local", help="Preset phần cứng (local=RTX 3050 4GB, colab=T4 15GB)")
    parser.add_argument("--model", type=str, default=None, help="Ghi đè kiến trúc (ví dụ yolo11s.pt hoặc yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epochs (khuyến nghị 50-100)")
    parser.add_argument("--batch", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Ghi đè kích thước ảnh (640 hoặc 1280)")
    parser.add_argument("--patience", type=int, default=None, help="Ghi đè Early Stopping patience")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị: '0', 'cpu', ...")
    parser.add_argument("--data", type=Path, default=None, help="Ghi đè đường dẫn file data.yaml")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục huấn luyện từ last.pt")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra cấu hình & đường dẫn, chưa chạy train")
    args = parser.parse_args()

    run_training(
        profile=args.profile,
        config_path=args.config,
        env=args.env,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        model_arch=args.model,
        patience=args.patience,
        device=args.device,
        data_override=args.data,
        resume=args.resume,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
