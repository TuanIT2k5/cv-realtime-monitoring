"""Kiểm thử nghiệm thu Tuần 1 — T1.1: Cấu trúc thư mục, cấu hình YAML, thư viện AI & PyTorch CUDA."""

from pathlib import Path
import importlib
import yaml
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_production_directory_structure():
    required_dirs = [
        "backend/configs",
        "backend/src/core",
        "backend/src/pipeline",
        "backend/src/database",
        "backend/src/api",
        "backend/scripts",
        "frontend",
        "data/raw_videos",
        "data/violation_snapshots",
        "weights",
        "notebooks",
        "reports/eda",
    ]
    missing = [d for d in required_dirs if not (PROJECT_ROOT / d).is_dir()]
    assert not missing, f"Thiếu thư mục chuẩn Production: {missing}"


def test_required_project_files_exist():
    required_files = [
        ".gitignore",
        ".env.example",
        "README.md",
        "docker-compose.yml",
        "backend/Dockerfile",
        "backend/requirements.txt",
        "backend/configs/camera_zones.yaml",
        "backend/configs/model_config.yaml",
        "backend/configs/train_config.yaml",
        "backend/scripts/check_dataset.py",
        "backend/scripts/split_dataset.py",
        "frontend/Dockerfile",
    ]
    missing = [f for f in required_files if not (PROJECT_ROOT / f).is_file()]
    assert not missing, f"Thiếu file bắt buộc: {missing}"


def test_yaml_configs_are_valid():
    camera_cfg = yaml.safe_load((PROJECT_ROOT / "backend/configs/camera_zones.yaml").read_text(encoding="utf-8"))
    assert "line_zone" in camera_cfg and "polygon_zone" in camera_cfg and "homography" in camera_cfg

    model_cfg = yaml.safe_load((PROJECT_ROOT / "backend/configs/model_config.yaml").read_text(encoding="utf-8"))
    assert "model" in model_cfg and "tracker" in model_cfg and "alerting" in model_cfg

    train_cfg = yaml.safe_load((PROJECT_ROOT / "backend/configs/train_config.yaml").read_text(encoding="utf-8"))
    assert "common" in train_cfg and "augmentation" in train_cfg["common"]
    aug = train_cfg["common"]["augmentation"]
    assert aug["mosaic"] > 0 and "albumentations" in aug
    assert "traffic" in train_cfg["profiles"] and "ppe" in train_cfg["profiles"]


@pytest.mark.parametrize("pkg", ["torch", "torchvision", "ultralytics", "supervision", "cv2", "fastapi", "sqlalchemy", "onnxruntime"])
def test_core_libraries_importable(pkg):
    mod = importlib.import_module(pkg)
    assert mod is not None


def test_pytorch_cuda_available():
    import torch
    assert torch.cuda.is_available(), "PyTorch chưa nhận CUDA GPU (torch.cuda.is_available() == False)"
    assert torch.cuda.device_count() >= 1
