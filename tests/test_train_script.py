"""Kiểm thử T2.1: Xác nhận `backend/scripts/train.py` & `notebooks/train_yolo_colab.ipynb` hợp lệ."""

import json
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "scripts"))

from train import build_train_args, load_train_config, run_training  # noqa: E402


@pytest.mark.parametrize("profile", ["traffic", "ppe"])
@pytest.mark.parametrize("env,expected_batch", [("local", 8), ("colab", 32)])
def test_build_train_args_profiles(profile, env, expected_batch):
    cfg = load_train_config(PROJECT_ROOT / "backend" / "configs" / "train_config.yaml")
    arch, kwargs = build_train_args(cfg, profile=profile, env=env)
    assert arch == "yolo11s.pt"
    assert kwargs["batch"] == expected_batch
    assert kwargs["epochs"] == 80
    assert kwargs["patience"] == 20
    assert kwargs["mosaic"] == 1.0
    assert kwargs["close_mosaic"] == 10
    assert Path(kwargs["data"]).is_file()


@pytest.mark.parametrize("profile", ["traffic", "ppe"])
def test_train_script_dry_run(profile):
    res = run_training(
        profile=profile,
        config_path=PROJECT_ROOT / "backend" / "configs" / "train_config.yaml",
        env="local",
        dry_run=True,
    )
    assert res["status"] == "dry_run_ok"
    assert Path(res["train_kwargs"]["data"]).is_file()


def test_colab_training_notebook_valid_json():
    nb_path = PROJECT_ROOT / "notebooks" / "train_yolo_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 8
