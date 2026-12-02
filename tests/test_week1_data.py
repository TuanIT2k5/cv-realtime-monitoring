"""Kiểm thử nghiệm thu Tuần 1 — T1.2, T1.3, T1.4: Video test, tính toàn vẹn dataset, biểu đồ & chống Data Leakage."""

from pathlib import Path
import json
import sys
import cv2
import yaml
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "scripts"))

from split_dataset import assign_groups_to_splits, extract_group_id  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def test_raw_videos_readable_and_minimum_count():
    raw_dir = PROJECT_ROOT / "data" / "raw_videos"
    videos = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    assert len(videos) >= 3, f"T1.2 yêu cầu tối thiểu 3 video test trong data/raw_videos/, hiện có {len(videos)}"

    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        assert ok and frame is not None, f"Không đọc được khung hình từ video: {vp.name}"
        assert w > 0 and h > 0 and fps > 0, f"Metadata video không hợp lệ: {vp.name}"


@pytest.mark.parametrize(
    "dataset_name,expected_nc,split_mode",
    [
        ("traffic-detection-v1", 4, "video"),
        ("ppe-construction-safety-v1", 7, "source"),
    ],
)
def test_dataset_yaml_and_zero_leakage(dataset_name, expected_nc, split_mode):
    ds_dir = PROJECT_ROOT / "data" / "datasets" / dataset_name
    yaml_path = ds_dir / "data.yaml"
    assert yaml_path.is_file(), f"Thiếu {yaml_path}"

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["nc"] == expected_nc
    assert len(cfg["names"]) == expected_nc
    base_path = Path(cfg["path"])
    assert base_path.is_absolute() and base_path.exists(), f"path trong data.yaml không hợp lệ: {base_path}"

    groups_by_split = {}
    for split_key, folder_key in [("train", "train"), ("valid", "val"), ("test", "test")]:
        img_dir = base_path / cfg[folder_key]
        lbl_dir = img_dir.parent / "labels"
        assert img_dir.is_dir() and lbl_dir.is_dir(), f"Thiếu thư mục ảnh/nhãn: {img_dir}"

        imgs = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        lbls = [p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
        assert len(imgs) > 0, f"{dataset_name}/{split_key} không có ảnh"
        assert len(imgs) == len(lbls), f"Số ảnh ({len(imgs)}) != số nhãn ({len(lbls)}) ở {dataset_name}/{split_key}"

        groups_by_split[split_key] = {extract_group_id(p.name, mode=split_mode) for p in imgs}

    assert len(groups_by_split["train"] & groups_by_split["valid"]) == 0, f"Rò rỉ Data Leakage train∩valid ở {dataset_name}!"
    assert len(groups_by_split["train"] & groups_by_split["test"]) == 0, f"Rò rỉ Data Leakage train∩test ở {dataset_name}!"
    assert len(groups_by_split["valid"] & groups_by_split["test"]) == 0, f"Rò rỉ Data Leakage valid∩test ở {dataset_name}!"


@pytest.mark.parametrize("dataset_name", ["traffic-detection-v1", "ppe-construction-safety-v1"])
def test_eda_charts_and_reports_pass_dod(dataset_name):
    report_dir = PROJECT_ROOT / "reports" / "eda"
    chart_png = report_dir / f"{dataset_name}_class_balance.png"
    check_json = report_dir / f"{dataset_name}_check_report.json"
    split_json = report_dir / f"{dataset_name}_split_report.json"

    assert chart_png.is_file() and chart_png.stat().st_size > 10_000, f"Thiếu hoặc lỗi biểu đồ {chart_png.name}"
    assert check_json.is_file() and split_json.is_file()

    check_data = json.loads(check_json.read_text(encoding="utf-8"))
    integrity = check_data["integrity"]
    assert integrity["corrupt_images"] == 0
    assert integrity["invalid_label_lines"] == 0
    assert integrity["out_of_bounds_lines"] == 0
    assert integrity["empty_label_files"] == 0

    split_data = json.loads(split_json.read_text(encoding="utf-8"))
    leaks = split_data["verified_leakage"]
    assert leaks["train_valid_overlap"] == 0
    assert leaks["train_test_overlap"] == 0
    assert leaks["valid_test_overlap"] == 0


def test_split_helper_unit():
    assert extract_group_id("cam_03_00125_jpg.rf.abc123.jpg", mode="video") == "cam_03"
    assert extract_group_id("00000383_jpg.rf.2d0bc3.jpg", mode="source") == "00000383"

    dummy_groups = {f"g{i}": [(Path(f"i{j}.jpg"), Path(f"i{j}.txt")) for j in range(10)] for i in range(10)}
    assigned = assign_groups_to_splits(dummy_groups, ratios=(0.70, 0.20, 0.10), seed=42)
    assert len(assigned["train"]) == 7
    assert len(assigned["valid"]) == 2
    assert len(assigned["test"]) == 1
    assert set(assigned["train"]).isdisjoint(assigned["valid"])
    assert set(assigned["train"]).isdisjoint(assigned["test"])
    assert set(assigned["valid"]).isdisjoint(assigned["test"])
