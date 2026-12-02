"""Script chia tập dữ liệu Train/Val/Test (70/20/10) theo cấp độ Video / Ảnh gốc (Group-level Split)
để triệt tiêu hoàn toàn Data Leakage (không để khung hình cùng 1 camera/video hoặc bản sao augmentation
nằm chéo giữa Train, Valid và Test).

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/split_dataset.py --dataset data/datasets/traffic-detection-v1 --mode video
    python backend/scripts/split_dataset.py --dataset data/datasets/ppe-construction-safety-v1 --mode source
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

SPLITS = ("train", "valid", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_group_id(filename: str, mode: str) -> str:
    """Trích xuất mã nhóm (video/camera ID hoặc tên ảnh gốc trước hậu tố Roboflow .rf.)."""
    stem = re.split(r"_jpg\.rf\.|_png\.rf\.|\.rf\.", filename)[0]
    if mode == "video":
        m = re.match(r"^(cam_\d+|video_\d+|[a-zA-Z]+_\d+)_\d+", stem)
        return m.group(1) if m else re.sub(r"_\d+$", "", stem)
    # mode == "source": gom toàn bộ bản sao augmentation từ cùng 1 ảnh gốc
    return stem


def assign_groups_to_splits(
    groups: dict[str, list[tuple[Path, Path]]],
    ratios: tuple[float, float, float] = (0.70, 0.20, 0.10),
    seed: int = 42,
) -> dict[str, list[str]]:
    """Phân bổ nhóm vào train/valid/test sao cho tỷ lệ số ảnh sát nhất với 70/20/10 và 0 trùng nhóm."""
    rng = random.Random(seed)
    total_items = sum(len(v) for v in groups.values())
    targets = {
        "train": total_items * ratios[0],
        "valid": total_items * ratios[1],
        "test": total_items * ratios[2],
    }

    # Sắp xếp nhóm giảm dần theo kích thước (tie-break ngẫu nhiên có seed cố định)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    assigned: dict[str, list[str]] = {s: [] for s in SPLITS}
    counts: dict[str, int] = {s: 0 for s in SPLITS}

    for gid, items in group_items:
        # Chọn split còn thiếu tỷ lệ nhiều nhất so với mục tiêu
        best_split = max(
            SPLITS,
            key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
        )
        assigned[best_split].append(gid)
        counts[best_split] += len(items)

    return assigned


def resplit_dataset(
    dataset_dir: Path,
    mode: str,
    ratios: tuple[float, float, float],
    seed: int,
    out_dir: Path,
) -> dict:
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Không tìm thấy {data_yaml}")

    # 1. Gom toàn bộ cặp (image, label) từ 3 split hiện có
    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for split in SPLITS:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            gid = extract_group_id(img_path.name, mode=mode)
            groups[gid].append((img_path, lbl_path))

    total_pairs = sum(len(v) for v in groups.values())
    print(f"[{dataset_dir.name}] Tổng cặp ảnh-nhãn: {total_pairs:,} | Số nhóm ({mode}): {len(groups):,}")

    # 2. Chia nhóm theo tỷ lệ 70/20/10
    assigned = assign_groups_to_splits(groups, ratios=ratios, seed=seed)

    # Đảm bảo tuyệt đối 0 trùng nhóm giữa các tập
    train_set, val_set, test_set = set(assigned["train"]), set(assigned["valid"]), set(assigned["test"])
    assert len(train_set & val_set) == 0, "Phát hiện rò rỉ nhóm giữa train và valid!"
    assert len(train_set & test_set) == 0, "Phát hiện rò rỉ nhóm giữa train và test!"
    assert len(val_set & test_set) == 0, "Phát hiện rò rỉ nhóm giữa valid và test!"

    # 3. Di chuyển file về đúng split mới (nhanh, không nhân bản dung lượng)
    for split in SPLITS:
        (dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    moved = 0
    split_counts = {}
    for split in SPLITS:
        dst_img_dir = dataset_dir / split / "images"
        dst_lbl_dir = dataset_dir / split / "labels"
        cnt = 0
        for gid in assigned[split]:
            for src_img, src_lbl in groups[gid]:
                dst_img = dst_img_dir / src_img.name
                dst_lbl = dst_lbl_dir / src_lbl.name
                if src_img.resolve() != dst_img.resolve():
                    shutil.move(str(src_img), str(dst_img))
                    shutil.move(str(src_lbl), str(dst_lbl))
                    moved += 1
                cnt += 1
        split_counts[split] = cnt

    # 4. Cập nhật chuẩn data.yaml với đường dẫn tuyệt đối
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names_raw = cfg.get("names", {})
    names = {i: str(n) for i, n in enumerate(names_raw)} if isinstance(names_raw, list) else {int(k): str(v) for k, v in names_raw.items()}
    fixed_yaml = {
        "path": dataset_dir.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    if "roboflow" in cfg:
        fixed_yaml["roboflow"] = cfg["roboflow"]
    data_yaml.write_text(yaml.safe_dump(fixed_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # 5. Xác minh lại trên đĩa sau khi di chuyển
    verify_groups = {}
    for split in SPLITS:
        verify_groups[split] = {
            extract_group_id(p.name, mode=mode)
            for p in (dataset_dir / split / "images").iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        }
    leak_tv = len(verify_groups["train"] & verify_groups["valid"])
    leak_tt = len(verify_groups["train"] & verify_groups["test"])
    leak_vt = len(verify_groups["valid"] & verify_groups["test"])
    assert leak_tv == 0 and leak_tt == 0 and leak_vt == 0, "Xác minh thất bại: vẫn còn leakage!"

    report = {
        "dataset": dataset_dir.name,
        "split_mode": mode,
        "target_ratios": list(ratios),
        "seed": seed,
        "total_images": total_pairs,
        "total_groups": len(groups),
        "moved_pairs": moved,
        "splits": {
            s: {
                "images": split_counts[s],
                "ratio_pct": round(split_counts[s] / max(total_pairs, 1) * 100, 2),
                "num_groups": len(assigned[s]),
                "groups": sorted(assigned[s]) if len(assigned[s]) <= 20 else sorted(assigned[s])[:10],
            }
            for s in SPLITS
        },
        "verified_leakage": {
            "train_valid_overlap": leak_tv,
            "train_test_overlap": leak_tt,
            "valid_test_overlap": leak_vt,
        },
        "data_yaml_valid": True,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{dataset_dir.name}_split_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== KẾT QUẢ CHIA TẬP ({mode.upper()}-LEVEL) — {dataset_dir.name} ===")
    for s in SPLITS:
        info = report["splits"][s]
        g_preview = f" -> {info['groups']}" if len(assigned[s]) <= 15 else ""
        print(f"  {s:5s}: {info['images']:6,d} ảnh ({info['ratio_pct']:5.2f}%) | {info['num_groups']:4d} nhóm{g_preview}")
    print(f"  Đã di chuyển   : {moved:,} cặp ảnh-nhãn")
    print(f"  Verified leaks : train∩valid={leak_tv}, train∩test={leak_tt}, valid∩test={leak_vt}")
    print(f"  Báo cáo lưu tại: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Chia tập 70/20/10 theo Video/Source Group chống Data Leakage.")
    parser.add_argument("--dataset", type=Path, required=True, help="Đường dẫn thư mục dataset")
    parser.add_argument("--mode", choices=["video", "source"], default="video", help="Kiểu gom nhóm: video (camera/clip) hoặc source (ảnh gốc)")
    parser.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.20, 0.10], help="Tỷ lệ train valid test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()

    resplit_dataset(args.dataset, mode=args.mode, ratios=tuple(args.ratios), seed=args.seed, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
