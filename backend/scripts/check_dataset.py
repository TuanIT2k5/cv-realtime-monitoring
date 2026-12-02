"""Script kiểm tra toàn vẹn dữ liệu, làm sạch và vẽ biểu đồ phân bố lớp (Class Balance) cho YOLO dataset.

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/check_dataset.py --dataset data/datasets/traffic-detection-v1
    python backend/scripts/check_dataset.py --dataset data/datasets/ppe-construction-safety-v1
    python backend/scripts/check_dataset.py --dataset data/datasets/ppe-construction-safety-v1 --fix-empty
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

SPLITS = ("train", "valid", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def md5_file(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def load_names(data_yaml: Path) -> dict[int, str]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def plot_class_balance(
    dataset_name: str,
    names: dict[int, str],
    class_counts: dict[str, Counter],
    out_png: Path,
) -> None:
    cls_ids = sorted(names.keys())
    cls_labels = [f"{i}: {names[i]}" for i in cls_ids]
    x = np.arange(len(cls_ids))
    width = 0.26

    train_vals = [class_counts["train"][i] for i in cls_ids]
    val_vals = [class_counts["valid"][i] for i in cls_ids]
    test_vals = [class_counts["test"][i] for i in cls_ids]

    fig, ax = plt.subplots(figsize=(max(10, len(cls_ids) * 1.6), 5.5), dpi=150)
    b1 = ax.bar(x - width, train_vals, width, label="train", color="#06B6D4")
    b2 = ax.bar(x, val_vals, width, label="valid", color="#10B981")
    b3 = ax.bar(x + width, test_vals, width, label="test", color="#F59E0B")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(
                    f"{int(h):,}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=45 if len(cls_ids) > 5 else 0,
                )

    max_v = max(train_vals) if train_vals else 1
    min_v = max(min(train_vals), 1) if train_vals else 1
    imbalance = max_v / min_v

    ax.set_title(
        f"Phân bố số lượng Bounding Box theo lớp — {dataset_name} (Train Imbalance: {imbalance:.2f}x)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Lớp đối tượng (Class ID: Name)")
    ax.set_ylabel("Số lượng Bounding Box")
    ax.set_xticks(x)
    ax.set_xticklabels(cls_labels, rotation=15, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def inspect_dataset(dataset_dir: Path, out_dir: Path, fix_empty: bool = False) -> dict:
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Không tìm thấy {data_yaml}")

    names = load_names(data_yaml)
    corrupt_images: list[tuple[str, Path]] = []
    missing_labels: dict[str, list[Path]] = defaultdict(list)
    orphan_labels: dict[str, list[Path]] = defaultdict(list)
    empty_labels: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    invalid_lines: list[tuple[str, str, int, str]] = []
    out_of_bounds: list[tuple[str, str, int]] = []
    hash_to_files: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    class_counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
    overview: list[dict] = []

    for split in SPLITS:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS) if img_dir.exists() else []
        labels = sorted(p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt") if lbl_dir.exists() else []

        img_map = {p.stem: p for p in images}
        lbl_map = {p.stem: p for p in labels}

        for stem in sorted(set(img_map) - set(lbl_map)):
            missing_labels[split].append(img_map[stem])
        for stem in sorted(set(lbl_map) - set(img_map)):
            orphan_labels[split].append(lbl_map[stem])

        for stem, img_path in img_map.items():
            # Fast image integrity check
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception:
                corrupt_images.append((split, img_path))
                continue

            hash_to_files[md5_file(img_path)].append((split, img_path))

            lbl_path = lbl_map.get(stem)
            if lbl_path is None:
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels[split].append((img_path, lbl_path))
                continue

            for idx, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    invalid_lines.append((split, lbl_path.name, idx, f"Expected 5 cols, got {len(parts)}"))
                    continue
                try:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                except ValueError:
                    invalid_lines.append((split, lbl_path.name, idx, "Non-numeric value"))
                    continue

                if cls_id not in names:
                    invalid_lines.append((split, lbl_path.name, idx, f"Invalid class_id={cls_id}"))
                    continue

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    out_of_bounds.append((split, lbl_path.name, idx))

                class_counts[split][cls_id] += 1

        overview.append({
            "split": split,
            "images": len(images),
            "labels": len(labels),
            "missing_labels": len(missing_labels[split]),
            "orphan_labels": len(orphan_labels[split]),
            "empty_labels": len(empty_labels[split]),
        })

    # Optional cleanup of empty label pairs (if requested to satisfy strict DoD)
    removed_empty = 0
    if fix_empty:
        for split, pairs in empty_labels.items():
            for img_path, lbl_path in pairs:
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                removed_empty += 1

    exact_dups = {h: fs for h, fs in hash_to_files.items() if len(fs) > 1}
    cross_split_leaks = {h: fs for h, fs in exact_dups.items() if len({s for s, _ in fs}) > 1}

    chart_path = out_dir / f"{dataset_dir.name}_class_balance.png"
    plot_class_balance(dataset_dir.name, names, class_counts, chart_path)

    train_vals = [class_counts["train"][i] for i in sorted(names.keys())]
    imbalance_ratio = round((max(train_vals) / max(min(train_vals), 1)), 2) if train_vals else 0.0
    total_empty = sum(len(v) for v in empty_labels.values())

    report = {
        "dataset": dataset_dir.name,
        "nc": len(names),
        "names": names,
        "overview": overview,
        "integrity": {
            "corrupt_images": len(corrupt_images),
            "invalid_label_lines": len(invalid_lines),
            "out_of_bounds_lines": len(out_of_bounds),
            "empty_label_files": total_empty,
            "removed_empty_pairs": removed_empty,
            "exact_duplicate_groups": len(exact_dups),
            "cross_split_leakage_groups": len(cross_split_leaks),
        },
        "class_counts": {s: {str(k): int(class_counts[s][k]) for k in sorted(names.keys())} for s in SPLITS},
        "train_imbalance_ratio": imbalance_ratio,
        "chart_path": chart_path.as_posix(),
    }

    report_path = out_dir / f"{dataset_dir.name}_check_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n================ {dataset_dir.name} ================")
    for row in overview:
        print(f"  {row['split']:5s} | imgs={row['images']:6,d} | lbls={row['labels']:6,d} | empty={row['empty_labels']} | missing={row['missing_labels']} | orphan={row['orphan_labels']}")
    print(f"  Corrupt images    : {len(corrupt_images)}")
    print(f"  Invalid YOLO lines: {len(invalid_lines)} | Out-of-bounds: {len(out_of_bounds)}")
    print(f"  MD5 dup groups    : {len(exact_dups)} | Cross-split leaks: {len(cross_split_leaks)}")
    print(f"  Train Imbalance   : {imbalance_ratio:.2f}x")
    if fix_empty:
        print(f"  Removed empty pairs: {removed_empty}")
    print(f"  Chart saved       : {chart_path}")
    print(f"  Report saved      : {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra toàn vẹn & phân bố lớp cho YOLO dataset.")
    parser.add_argument("--dataset", type=Path, required=True, help="Đường dẫn thư mục dataset chứa data.yaml")
    parser.add_argument("--out-dir", type=Path, default=Path("reports/eda"), help="Thư mục lưu biểu đồ và báo cáo")
    parser.add_argument("--fix-empty", action="store_true", help="Xóa các cặp ảnh/nhãn có file nhãn rỗng")
    args = parser.parse_args()

    inspect_dataset(args.dataset, args.out_dir, fix_empty=args.fix_empty)


if __name__ == "__main__":
    main()
