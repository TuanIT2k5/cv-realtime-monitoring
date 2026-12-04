"""Script đánh giá mô hình trên tập Test & Phân tích lỗi (Error Analysis) — Sprint 2 (T2.2).

Tính toán:
  - Toàn cục & theo từng lớp: mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1
  - Confusion Matrix (raw & normalized)
  - Error Analysis: quét toàn bộ tập Test, đối khớp IoU >= 0.5 để thống kê False Negatives (bỏ sót)
    & False Positives (báo nhầm) theo lớp, đồng thời vẽ lưới ảnh các mẫu dự đoán sai điển hình.

Xuất báo cáo vào `reports/evaluation/<name>/`:
  - evaluation_metrics.json
  - EVALUATION_REPORT.md
  - confusion_matrix.png & confusion_matrix_normalized.png
  - error_analysis_grid.png

Cách chạy (từ thư mục gốc cv-realtime-monitoring/):
    python backend/scripts/evaluate.py --weights weights/yolo11s_ppe_best.pt --data data/datasets/ppe-construction-safety-v1/data.yaml --name ppe_test_eval
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Tính ma trận IoU giữa boxes1 (N, 4) và boxes2 (M, 4) ở dạng xyxy."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    return inter / union


def load_gt_boxes(lbl_path: Path, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Đọc nhãn YOLO .txt và quy đổi sang xyxy pixel."""
    if not lbl_path.is_file():
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=int)
    boxes, classes = [], []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        boxes.append([x1, y1, x2, y2])
        classes.append(cid)
    if not boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=int)
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes, dtype=int)


def run_error_analysis(
    model: YOLO,
    data_yaml: Path,
    split: str,
    names: dict[int, str],
    out_dir: Path,
    conf: float = 0.35,
    iou_match: float = 0.50,
    imgsz: int = 640,
    max_grid_samples: int = 9,
) -> dict:
    """Quét tập Test để tìm False Negatives (bỏ sót) & False Positives (báo nhầm) và vẽ lưới trực quan."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_dir = Path(cfg["path"])
    split_key = "val" if split == "val" else split
    img_dir = base_dir / cfg[split_key]
    lbl_dir = img_dir.parent / "labels"

    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    fn_by_class: Counter[str] = Counter()
    fp_by_class: Counter[str] = Counter()
    error_samples: list[dict] = []

    device = "0" if torch.cuda.is_available() else "cpu"

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes, gt_cls = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)

        res = model.predict(source=img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            pred_cls = res.boxes.cls.cpu().numpy().astype(int)
            pred_conf = res.boxes.conf.cpu().numpy().astype(np.float32)
        else:
            pred_boxes = np.empty((0, 4), dtype=np.float32)
            pred_cls = np.empty((0,), dtype=int)
            pred_conf = np.empty((0,), dtype=np.float32)

        iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)
        matched_gt = set()
        matched_pred = set()

        # Greedy matching theo cùng class và IoU >= iou_match
        if iou_mat.size > 0:
            pairs = []
            for gi in range(len(gt_cls)):
                for pi in range(len(pred_cls)):
                    if gt_cls[gi] == pred_cls[pi] and iou_mat[gi, pi] >= iou_match:
                        pairs.append((float(iou_mat[gi, pi]), gi, pi))
            pairs.sort(reverse=True)
            for _, gi, pi in pairs:
                if gi not in matched_gt and pi not in matched_pred:
                    matched_gt.add(gi)
                    matched_pred.add(pi)

        missed_gt_idx = [i for i in range(len(gt_cls)) if i not in matched_gt]
        false_pred_idx = [i for i in range(len(pred_cls)) if i not in matched_pred]

        for gi in missed_gt_idx:
            fn_by_class[names[int(gt_cls[gi])]] += 1
        for pi in false_pred_idx:
            fp_by_class[names[int(pred_cls[pi])]] += 1

        if missed_gt_idx or false_pred_idx:
            # Ưu tiên cao các mẫu bỏ sót lớp vi phạm (Non-Helmet / NO-Hardhat) để trực quan hóa
            has_violation_fn = any(
                names[int(gt_cls[gi])].lower() in ("non-helmet", "no-hardhat", "bare-arms")
                for gi in missed_gt_idx
            )
            score = (10 if has_violation_fn else 0) + len(missed_gt_idx) * 2 + len(false_pred_idx)
            error_samples.append({
                "img_path": img_path,
                "score": score,
                "missed_gt": [(gt_boxes[i], int(gt_cls[i])) for i in missed_gt_idx],
                "false_pred": [(pred_boxes[i], int(pred_cls[i]), float(pred_conf[i])) for i in false_pred_idx],
            })

    # Sắp xếp lấy top mẫu sai tiêu biểu nhất để vẽ lưới 3x3
    error_samples.sort(key=lambda x: x["score"], reverse=True)
    top_samples = error_samples[:max_grid_samples]

    grid_path = out_dir / "error_analysis_grid.png"
    if top_samples:
        cols = 3
        rows = (len(top_samples) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(16, 5.2 * rows), dpi=130)
        axes_flat = np.atleast_1d(axes).ravel()
        for ax in axes_flat:
            ax.axis("off")

        for ax, sample in zip(axes_flat, top_samples):
            vis = cv2.cvtColor(cv2.imread(str(sample["img_path"])), cv2.COLOR_BGR2RGB)
            # Xanh lá = Ground Truth bị bỏ sót (FN), Đỏ = Dự đoán sai (FP)
            for box, cid in sample["missed_gt"]:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (16, 185, 129), 3)
                cv2.putText(vis, f"FN:{names[cid]}", (x1, max(y1 - 6, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 185, 129), 2)
            for box, cid, sc in sample["false_pred"]:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (239, 68, 68), 3)
                cv2.putText(vis, f"FP:{names[cid]} {sc:.2f}", (x1, min(y2 + 16, vis.shape[0] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (239, 68, 68), 2)

            ax.imshow(vis)
            ax.set_title(
                f"{sample['img_path'].name[:28]} | FN={len(sample['missed_gt'])}, FP={len(sample['false_pred'])}",
                fontsize=9.5,
            )

        fig.suptitle(
            "Error Analysis trên tập Test — Xanh lá: FN (Bỏ sót GT) | Đỏ: FP (Báo nhầm)",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(grid_path)
        plt.close(fig)

    return {
        "total_test_images": len(images),
        "images_with_errors": len(error_samples),
        "conf_threshold": conf,
        "iou_match_threshold": iou_match,
        "total_fn": sum(fn_by_class.values()),
        "total_fp": sum(fp_by_class.values()),
        "fn_by_class": dict(fn_by_class.most_common()),
        "fp_by_class": dict(fp_by_class.most_common()),
        "error_grid_path": grid_path.as_posix() if grid_path.is_file() else None,
    }


def write_markdown_report(report: dict, md_path: Path) -> None:
    ov = report["overall_metrics"]
    ea = report["error_analysis"]
    dod = report["dod_check"]

    lines = [
        f"# Báo Cáo Đánh Giá Mô Hình (T2.2) — `{report['name']}`",
        "",
        f"- **Ngày đánh giá:** {report['timestamp']}",
        f"- **Trọng số:** `{report['weights']}` (`imgsz={report['imgsz']}`, split=`{report['split']}`)",
        f"- **Kiểm tra DoD:** mAP@0.5 ≥ 0.85: **{'PASS ✅' if dod['map50_pass'] else 'FAIL ❌'}** (`{ov['mAP50']:.4f}`) | "
        f"Recall lớp vi phạm (`{dod['violation_class']}`) ≥ 0.85: **{'PASS ✅' if dod['violation_recall_pass'] else 'FAIL ❌'}** (`{dod['violation_recall']}`)",
        "",
        "## 1. Chỉ số Tổng thể trên tập Test",
        "",
        "| Chỉ số | Giá trị | Mục tiêu DoD |",
        "| :--- | :---: | :---: |",
        f"| **mAP@0.5** | **`{ov['mAP50']:.4f}`** | `≥ 0.85` |",
        f"| **mAP@0.5:0.95** | **`{ov['mAP50_95']:.4f}`** | — |",
        f"| **Precision** | `{ov['precision']:.4f}` | Tránh báo động giả |",
        f"| **Recall** | `{ov['recall']:.4f}` | Tránh bỏ sót vi phạm |",
        f"| **F1-Score** | `{ov['f1']:.4f}` | — |",
        "",
        "## 2. Chỉ số Chi tiết theo từng Lớp (Per-Class Metrics)",
        "",
        "| Class ID | Tên lớp | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | FN (Bỏ sót) | FP (Báo nhầm) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["per_class_metrics"]:
        cname = row["class_name"]
        fn_c = ea["fn_by_class"].get(cname, 0)
        fp_c = ea["fp_by_class"].get(cname, 0)
        lines.append(
            f"| `{row['class_id']}` | `{cname}` | `{row['precision']:.4f}` | **{row['recall']:.4f}** | "
            f"**{row['mAP50']:.4f}** | `{row['mAP50_95']:.4f}` | {fn_c} | {fp_c} |"
        )

    lines.extend([
        "",
        "## 3. Phân tích lỗi (Error Analysis)",
        "",
        f"- Tổng số ảnh Test quét: **{ea['total_test_images']:,}** (số ảnh có ít nhất 1 lỗi FN/FP ở `conf={ea['conf_threshold']}`: **{ea['images_with_errors']:,}**).",
        f"- Tổng **False Negatives (bỏ sót):** `{ea['total_fn']}` | Tổng **False Positives (báo nhầm):** `{ea['total_fp']}`.",
        f"- Biểu đồ lưới mẫu lỗi: `{Path(ea['error_grid_path']).name if ea['error_grid_path'] else 'N/A'}`",
        "- Ma trận nhầm lẫn: `confusion_matrix.png` & `confusion_matrix_normalized.png`.",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_model(
    weights_path: Path,
    data_yaml: Path,
    name: str,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 8,
    conf_err: float = 0.35,
    violation_class: str = "Non-Helmet",
) -> dict:
    if not weights_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy weights: {weights_path}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {data_yaml}")

    out_dir = PROJECT_ROOT / "reports" / "evaluation" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    names = {int(k): str(v) for k, v in model.names.items()}

    # 1. Chạy đánh giá chuẩn Ultralytics trên tập Test (tính mAP, Precision, Recall & vẽ Confusion Matrix)
    val_res = model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=True,
        project=str(out_dir.resolve()),
        name="ultralytics_val",
        exist_ok=True,
        verbose=False,
    )

    val_dir = Path(val_res.save_dir)
    for fname in ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
        src = val_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    p_all = float(val_res.box.mp)
    r_all = float(val_res.box.mr)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    f1_all = (2 * p_all * r_all / (p_all + r_all)) if (p_all + r_all) > 0 else 0.0

    per_class = []
    violation_recall = None
    for idx, cid in enumerate(val_res.box.ap_class_index):
        cid_int = int(cid)
        cname = names[cid_int]
        p_c, r_c, ap50_c, ap_c = val_res.box.class_result(idx)
        per_class.append({
            "class_id": cid_int,
            "class_name": cname,
            "precision": round(float(p_c), 4),
            "recall": round(float(r_c), 4),
            "mAP50": round(float(ap50_c), 4),
            "mAP50_95": round(float(ap_c), 4),
        })
        if cname.lower() == violation_class.lower():
            violation_recall = round(float(r_c), 4)

    # 2. Chạy Error Analysis trực quan hóa các mẫu FN/FP
    error_analysis = run_error_analysis(
        model=model,
        data_yaml=data_yaml,
        split=split,
        names=names,
        out_dir=out_dir,
        conf=conf_err,
        imgsz=imgsz,
    )

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name": name,
        "weights": weights_path.as_posix(),
        "data_yaml": data_yaml.as_posix(),
        "split": split,
        "imgsz": imgsz,
        "overall_metrics": {
            "precision": round(p_all, 4),
            "recall": round(r_all, 4),
            "f1": round(f1_all, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        },
        "per_class_metrics": per_class,
        "error_analysis": error_analysis,
        "dod_check": {
            "map50_pass": map50 >= 0.85,
            "violation_class": violation_class,
            "violation_recall": violation_recall,
            "violation_recall_pass": (violation_recall is not None and violation_recall >= 0.85),
        },
    }

    json_path = out_dir / "evaluation_metrics.json"
    md_path = out_dir / "EVALUATION_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(report, md_path)

    print(f"\n=== T2.2 EVALUATION SUMMARY ({name} | split={split}) ===")
    print(f"  mAP@0.5      : {map50:.4f} ({'PASS >= 0.85' if map50 >= 0.85 else 'BELOW 0.85'})")
    print(f"  mAP@0.5:0.95 : {map50_95:.4f}")
    print(f"  Precision    : {p_all:.4f} | Recall: {r_all:.4f} | F1: {f1_all:.4f}")
    print(f"  {violation_class:12s} : Recall={violation_recall}")
    print(f"  Error Analysis: FN={error_analysis['total_fn']}, FP={error_analysis['total_fp']} across {error_analysis['images_with_errors']}/{error_analysis['total_test_images']} imgs")
    print(f"  Report MD    : {md_path}")
    print(f"  Error Grid   : {error_analysis['error_grid_path']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá mô hình YOLO trên tập Test & Error Analysis (T2.2).")
    parser.add_argument("--weights", type=Path, required=True, help="Đường dẫn weights .pt (ví dụ weights/yolo11s_ppe_best.pt)")
    parser.add_argument("--data", type=Path, required=True, help="Đường dẫn data.yaml")
    parser.add_argument("--name", type=str, default="ppe_test_eval", help="Tên thư mục lưu báo cáo trong reports/evaluation/")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--conf-err", type=float, default=0.35, help="Ngưỡng confidence cho bước Error Analysis")
    parser.add_argument("--violation-class", type=str, default="Non-Helmet", help="Tên lớp vi phạm cần kiểm tra Recall >= 0.85")
    args = parser.parse_args()

    evaluate_model(
        weights_path=args.weights,
        data_yaml=args.data,
        name=args.name,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf_err=args.conf_err,
        violation_class=args.violation_class,
    )


if __name__ == "__main__":
    main()
