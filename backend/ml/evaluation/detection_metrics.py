"""
COCO-Style Object Detection Evaluation Metrics (Pure NumPy, Deterministic).

Computes:
- Pairwise IoU in [x1, y1, x2, y2] pixel coordinates
- 101-point interpolated AP@0.50, AP@0.75, and mAP@0.50:0.95 (step 0.05)
- Per-category Precision, Recall, F1, TP, FP, FN at an operating score threshold
- Confusion Matrix including background (unmatched predictions / missed GT)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

COCO_IOU_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU matrix of shape (N, M) for xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return np.where(union > 0.0, inter_area / union, 0.0)


def _compute_ap_for_class(
    gt_by_image: Dict[int, np.ndarray],
    preds: List[Tuple[int, float, List[float]]],
    iou_threshold: float,
) -> float:
    """Compute COCO 101-point interpolated AP for one class at one IoU threshold."""
    total_gt = sum(len(boxes) for boxes in gt_by_image.values())
    if total_gt == 0:
        return float("nan")
    if not preds:
        return 0.0

    # Sort predictions globally by descending confidence score
    preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)
    matched: Dict[int, np.ndarray] = {
        img_id: np.zeros(len(boxes), dtype=bool)
        for img_id, boxes in gt_by_image.items()
    }

    tp = np.zeros(len(preds_sorted), dtype=np.float64)
    fp = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, (img_id, _score, box) in enumerate(preds_sorted):
        gt_boxes = gt_by_image.get(img_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = compute_iou_matrix(np.asarray([box], dtype=np.float64), gt_boxes)[0]
        # Greedy match highest IoU unmatched GT box
        order = np.argsort(-ious)
        best_gt = -1
        for g_idx in order:
            if ious[g_idx] < iou_threshold:
                break
            if not matched[img_id][g_idx]:
                best_gt = int(g_idx)
                break

        if best_gt >= 0:
            matched[img_id][best_gt] = True
            tp[idx] = 1.0
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Monotonic precision envelope
    for i in range(len(precisions) - 2, -1, -1):
        if precisions[i] < precisions[i + 1]:
            precisions[i] = precisions[i + 1]

    # 101-point COCO interpolation
    interp_prec = np.zeros_like(RECALL_POINTS)
    for r_i, r_thr in enumerate(RECALL_POINTS):
        valid = precisions[recalls >= r_thr]
        interp_prec[r_i] = float(valid.max()) if len(valid) > 0 else 0.0

    return float(np.mean(interp_prec))


def evaluate_detections(
    *,
    class_names: Sequence[str],
    ground_truths: Dict[int, List[Tuple[str, List[float]]]],
    predictions: Dict[int, List[Tuple[str, float, List[float]]]],
    op_score_threshold: float = 0.50,
    op_iou_threshold: float = 0.50,
    include_confusion_matrix: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate object detection predictions against ground truth.

    Args:
        class_names: ordered list of target class labels.
        ground_truths: image_id -> list of (class_name, [x1, y1, x2, y2]).
        predictions: image_id -> list of (class_name, score, [x1, y1, x2, y2])
                     (should include low-score predictions >= 0.05 for accurate mAP).
        op_score_threshold: score threshold for operating Precision/Recall/F1/Confusion Matrix.
        op_iou_threshold: IoU threshold for operating Precision/Recall/F1/Confusion Matrix.
    """
    class_set = set(class_names)

    # Organize GT and predictions per class
    gt_per_class: Dict[str, Dict[int, List[List[float]]]] = {c: defaultdict(list) for c in class_names}
    preds_per_class: Dict[str, List[Tuple[int, float, List[float]]]] = {c: [] for c in class_names}

    for img_id, items in ground_truths.items():
        for cname, box in items:
            if cname in class_set:
                gt_per_class[cname][img_id].append(box)

    for img_id, items in predictions.items():
        for cname, score, box in items:
            if cname in class_set:
                preds_per_class[cname].append((img_id, float(score), box))

    per_category: Dict[str, Dict[str, Any]] = {}
    ap50_values: List[float] = []
    ap75_values: List[float] = []
    map50_95_values: List[float] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cname in class_names:
        gt_np = {
            img_id: np.asarray(boxes, dtype=np.float64)
            for img_id, boxes in gt_per_class[cname].items()
        }
        gt_count = sum(len(b) for b in gt_np.values())
        cls_preds_all = preds_per_class[cname]

        if gt_count > 0:
            aps = [
                _compute_ap_for_class(gt_np, cls_preds_all, iou_thr)
                for iou_thr in COCO_IOU_THRESHOLDS
            ]
            ap50 = aps[0]
            ap75 = aps[5]
            ap_50_95 = float(np.mean(aps))
            ap50_values.append(ap50)
            ap75_values.append(ap75)
            map50_95_values.append(ap_50_95)
        else:
            ap50 = None
            ap75 = None
            ap_50_95 = None

        # Operating-point Precision / Recall / F1 at op_score_threshold
        op_preds = [p for p in cls_preds_all if p[1] >= op_score_threshold]
        op_preds_sorted = sorted(op_preds, key=lambda x: x[1], reverse=True)
        matched = {img_id: np.zeros(len(b), dtype=bool) for img_id, b in gt_np.items()}
        tp_c = 0
        fp_c = 0
        for img_id, _sc, box in op_preds_sorted:
            gt_b = gt_np.get(img_id)
            if gt_b is None or len(gt_b) == 0:
                fp_c += 1
                continue
            ious = compute_iou_matrix(np.asarray([box], dtype=np.float64), gt_b)[0]
            best = -1
            for g_idx in np.argsort(-ious):
                if ious[g_idx] < op_iou_threshold:
                    break
                if not matched[img_id][g_idx]:
                    best = int(g_idx)
                    break
            if best >= 0:
                matched[img_id][best] = True
                tp_c += 1
            else:
                fp_c += 1

        fn_c = gt_count - tp_c
        prec_c = tp_c / float(tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        rec_c = tp_c / float(gt_count) if gt_count > 0 else 0.0
        f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0

        total_tp += tp_c
        total_fp += fp_c
        total_fn += fn_c

        per_category[cname] = {
            "gt_count": gt_count,
            "pred_count_at_op_thresh": len(op_preds),
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "precision": round(prec_c, 4),
            "recall": round(rec_c, 4),
            "f1": round(f1_c, 4),
            "ap_50": round(ap50, 4) if ap50 is not None else None,
            "ap_75": round(ap75, 4) if ap75 is not None else None,
            "ap_50_95": round(ap_50_95, 4) if ap_50_95 is not None else None,
        }

    micro_prec = total_tp / float(total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_rec = total_tp / float(total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2.0 * micro_prec * micro_rec / (micro_prec + micro_rec)
        if (micro_prec + micro_rec) > 0
        else 0.0
    )

    valid_cats = [v for v in per_category.values() if v["gt_count"] > 0]
    macro_prec = float(np.mean([v["precision"] for v in valid_cats])) if valid_cats else 0.0
    macro_rec = float(np.mean([v["recall"] for v in valid_cats])) if valid_cats else 0.0
    macro_f1 = float(np.mean([v["f1"] for v in valid_cats])) if valid_cats else 0.0

    result: Dict[str, Any] = {
        "operating_score_threshold": op_score_threshold,
        "operating_iou_threshold": op_iou_threshold,
        "num_classes_with_gt": len(valid_cats),
        "map_50": round(float(np.mean(ap50_values)), 4) if ap50_values else 0.0,
        "map_75": round(float(np.mean(ap75_values)), 4) if ap75_values else 0.0,
        "map_50_95": round(float(np.mean(map50_95_values)), 4) if map50_95_values else 0.0,
        "micro_precision": round(micro_prec, 4),
        "micro_recall": round(micro_rec, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "per_category": per_category,
    }

    if include_confusion_matrix:
        labels = list(class_names) + ["background"]
        idx_map = {lbl: i for i, lbl in enumerate(labels)}
        bg_idx = idx_map["background"]
        cm = np.zeros((len(labels), len(labels)), dtype=int)

        all_img_ids = set(ground_truths.keys()) | set(predictions.keys())
        for img_id in all_img_ids:
            gts = [(c, b) for c, b in ground_truths.get(img_id, []) if c in class_set]
            prs = [
                (c, s, b)
                for c, s, b in predictions.get(img_id, [])
                if c in class_set and s >= op_score_threshold
            ]
            prs.sort(key=lambda x: x[1], reverse=True)

            gt_matched = [False] * len(gts)
            gt_boxes_arr = np.asarray([b for _, b in gts], dtype=np.float64) if gts else np.zeros((0, 4))

            for pred_cls, _sc, pred_box in prs:
                if len(gts) == 0:
                    cm[bg_idx, idx_map[pred_cls]] += 1
                    continue
                ious = compute_iou_matrix(np.asarray([pred_box], dtype=np.float64), gt_boxes_arr)[0]
                best_gt = -1
                for g_i in np.argsort(-ious):
                    if ious[g_i] < op_iou_threshold:
                        break
                    if not gt_matched[g_i]:
                        best_gt = int(g_i)
                        break
                if best_gt >= 0:
                    gt_matched[best_gt] = True
                    cm[idx_map[gts[best_gt][0]], idx_map[pred_cls]] += 1
                else:
                    cm[bg_idx, idx_map[pred_cls]] += 1

            for g_i, was_matched in enumerate(gt_matched):
                if not was_matched:
                    cm[idx_map[gts[g_i][0]], bg_idx] += 1

        result["confusion_matrix"] = {
            "labels": labels,
            "rows_are": "ground_truth",
            "cols_are": "predicted",
            "matrix": cm.tolist(),
        }

    return result
