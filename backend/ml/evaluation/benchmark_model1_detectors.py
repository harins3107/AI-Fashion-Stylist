"""
Stage 3 — Standalone CPU Benchmark Script for Model 1 Pretrained Garment Detectors.

Evaluates ONE model per process execution so RAM measurements are isolated and
two large models are never loaded simultaneously.

Usage:
  .\.venv\Scripts\python.exe -m backend.ml.evaluation.benchmark_model1_detectors --model yolos_fashionpedia --max-samples 300
  .\.venv\Scripts\python.exe -m backend.ml.evaluation.benchmark_model1_detectors --model yainage90_fashion_det --max-samples 300
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
from huggingface_hub import HfApi
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from backend.ml.datasets.fashionpedia_val import (
    CANONICAL_7_CLASSES,
    FASHIONPEDIA_46_LABELS,
    FASHIONPEDIA_ID_TO_CANONICAL_7,
    YAINAGE90_LABEL_TO_CANONICAL_7,
    load_fashionpedia_val_samples,
)
from backend.ml.evaluation.detection_metrics import evaluate_detections
from backend.ml.resource_guard import assert_sufficient_resources, capture_resource_snapshot

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "yolos_fashionpedia": {
        "repo_id": "valentinafeve/yolos-fashionpedia",
        "display_name": "YOLOS-Fashionpedia (46-class)",
        "license": "MIT (weights & fine-tuning code); base HustVL YOLOS-small (Apache-2.0)",
        "training_datasets": ["detection-datasets/fashionpedia (CC BY 4.0 annotations)"],
        "supports_46_native": True,
    },
    "yainage90_fashion_det": {
        "repo_id": "yainage90/fashion-object-detection",
        "display_name": "Conditional-DETR Fashion Detector (7-class)",
        "license": "MIT (weights & repo); base Microsoft Conditional-DETR-ResNet-50 (Apache-2.0)",
        "training_datasets": [
            "Fashionpedia (CC BY 4.0 annotations)",
            "ModaNet / PaperDoll (research-oriented image provenance caveat)",
        ],
        "supports_46_native": False,
    },
}


def _get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**2)


def _fetch_model_weight_size_mb(repo_id: str) -> Tuple[float, str]:
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    weight_bytes = sum(
        (s.size or 0)
        for s in (info.siblings or [])
        if s.rfilename.endswith((".bin", ".safetensors", ".pt"))
    )
    sha = info.sha[:12] if info.sha else "unknown"
    return round(weight_bytes / (1024**2), 2), sha


def run_benchmark(
    *,
    model_key: str,
    max_samples: int = 300,
    seed: int = 42,
    warmup: int = 5,
    eval_min_score: float = 0.05,
    op_threshold: float = 0.50,
    output_dir: Path = Path("backend/ml/evaluation/reports"),
) -> Dict[str, Any]:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key '{model_key}'. Choose from {list(MODEL_REGISTRY)}")

    meta = MODEL_REGISTRY[model_key]
    repo_id = meta["repo_id"]

    # 1. Pre-flight resource guard
    res_before = assert_sufficient_resources(min_free_disk_gb=15.0, min_available_ram_gb=2.0)
    rss_before_load = _get_rss_mb()

    # 2. Load deterministic Fashionpedia validation samples
    samples, ds_stats = load_fashionpedia_val_samples(max_samples=max_samples, seed=seed)
    rss_after_data = _get_rss_mb()

    weight_size_mib, commit_sha = _fetch_model_weight_size_mb(repo_id)

    # 3. Download & load single model onto CPU
    t_load0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(repo_id)
    model = AutoModelForObjectDetection.from_pretrained(repo_id)
    model.eval()
    model.to("cpu")
    load_time_s = round(time.perf_counter() - t_load0, 2)

    param_count = int(sum(p.numel() for p in model.parameters()))
    rss_after_load = _get_rss_mb()
    peak_rss_mb = rss_after_load

    id2label: Dict[int, str] = {int(k): str(v) for k, v in model.config.id2label.items()}

    # 4. Warmup passes (not counted in latency metrics)
    with torch.no_grad():
        for i in range(min(warmup, len(samples))):
            img = samples[i].load_pil_rgb()
            inputs = processor(images=img, return_tensors="pt")
            outputs = model(**inputs)
            _ = processor.post_process_object_detection(
                outputs, threshold=eval_min_score, target_sizes=torch.tensor([[img.height, img.width]])
            )
            peak_rss_mb = max(peak_rss_mb, _get_rss_mb())

    # 5. Full timed evaluation loop
    gt_canonical_7: Dict[int, List[Tuple[str, List[float]]]] = {}
    pred_canonical_7: Dict[int, List[Tuple[str, float, List[float]]]] = {}

    gt_native_46: Dict[int, List[Tuple[str, List[float]]]] = {}
    pred_native_46: Dict[int, List[Tuple[str, float, List[float]]]] = {}

    latencies_ms: List[float] = []
    t_eval_start = time.perf_counter()

    with torch.no_grad():
        for idx, sample in enumerate(samples):
            img = sample.load_pil_rgb()
            target_sizes = torch.tensor([[img.height, img.width]])

            t0 = time.perf_counter()
            inputs = processor(images=img, return_tensors="pt")
            outputs = model(**inputs)
            processed = processor.post_process_object_detection(
                outputs, threshold=eval_min_score, target_sizes=target_sizes
            )[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            if idx % 20 == 0:
                peak_rss_mb = max(peak_rss_mb, _get_rss_mb())

            # Ground truth
            gt_canonical_7[sample.image_id] = list(zip(sample.gt_labels_7, sample.gt_boxes_7))
            if meta["supports_46_native"]:
                gt_native_46[sample.image_id] = [
                    (FASHIONPEDIA_46_LABELS[cid], box)
                    for cid, box in zip(sample.gt_labels_46, sample.gt_boxes_46)
                    if 0 <= cid < len(FASHIONPEDIA_46_LABELS)
                ]

            # Predictions
            scores = processed["scores"].cpu().numpy()
            labels = processed["labels"].cpu().numpy()
            boxes = processed["boxes"].cpu().numpy()

            c7_preds: List[Tuple[str, float, List[float]]] = []
            c46_preds: List[Tuple[str, float, List[float]]] = []

            for sc, lbl_id, box in zip(scores, labels, boxes):
                sc_f = float(sc)
                lid = int(lbl_id)
                box_l = [float(x) for x in box.tolist()]
                if box_l[2] <= box_l[0] or box_l[3] <= box_l[1]:
                    continue

                if model_key == "yolos_fashionpedia":
                    if 0 <= lid < len(FASHIONPEDIA_46_LABELS):
                        c46_preds.append((FASHIONPEDIA_46_LABELS[lid], sc_f, box_l))
                    mapped = FASHIONPEDIA_ID_TO_CANONICAL_7.get(lid)
                    if mapped is not None:
                        c7_preds.append((mapped, sc_f, box_l))
                else:
                    raw_name = id2label.get(lid, "").strip().lower()
                    mapped = YAINAGE90_LABEL_TO_CANONICAL_7.get(raw_name)
                    if mapped is not None:
                        c7_preds.append((mapped, sc_f, box_l))

            pred_canonical_7[sample.image_id] = c7_preds
            if meta["supports_46_native"]:
                pred_native_46[sample.image_id] = c46_preds

            if (idx + 1) % 50 == 0 or (idx + 1) == len(samples):
                print(
                    f"[{model_key}] {idx + 1}/{len(samples)} images | "
                    f"mean={np.mean(latencies_ms):.1f}ms | peak_rss={peak_rss_mb:.1f}MB",
                    flush=True,
                )

    total_eval_s = round(time.perf_counter() - t_eval_start, 2)
    peak_rss_mb = max(peak_rss_mb, _get_rss_mb())
    res_after = capture_resource_snapshot()

    # 6. Compute COCO-style metrics (canonical 7-class apples-to-apples + threshold sweep)
    canonical_7_op50 = evaluate_detections(
        class_names=CANONICAL_7_CLASSES,
        ground_truths=gt_canonical_7,
        predictions=pred_canonical_7,
        op_score_threshold=op_threshold,
        op_iou_threshold=0.50,
        include_confusion_matrix=True,
    )
    canonical_7_op30 = evaluate_detections(
        class_names=CANONICAL_7_CLASSES,
        ground_truths=gt_canonical_7,
        predictions=pred_canonical_7,
        op_score_threshold=0.30,
        op_iou_threshold=0.50,
        include_confusion_matrix=False,
    )
    canonical_7_op70 = evaluate_detections(
        class_names=CANONICAL_7_CLASSES,
        ground_truths=gt_canonical_7,
        predictions=pred_canonical_7,
        op_score_threshold=0.70,
        op_iou_threshold=0.50,
        include_confusion_matrix=False,
    )

    native_46_eval = None
    if meta["supports_46_native"]:
        native_46_eval = evaluate_detections(
            class_names=FASHIONPEDIA_46_LABELS,
            ground_truths=gt_native_46,
            predictions=pred_native_46,
            op_score_threshold=op_threshold,
            op_iou_threshold=0.50,
            include_confusion_matrix=False,
        )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    report: Dict[str, Any] = {
        "benchmark_stage": "stage_3_model_1_garment_detector",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": model_key,
        "repo_id": repo_id,
        "commit_sha": commit_sha,
        "display_name": meta["display_name"],
        "license": meta["license"],
        "training_datasets": meta["training_datasets"],
        "architecture": str(model.config.model_type),
        "num_model_classes": len(id2label),
        "weight_size_mib": weight_size_mib,
        "parameter_count": param_count,
        "load_time_seconds": load_time_s,
        "device": "cpu",
        "seed": seed,
        "dataset": {
            "repo_id": "detection-datasets/fashionpedia",
            "split": "val",
            "license": "CC BY 4.0 (annotations/ontology; third-party stock image terms)",
            **ds_stats,
        },
        "latency_ms": {
            "warmup_images": warmup,
            "timed_images": len(latencies_ms),
            "total_eval_seconds": total_eval_s,
            "mean": round(float(np.mean(lat_arr)), 2),
            "median_p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
            "min": round(float(np.min(lat_arr)), 2),
            "max": round(float(np.max(lat_arr)), 2),
            "throughput_fps": round(len(latencies_ms) / max(0.001, total_eval_s), 2),
        },
        "memory_and_disk": {
            "rss_before_load_mb": round(rss_before_load, 1),
            "rss_after_data_mb": round(rss_after_data, 1),
            "rss_after_model_load_mb": round(rss_after_load, 1),
            "peak_rss_mb": round(peak_rss_mb, 1),
            "model_ram_delta_mb": round(peak_rss_mb - rss_after_data, 1),
            "disk_free_before_gb": res_before.disk_free_gb,
            "disk_free_after_gb": res_after.disk_free_gb,
            "ram_available_after_gb": res_after.ram_available_gb,
        },
        "canonical_7_evaluation": canonical_7_op50,
        "canonical_7_threshold_sweep": {
            "0.30": {
                "micro_precision": canonical_7_op30["micro_precision"],
                "micro_recall": canonical_7_op30["micro_recall"],
                "micro_f1": canonical_7_op30["micro_f1"],
            },
            "0.50": {
                "micro_precision": canonical_7_op50["micro_precision"],
                "micro_recall": canonical_7_op50["micro_recall"],
                "micro_f1": canonical_7_op50["micro_f1"],
            },
            "0.70": {
                "micro_precision": canonical_7_op70["micro_precision"],
                "micro_recall": canonical_7_op70["micro_recall"],
                "micro_f1": canonical_7_op70["micro_f1"],
            },
        },
        "native_46_evaluation": native_46_eval,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"model1_{model_key}_n{len(samples)}_seed{seed}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_path}", flush=True)
    print(
        f"SUMMARY [{model_key}]: mAP@50={canonical_7_op50['map_50']} | "
        f"mAP@50:95={canonical_7_op50['map_50_95']} | "
        f"Micro P/R/F1@0.50={canonical_7_op50['micro_precision']}/"
        f"{canonical_7_op50['micro_recall']}/{canonical_7_op50['micro_f1']} | "
        f"Mean={report['latency_ms']['mean']}ms | P95={report['latency_ms']['p95']}ms | "
        f"PeakRSS={report['memory_and_disk']['peak_rss_mb']}MB",
        flush=True,
    )

    del model, processor
    gc.collect()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Model 1 pretrained fashion detectors on Fashionpedia val.")
    parser.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--max-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--op-threshold", type=float, default=0.50)
    args = parser.parse_args()

    run_benchmark(
        model_key=args.model,
        max_samples=args.max_samples,
        seed=args.seed,
        warmup=args.warmup,
        op_threshold=args.op_threshold,
    )


if __name__ == "__main__":
    main()
