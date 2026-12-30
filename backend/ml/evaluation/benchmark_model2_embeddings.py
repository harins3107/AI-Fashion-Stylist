"""
Stage 4 — Isolated Single-Runtime Benchmark for Model 2 Fashion Embedding Models.

Benchmarks ONE model runtime per process so RAM measurements are completely isolated
and two large models are never loaded simultaneously.

Supported runtimes:
  - fashion_clip_fp32   : patrickjohncyh/fashion-clip (MIT, PyTorch FP32 via transformers)
  - marqo_siglip_fp32   : Marqo/marqo-fashionSigLIP (Apache-2.0, official FP32 ONNX via onnxruntime)
  - marqo_siglip_int8   : Marqo/marqo-fashionSigLIP (Apache-2.0, official INT8 ONNX via onnxruntime)

Usage:
  .\.venv\Scripts\python.exe -m backend.ml.evaluation.benchmark_model2_embeddings --runtime fashion_clip_fp32
  .\.venv\Scripts\python.exe -m backend.ml.evaluation.benchmark_model2_embeddings --runtime marqo_siglip_fp32
  .\.venv\Scripts\python.exe -m backend.ml.evaluation.benchmark_model2_embeddings --runtime marqo_siglip_int8
"""

from __future__ import annotations

import argparse
import gc
import html
import json
import os
import string
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import psutil
import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from transformers import AutoTokenizer, CLIPModel, CLIPProcessor, SiglipImageProcessor

from backend.ml.datasets.stage4_retrieval_datasets import (
    load_indian_western_diagnostics,
    load_polyvore_wearable_outfits,
)
from backend.ml.evaluation.retrieval_metrics import (
    evaluate_diagnostic_retrieval,
    l2_normalize,
)
from backend.ml.resource_guard import assert_sufficient_resources, capture_resource_snapshot

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_PUNCT_TRANS = str.maketrans("", "", string.punctuation)


def _canonicalize_siglip_text(text: str) -> str:
    """Match Marqo/marqo-fashionSigLIP text canonicalization without requiring ftfy."""
    cleaned = html.unescape(html.unescape(str(text or "")))
    cleaned = cleaned.replace("_", " ").translate(_PUNCT_TRANS).lower()
    return " ".join(cleaned.split()).strip()


def _get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**2)


class _FashionCLIPEncoder:
    repo_id = "patrickjohncyh/fashion-clip"
    license_info = "MIT (patrickjohncyh/fashion-clip; CLIP ViT-B/32)"
    runtime_label = "PyTorch FP32 (transformers CLIPModel)"

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.processor = CLIPProcessor.from_pretrained(self.repo_id)
        self.model = CLIPModel.from_pretrained(self.repo_id).eval().to("cpu")
        self.load_time_s = round(time.perf_counter() - t0, 2)
        self.param_count = int(sum(p.numel() for p in self.model.parameters()))
        self.weight_size_mib = 577.12
        self.embed_dim = int(self.model.config.projection_dim)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=list(images), return_tensors="pt")
        with torch.no_grad():
            out = self.model.get_image_features(**inputs)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            arr = out.cpu().numpy().astype(np.float32)
        return l2_normalize(arr)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        inputs = self.processor(
            text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77
        )
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            arr = out.cpu().numpy().astype(np.float32)
        return l2_normalize(arr)


class _MarqoSigLIPOnnxEncoder:
    repo_id = "Marqo/marqo-fashionSigLIP"
    license_info = "Apache-2.0 (Marqo/marqo-fashionSigLIP; base ViT-B-16-SigLIP)"

    def __init__(self, *, quantized_int8: bool) -> None:
        self.quantized_int8 = quantized_int8
        self.runtime_label = (
            "ONNX Runtime INT8 (CPUExecutionProvider)"
            if quantized_int8
            else "ONNX Runtime FP32 (CPUExecutionProvider)"
        )
        v_file = "onnx/vision_model_int8.onnx" if quantized_int8 else "onnx/vision_model.onnx"
        t_file = "onnx/text_model_int8.onnx" if quantized_int8 else "onnx/text_model.onnx"

        t0 = time.perf_counter()
        v_path = hf_hub_download(self.repo_id, v_file)
        t_path = hf_hub_download(self.repo_id, t_file)
        self.weight_size_mib = round(
            (Path(v_path).stat().st_size + Path(t_path).stat().st_size) / (1024**2), 2
        )

        self.image_processor = SiglipImageProcessor.from_pretrained(self.repo_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo_id)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        self.vision_sess = ort.InferenceSession(
            v_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.text_sess = ort.InferenceSession(
            t_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.load_time_s = round(time.perf_counter() - t0, 2)
        self.param_count = None  # ONNX graph
        self.v_inputs = [inp.name for inp in self.vision_sess.get_inputs()]
        self.v_outputs = [out.name for out in self.vision_sess.get_outputs()]
        self.t_inputs = [inp.name for inp in self.text_sess.get_inputs()]
        self.t_outputs = [out.name for out in self.text_sess.get_outputs()]

        # Probe output index for pooled/projected embeddings
        self.v_out_idx = next(
            (i for i, n in enumerate(self.v_outputs) if "embed" in n or "pooler" in n), 0
        )
        self.t_out_idx = next(
            (i for i, n in enumerate(self.t_outputs) if "embed" in n or "pooler" in n), 0
        )
        self.embed_dim = 768

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        proc = self.image_processor(images=list(images), return_tensors="np")
        pv = proc["pixel_values"].astype(np.float32)
        feed = {self.v_inputs[0]: pv}
        out = self.vision_sess.run(None, feed)[self.v_out_idx]
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=1)
        self.embed_dim = int(arr.shape[-1])
        return l2_normalize(arr)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        canon = [_canonicalize_siglip_text(t) for t in texts]
        tok = self.tokenizer(
            canon,
            return_tensors="np",
            padding="max_length",
            truncation=True,
            max_length=64,
        )
        feed: Dict[str, np.ndarray] = {}
        for name in self.t_inputs:
            if name in tok:
                feed[name] = tok[name].astype(np.int64)
        out = self.text_sess.run(None, feed)[self.t_out_idx]
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=1)
        return l2_normalize(arr)


def _encode_in_batches(
    encoder_fn, items: Sequence[Any], batch_size: int = 16, on_progress=None
) -> Tuple[np.ndarray, float]:
    chunks: List[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        chunks.append(encoder_fn(batch))
        if on_progress:
            on_progress(min(start + batch_size, len(items)), len(items))
    elapsed = time.perf_counter() - t0
    return np.concatenate(chunks, axis=0), elapsed


def run_benchmark(
    *,
    runtime: str,
    seed: int = 42,
    batch_size: int = 16,
    single_latency_n: int = 60,
    warmup: int = 5,
) -> Dict[str, Any]:
    res_before = assert_sufficient_resources(min_free_disk_gb=15.0, min_available_ram_gb=2.0)
    rss_before = _get_rss_mb()

    # 1. Load datasets
    diag_samples, diag_stats = load_indian_western_diagnostics(seed=seed)
    poly_samples, poly_stats = load_polyvore_wearable_outfits(max_outfits=450, seed=seed)
    rss_after_data = _get_rss_mb()

    # 2. Load single model runtime
    if runtime == "fashion_clip_fp32":
        encoder: Any = _FashionCLIPEncoder()
    elif runtime == "marqo_siglip_fp32":
        encoder = _MarqoSigLIPOnnxEncoder(quantized_int8=False)
    elif runtime == "marqo_siglip_int8":
        encoder = _MarqoSigLIPOnnxEncoder(quantized_int8=True)
    else:
        raise ValueError(f"Unsupported runtime: {runtime}")

    api = HfApi()
    commit_sha = api.model_info(encoder.repo_id).sha[:12]
    rss_after_load = _get_rss_mb()
    peak_rss = rss_after_load

    # 3. Warmup + single-item CPU latency benchmark (realistic single upload / query latency)
    sample_imgs = [s.load_pil_rgb() for s in diag_samples[: warmup + single_latency_n]]
    sample_txts = [s.text_query for s in diag_samples[: warmup + single_latency_n]]

    for i in range(warmup):
        _ = encoder.encode_images([sample_imgs[i]])
        _ = encoder.encode_texts([sample_txts[i]])
    peak_rss = max(peak_rss, _get_rss_mb())

    single_img_ms: List[float] = []
    for img in sample_imgs[warmup:]:
        t0 = time.perf_counter()
        _ = encoder.encode_images([img])
        single_img_ms.append((time.perf_counter() - t0) * 1000.0)

    single_txt_ms: List[float] = []
    for txt in sample_txts[warmup:]:
        t0 = time.perf_counter()
        _ = encoder.encode_texts([txt])
        single_txt_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_rss = max(peak_rss, _get_rss_mb())

    # 4. Encode all 600 diagnostic images + display texts + attribute queries
    diag_pil = [s.load_pil_rgb() for s in diag_samples]
    diag_img_embeds, diag_img_s = _encode_in_batches(
        encoder.encode_images,
        diag_pil,
        batch_size=batch_size,
        on_progress=lambda d, tot: print(f"[{runtime}] diag images {d}/{tot}", flush=True) if d % 200 == 0 or d == tot else None,
    )
    peak_rss = max(peak_rss, _get_rss_mb())

    diag_disp_embeds, _ = _encode_in_batches(
        encoder.encode_texts, [s.display_name for s in diag_samples], batch_size=32
    )
    diag_attr_embeds, _ = _encode_in_batches(
        encoder.encode_texts, [s.text_query for s in diag_samples], batch_size=32
    )
    del diag_pil
    gc.collect()

    # 5. Evaluate diagnostic retrieval metrics (Indian Ethnic vs Western)
    retrieval_eval = evaluate_diagnostic_retrieval(
        img_embeds=diag_img_embeds,
        display_text_embeds=diag_disp_embeds,
        attr_text_embeds=diag_attr_embeds,
        domains=[s.domain for s in diag_samples],
        article_types=[s.article_type for s in diag_samples],
        base_colours=[s.base_colour for s in diag_samples],
    )

    # 6. Encode all 1,925 Polyvore wearable outfit items (images only; used for projection head)
    poly_pil = [s.load_pil_rgb() for s in poly_samples]
    poly_img_embeds, poly_img_s = _encode_in_batches(
        encoder.encode_images,
        poly_pil,
        batch_size=batch_size,
        on_progress=lambda d, tot: print(f"[{runtime}] polyvore images {d}/{tot} | rss={_get_rss_mb():.0f}MB", flush=True) if d % 400 == 0 or d == tot else None,
    )
    peak_rss = max(peak_rss, _get_rss_mb())
    del poly_pil
    gc.collect()

    # 7. Save extracted embeddings (.npz) for FP32 vs INT8 consistency & projection-head training
    emb_dir = Path("backend/ml/checkpoints/stage4_embeddings")
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_path = emb_dir / f"{runtime}_seed{seed}.npz"
    np.savez_compressed(
        emb_path,
        diag_img_embeds=diag_img_embeds.astype(np.float32),
        diag_disp_embeds=diag_disp_embeds.astype(np.float32),
        diag_attr_embeds=diag_attr_embeds.astype(np.float32),
        poly_img_embeds=poly_img_embeds.astype(np.float32),
    )

    res_after = capture_resource_snapshot()
    img_arr = np.asarray(single_img_ms, dtype=np.float64)
    txt_arr = np.asarray(single_txt_ms, dtype=np.float64)

    report: Dict[str, Any] = {
        "benchmark_stage": "stage_4_model_2_visual_matcher",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_key": runtime,
        "repo_id": encoder.repo_id,
        "commit_sha": commit_sha,
        "runtime_label": encoder.runtime_label,
        "license": encoder.license_info,
        "weight_size_mib": encoder.weight_size_mib,
        "parameter_count": encoder.param_count,
        "embedding_dim": encoder.embed_dim,
        "load_time_seconds": encoder.load_time_s,
        "device": "cpu",
        "seed": seed,
        "embeddings_file": str(emb_path),
        "datasets": {
            "indian_western_diagnostics": diag_stats,
            "polyvore_wearable_outfits": poly_stats,
        },
        "latency_ms": {
            "single_image": {
                "n": len(single_img_ms),
                "mean": round(float(np.mean(img_arr)), 2),
                "p50": round(float(np.percentile(img_arr, 50)), 2),
                "p95": round(float(np.percentile(img_arr, 95)), 2),
                "p99": round(float(np.percentile(img_arr, 99)), 2),
            },
            "single_text": {
                "n": len(single_txt_ms),
                "mean": round(float(np.mean(txt_arr)), 2),
                "p50": round(float(np.percentile(txt_arr, 50)), 2),
                "p95": round(float(np.percentile(txt_arr, 95)), 2),
            },
            "batch_image_ms_per_item": {
                "batch_size": batch_size,
                "diag_600_ms_per_img": round((diag_img_s / len(diag_samples)) * 1000.0, 2),
                "polyvore_1925_ms_per_img": round((poly_img_s / len(poly_samples)) * 1000.0, 2),
            },
        },
        "memory_and_disk": {
            "rss_before_mb": round(rss_before, 1),
            "rss_after_data_mb": round(rss_after_data, 1),
            "rss_after_load_mb": round(rss_after_load, 1),
            "peak_rss_mb": round(peak_rss, 1),
            "model_ram_delta_mb": round(peak_rss - rss_after_data, 1),
            "disk_free_before_gb": res_before.disk_free_gb,
            "disk_free_after_gb": res_after.disk_free_gb,
            "ram_available_after_gb": res_after.ram_available_gb,
        },
        "diagnostic_retrieval_metrics": retrieval_eval,
    }

    rep_dir = Path("backend/ml/evaluation/reports")
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"model2_{runtime}_seed{seed}.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    i2i_all = retrieval_eval["image_to_image_same_category"]["overall"]
    i2i_ind = retrieval_eval["image_to_image_same_category"]["indian_ethnic"]
    t2i_all = retrieval_eval["text_to_image_attribute_query"]["overall"]
    t2i_ind = retrieval_eval["text_to_image_attribute_query"]["indian_ethnic"]
    print(f"\nSaved report -> {rep_path}", flush=True)
    print(
        f"SUMMARY [{runtime}]: size={encoder.weight_size_mib}MiB | "
        f"single_img={report['latency_ms']['single_image']['mean']}ms (p95={report['latency_ms']['single_image']['p95']}ms) | "
        f"batch_img={report['latency_ms']['batch_image_ms_per_item']['diag_600_ms_per_img']}ms/img | "
        f"peak_rss={report['memory_and_disk']['peak_rss_mb']}MB | "
        f"I2I_Cat R@5(All/Ind)={i2i_all['recall@5']}/{i2i_ind['recall@5']} P@5={i2i_all['precision@5']}/{i2i_ind['precision@5']} | "
        f"T2I_Attr R@5(All/Ind)={t2i_all['recall@5']}/{t2i_ind['recall@5']}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Model 2 fashion embedding models sequentially on CPU.")
    parser.add_argument(
        "--runtime",
        required=True,
        choices=["fashion_clip_fp32", "marqo_siglip_fp32", "marqo_siglip_int8"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_benchmark(runtime=args.runtime, seed=args.seed, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
