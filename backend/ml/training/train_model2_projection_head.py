"""
Stage 4 — Polyvore Compatibility Projection Head Training & FP32/INT8 Consistency Audit.

Trains a lightweight CPU-only Compatibility Projection Head on FROZEN pretrained
fashion embeddings from strictly outfit-disjoint Polyvore splits (60% train / 20% val / 20% test).

Evaluates:
1. Exact FP32 vs INT8 ONNX embedding consistency (Marqo/marqo-fashionSigLIP).
2. Pretrained Cosine Similarity baseline vs. Trained Compatibility Projection Head
   across all 3 backbones on strictly held-out test outfits:
   - Pairwise Compatibility AUC-ROC & PR-AUC (with 95% bootstrap CIs)
   - 4-Choice Fill-In-The-Blank (FITB) Accuracy
   - Cross-Category Retrieval Recall@1, Recall@5, Recall@10, Precision@5, MRR
3. SQLite + LRU embedding cache latency verification.
"""

from __future__ import annotations

import json
import random
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from backend.ml.datasets.stage4_retrieval_datasets import (
    PolyvoreItemSample,
    load_polyvore_wearable_outfits,
)
from backend.ml.evaluation.retrieval_metrics import compare_embedding_consistency
from backend.ml.inference.embedding_cache import EmbeddingCache, hash_text
from backend.ml.resource_guard import capture_resource_snapshot

SEED = 42
COARSE_CATS = [
    "accessories", "bags", "bottoms", "dresses",
    "footwear", "jewellery", "outerwear", "tops",
]
CAT_TO_IDX = {c: i for i, c in enumerate(COARSE_CATS)}


def _set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CompatibilityProjectionHead(nn.Module):
    """
    Regularized Low-Rank Residual Compatibility Adapter (Vasileva-inspired metric head)
    on frozen visual embeddings. Starts near the pretrained cosine manifold and learns
    a compact low-rank compatibility subspace + category-pair scaling without overfitting.
    """

    def __init__(
        self,
        embed_dim: int,
        num_categories: int = len(COARSE_CATS),
        bottleneck_dim: int = 48,
        dropout: float = 0.45,
    ) -> None:
        super().__init__()
        self.down = nn.Linear(embed_dim, bottleneck_dim)
        self.norm = nn.LayerNorm(bottleneck_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, embed_dim)
        # Initialize residual adapter close to zero so epoch 0 preserves pretrained cosine geometry
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        # Learned symmetric category-pair subspace mask over bottleneck space
        self.cat_gate = nn.Embedding(num_categories, bottleneck_dim)
        nn.init.ones_(self.cat_gate.weight)
        self.scale = nn.Parameter(torch.tensor(6.0))
        self.bias = nn.Parameter(torch.tensor(-1.5))

    def project(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.drop(self.act(self.norm(self.down(x))))
        x_res = x + self.alpha * self.up(z)
        x_res = nn.functional.normalize(x_res, p=2, dim=-1)
        z_norm = nn.functional.normalize(z, p=2, dim=-1)
        return x_res, z_norm

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        cat_u: torch.Tensor,
        cat_v: torch.Tensor,
    ) -> torch.Tensor:
        pu, zu = self.project(u)
        pv, zv = self.project(v)
        cos_res = torch.sum(pu * pv, dim=-1)
        gate = torch.sigmoid(self.cat_gate(cat_u) * self.cat_gate(cat_v))
        cos_sub = torch.sum((zu * zv) * gate, dim=-1)
        return self.scale * (0.75 * cos_res + 0.25 * cos_sub) + self.bias


def _build_split_pairs(
    samples: Sequence[PolyvoreItemSample],
    split_name: str,
    neg_ratio: int = 1,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build balanced cross-category positive and category-matched hard-negative pairs
    strictly within `split_name` (zero leakage across splits).
    Returns (idx_a, idx_b, labels).
    """
    rng = random.Random(seed + hash(split_name) % 1000)
    by_outfit: Dict[str, List[int]] = defaultdict(list)
    by_cat: Dict[str, List[int]] = defaultdict(list)

    for i, s in enumerate(samples):
        if s.split == split_name:
            by_outfit[s.outfit_id].append(i)
            by_cat[s.coarse_category].append(i)

    idx_a: List[int] = []
    idx_b: List[int] = []
    labels: List[int] = []

    for oid in sorted(by_outfit.keys()):
        o_items = by_outfit[oid]
        for p in range(len(o_items)):
            for q in range(p + 1, len(o_items)):
                ia, ib = o_items[p], o_items[q]
                if samples[ia].coarse_category == samples[ib].coarse_category:
                    continue
                # Positive pair
                idx_a.append(ia)
                idx_b.append(ib)
                labels.append(1)

                # Category-matched hard negatives from OTHER outfits in same split
                target_cat = samples[ib].coarse_category
                neg_pool = [
                    cand for cand in by_cat[target_cat]
                    if samples[cand].outfit_id != oid
                ]
                if neg_pool:
                    chosen_negs = rng.sample(neg_pool, k=min(neg_ratio, len(neg_pool)))
                    for neg_idx in chosen_negs:
                        idx_a.append(ia)
                        idx_b.append(neg_idx)
                        labels.append(0)

    return np.asarray(idx_a, dtype=np.int64), np.asarray(idx_b, dtype=np.int64), np.asarray(labels, dtype=np.float32)


def _bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray, metric_fn, n_boot: int = 500, seed: int = SEED) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, y_score[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _evaluate_fitb_and_retrieval(
    *,
    samples: Sequence[PolyvoreItemSample],
    embeddings: np.ndarray,
    cat_indices: np.ndarray,
    score_pair_batch_fn,
    split_name: str = "test",
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    Evaluate:
    1. 4-Choice Fill-In-The-Blank (FITB) accuracy (random = 25.0%):
       Given anchor item in outfit, rank the true cross-category partner against 3 random same-category items.
    2. Full Cross-Category Pool Retrieval:
       Given anchor item, rank ALL test-split items in the target category -> Recall@1/5/10, Precision@5, MRR.
    """
    rng = random.Random(seed + 77)
    by_outfit: Dict[str, List[int]] = defaultdict(list)
    by_cat: Dict[str, List[int]] = defaultdict(list)

    for i, s in enumerate(samples):
        if s.split == split_name:
            by_outfit[s.outfit_id].append(i)
            by_cat[s.coarse_category].append(i)

    fitb_hits = 0
    fitb_total = 0

    r1, r5, r10, p5, mrrs = [], [], [], [], []

    for oid in sorted(by_outfit.keys()):
        o_items = by_outfit[oid]
        for ia in o_items:
            for ib in o_items:
                if ia == ib or samples[ia].coarse_category == samples[ib].coarse_category:
                    continue
                target_cat = samples[ib].coarse_category
                pool = by_cat[target_cat]
                if len(pool) < 4:
                    continue

                # Score anchor ia against ALL items in target_cat pool
                ia_arr = np.full(len(pool), ia, dtype=np.int64)
                pool_arr = np.asarray(pool, dtype=np.int64)
                scores = score_pair_batch_fn(ia_arr, pool_arr)

                # All true partners of ia in target_cat (same outfit)
                true_set = {x for x in o_items if samples[x].coarse_category == target_cat and x != ia}
                order = np.argsort(-scores)
                ranked_ids = [pool[idx] for idx in order]
                rel = [1 if cid in true_set else 0 for cid in ranked_ids]

                r1.append(1.0 if sum(rel[:1]) > 0 else 0.0)
                r5.append(1.0 if sum(rel[:5]) > 0 else 0.0)
                r10.append(1.0 if sum(rel[:10]) > 0 else 0.0)
                p5.append(sum(rel[:5]) / 5.0)
                first_hit = next((rank + 1 for rank, v in enumerate(rel) if v == 1), None)
                mrrs.append(1.0 / float(first_hit) if first_hit else 0.0)

                # 4-choice FITB: true ib + 3 distractors from other outfits in same category
                distractors = [c for c in pool if samples[c].outfit_id != oid]
                if len(distractors) >= 3:
                    choices = [ib] + rng.sample(distractors, 3)
                    choice_scores = [scores[pool.index(c)] for c in choices]
                    if int(np.argmax(choice_scores)) == 0:
                        fitb_hits += 1
                    fitb_total += 1

    return {
        "fitb_4choice_queries": fitb_total,
        "fitb_4choice_accuracy": round(fitb_hits / float(max(1, fitb_total)), 4),
        "fitb_random_baseline": 0.25,
        "retrieval_queries": len(r1),
        "recall@1": round(float(np.mean(r1)), 4) if r1 else 0.0,
        "recall@5": round(float(np.mean(r5)), 4) if r5 else 0.0,
        "recall@10": round(float(np.mean(r10)), 4) if r10 else 0.0,
        "precision@5": round(float(np.mean(p5)), 4) if p5 else 0.0,
        "mrr": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
    }


def train_and_evaluate_for_backbone(
    *,
    runtime: str,
    samples: Sequence[PolyvoreItemSample],
    embeddings: np.ndarray,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 1e-3,
    checkpoint_root: Path = Path("backend/ml/checkpoints/model2_compat_head_v1"),
) -> Dict[str, Any]:
    _set_seeds(SEED)
    cat_indices = np.asarray([CAT_TO_IDX[s.coarse_category] for s in samples], dtype=np.int64)

    tr_a, tr_b, tr_y = _build_split_pairs(samples, "train", neg_ratio=3, seed=SEED)
    va_a, va_b, va_y = _build_split_pairs(samples, "val", neg_ratio=1, seed=SEED)
    te_a, te_b, te_y = _build_split_pairs(samples, "test", neg_ratio=1, seed=SEED)

    # --- 1. Pretrained Raw Cosine Similarity Baseline ---
    def _raw_cos_fn(ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
        return np.sum(embeddings[ia] * embeddings[ib], axis=-1)

    base_val_scores = _raw_cos_fn(va_a, va_b)
    base_test_scores = _raw_cos_fn(te_a, te_b)
    base_val_auc = round(float(roc_auc_score(va_y, base_val_scores)), 4)
    base_test_auc = round(float(roc_auc_score(te_y, base_test_scores)), 4)
    base_test_pr = round(float(average_precision_score(te_y, base_test_scores)), 4)
    base_auc_ci = _bootstrap_ci(te_y, base_test_scores, roc_auc_score)
    base_retrieval = _evaluate_fitb_and_retrieval(
        samples=samples,
        embeddings=embeddings,
        cat_indices=cat_indices,
        score_pair_batch_fn=_raw_cos_fn,
        split_name="test",
    )

    # --- 2. Train Lightweight Compatibility Projection Head on Frozen Embeddings ---
    emb_t = torch.from_numpy(embeddings.astype(np.float32))
    cat_t = torch.from_numpy(cat_indices)

    train_ds = TensorDataset(
        torch.from_numpy(tr_a), torch.from_numpy(tr_b), torch.from_numpy(tr_y)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = CompatibilityProjectionHead(embed_dim=int(embeddings.shape[1]))
    param_count = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    pos_weight = torch.tensor([float(np.sum(tr_y == 0)) / max(1.0, float(np.sum(tr_y == 1)))])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_auc = -1.0
    best_state = None
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    t_train0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        losses: List[float] = []
        for ba, bb, by in train_loader:
            optimizer.zero_grad()
            logits = model(emb_t[ba], emb_t[bb], cat_t[ba], cat_t[bb])
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(emb_t[va_a], emb_t[va_b], cat_t[va_a], cat_t[va_b])
            va_probs = torch.sigmoid(va_logits).numpy()
            va_auc = float(roc_auc_score(va_y, va_probs))

        history.append(
            {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), "val_auc": round(va_auc, 4)}
        )
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t_train0, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Save versioned checkpoint (offline only; NOT enabled in production)
    ckpt_dir = checkpoint_root / runtime
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "compat_projection_head.pt"
    torch.save(
        {
            "state_dict": best_state,
            "embed_dim": int(embeddings.shape[1]),
            "coarse_categories": COARSE_CATS,
            "runtime_backbone": runtime,
            "best_epoch": best_epoch,
            "best_val_auc": round(best_val_auc, 4),
            "seed": SEED,
        },
        ckpt_path,
    )

    def _head_score_fn(ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = model(emb_t[ia], emb_t[ib], cat_t[ia], cat_t[ib])
            return torch.sigmoid(logits).numpy()

    # Measure single-pair + batch-20 scoring latency of the projection head
    t_s0 = time.perf_counter()
    for _ in range(100):
        _ = _head_score_fn(te_a[:20], te_b[:20])
    head_batch20_ms = round(((time.perf_counter() - t_s0) / 100.0) * 1000.0, 3)

    head_test_scores = _head_score_fn(te_a, te_b)
    head_test_auc = round(float(roc_auc_score(te_y, head_test_scores)), 4)
    head_test_pr = round(float(average_precision_score(te_y, head_test_scores)), 4)
    head_auc_ci = _bootstrap_ci(te_y, head_test_scores, roc_auc_score)
    head_retrieval = _evaluate_fitb_and_retrieval(
        samples=samples,
        embeddings=embeddings,
        cat_indices=cat_indices,
        score_pair_batch_fn=_head_score_fn,
        split_name="test",
    )

    return {
        "runtime_backbone": runtime,
        "embed_dim": int(embeddings.shape[1]),
        "head_parameters": param_count,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_kb": round(ckpt_path.stat().st_size / 1024.0, 1),
        "train_seconds_cpu": train_seconds,
        "head_batch20_latency_ms": head_batch20_ms,
        "best_epoch": best_epoch,
        "pair_counts": {
            "train_pairs": int(len(tr_y)),
            "val_pairs": int(len(va_y)),
            "test_pairs": int(len(te_y)),
        },
        "pretrained_cosine_baseline": {
            "val_auc": base_val_auc,
            "test_auc": base_test_auc,
            "test_auc_95ci": list(base_auc_ci),
            "test_pr_auc": base_test_pr,
            **base_retrieval,
        },
        "trained_projection_head": {
            "val_auc": round(best_val_auc, 4),
            "test_auc": head_test_auc,
            "test_auc_95ci": list(head_auc_ci),
            "test_pr_auc": head_test_pr,
            **head_retrieval,
        },
        "delta_vs_baseline": {
            "test_auc_delta": round(head_test_auc - base_test_auc, 4),
            "test_pr_auc_delta": round(head_test_pr - base_test_pr, 4),
            "fitb_acc_delta": round(
                head_retrieval["fitb_4choice_accuracy"] - base_retrieval["fitb_4choice_accuracy"], 4
            ),
            "recall@5_delta": round(
                head_retrieval["recall@5"] - base_retrieval["recall@5"], 4
            ),
        },
        "training_history": history,
    }


def _benchmark_embedding_cache(sample_embeds: np.ndarray) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        cache = EmbeddingCache(db_path=Path(td) / "bench_cache.sqlite", max_memory_items=100)
        mv = "marqo_siglip_int8_v1"
        keys = [hash_text(f"https://retailer.example/item_{i}.jpg") for i in range(200)]

        # Write 200 vectors
        t_w0 = time.perf_counter()
        for k, vec in zip(keys, sample_embeds[:200]):
            cache.put(mv, k, vec)
        write_ms = ((time.perf_counter() - t_w0) / 200.0) * 1000.0

        # Warm RAM hits (last 100 keys)
        t_r0 = time.perf_counter()
        for k in keys[100:200]:
            v = cache.get(mv, k)
            assert v is not None
        ram_hit_ms = ((time.perf_counter() - t_r0) / 100.0) * 1000.0

        # Cold disk hits (first 100 keys evicted from LRU)
        t_d0 = time.perf_counter()
        for k in keys[:100]:
            v = cache.get(mv, k)
            assert v is not None
        disk_hit_ms = ((time.perf_counter() - t_d0) / 100.0) * 1000.0

        return {
            "write_avg_ms": round(write_ms, 3),
            "ram_lru_hit_avg_ms": round(ram_hit_ms, 4),
            "sqlite_disk_hit_avg_ms": round(disk_hit_ms, 3),
            "cache_stats": cache.get_stats(),
        }


def main() -> None:
    emb_dir = Path("backend/ml/checkpoints/stage4_embeddings")
    fp32_data = np.load(emb_dir / f"marqo_siglip_fp32_seed{SEED}.npz")
    int8_data = np.load(emb_dir / f"marqo_siglip_int8_seed{SEED}.npz")
    clip_data = np.load(emb_dir / f"fashion_clip_fp32_seed{SEED}.npz")

    # 1. Exact FP32 vs INT8 ONNX embedding consistency
    consistency = {
        "diag_images_600": compare_embedding_consistency(
            fp32_data["diag_img_embeds"], int8_data["diag_img_embeds"]
        ),
        "polyvore_images_1925": compare_embedding_consistency(
            fp32_data["poly_img_embeds"], int8_data["poly_img_embeds"]
        ),
        "diag_display_texts_600": compare_embedding_consistency(
            fp32_data["diag_disp_embeds"], int8_data["diag_disp_embeds"]
        ),
        "diag_attribute_queries_600": compare_embedding_consistency(
            fp32_data["diag_attr_embeds"], int8_data["diag_attr_embeds"]
        ),
    }

    # 2. Polyvore Compatibility Projection Head across all 3 backbones
    poly_samples, poly_stats = load_polyvore_wearable_outfits(max_outfits=450, seed=SEED)
    polyvore_experiments: Dict[str, Any] = {}
    for runtime, arr in [
        ("fashion_clip_fp32", clip_data["poly_img_embeds"]),
        ("marqo_siglip_fp32", fp32_data["poly_img_embeds"]),
        ("marqo_siglip_int8", int8_data["poly_img_embeds"]),
    ]:
        res = train_and_evaluate_for_backbone(
            runtime=runtime,
            samples=poly_samples,
            embeddings=arr,
        )
        polyvore_experiments[runtime] = res
        b = res["pretrained_cosine_baseline"]
        h = res["trained_projection_head"]
        print(
            f"[POLYVORE {runtime}] Baseline AUC={b['test_auc']} FITB={b['fitb_4choice_accuracy']} R@5={b['recall@5']} -> "
            f"ProjHead AUC={h['test_auc']} ({res['delta_vs_baseline']['test_auc_delta']:+.4f}) "
            f"FITB={h['fitb_4choice_accuracy']} ({res['delta_vs_baseline']['fitb_acc_delta']:+.4f}) "
            f"R@5={h['recall@5']} ({res['delta_vs_baseline']['recall@5_delta']:+.4f}) | train={res['train_seconds_cpu']}s",
            flush=True,
        )

    # 3. Embedding cache benchmark
    cache_bench = _benchmark_embedding_cache(int8_data["diag_img_embeds"])

    out = {
        "stage": "stage_4_projection_head_and_quantization_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "polyvore_dataset_stats": poly_stats,
        "fp32_vs_int8_consistency": consistency,
        "polyvore_compatibility_experiments": polyvore_experiments,
        "embedding_cache_benchmark": cache_bench,
        "resources_after": capture_resource_snapshot().to_dict(),
    }
    out_path = Path("backend/ml/evaluation/reports/model2_polyvore_and_consistency_seed42.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved combined Polyvore + consistency report -> {out_path}")
    print("\n=== FP32 vs INT8 CONSISTENCY ===")
    print(json.dumps(consistency, indent=2))
    print("\n=== EMBEDDING CACHE BENCHMARK ===")
    print(json.dumps(cache_bench, indent=2))


if __name__ == "__main__":
    main()
