"""
Deterministic Retrieval & Quantization-Consistency Metrics for Model 2 (Visual Matching).

Evaluates:
- Image-to-Image retrieval (leave-one-out): Recall@K, Precision@K, MRR
  (both category-level and category+colour-level, sliced by Indian Ethnic vs Western)
- Text-to-Image retrieval: Exact-item Recall@K / MRR and Semantic Attribute Recall@K / Precision@K / MRR
- FP32 vs INT8 Embedding Consistency: cosine similarity distribution, L2 drift, Top-K neighbor Jaccard
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _eval_rank_matrix(
    sim_matrix: np.ndarray,
    relevant_mask: np.ndarray,
    query_indices: Sequence[int],
    ks: Sequence[int] = (1, 5, 10),
    exclude_self: bool = False,
) -> Dict[str, Any]:
    """Compute Recall@K (hit-rate / any-relevant), Precision@K, and MRR for a slice of queries."""
    recalls = {k: [] for k in ks}
    precisions = {k: [] for k in ks}
    mrrs: List[float] = []
    valid_queries = 0

    for q in query_indices:
        rel = relevant_mask[q].copy()
        scores = sim_matrix[q].copy()
        if exclude_self:
            rel[q] = False
            scores[q] = -1e9

        n_rel = int(np.sum(rel))
        if n_rel == 0:
            continue
        valid_queries += 1

        order = np.argsort(-scores)
        rel_sorted = rel[order]

        # MRR
        hits = np.flatnonzero(rel_sorted)
        mrrs.append(1.0 / float(hits[0] + 1) if len(hits) > 0 else 0.0)

        for k in ks:
            top_k = rel_sorted[:k]
            hit_count = int(np.sum(top_k))
            # Recall@K: fraction of queries with >=1 relevant item in top-K (standard retrieval R@K)
            recalls[k].append(1.0 if hit_count > 0 else 0.0)
            # Precision@K: fraction of top-K results that are relevant
            precisions[k].append(hit_count / float(k))

    out: Dict[str, Any] = {"num_queries": valid_queries}
    for k in ks:
        out[f"recall@{k}"] = round(float(np.mean(recalls[k])), 4) if valid_queries else 0.0
        out[f"precision@{k}"] = round(float(np.mean(precisions[k])), 4) if valid_queries else 0.0
    out["mrr"] = round(float(np.mean(mrrs)), 4) if valid_queries else 0.0
    return out


def evaluate_diagnostic_retrieval(
    *,
    img_embeds: np.ndarray,
    display_text_embeds: np.ndarray,
    attr_text_embeds: np.ndarray,
    domains: Sequence[str],
    article_types: Sequence[str],
    base_colours: Sequence[str],
) -> Dict[str, Any]:
    """Evaluate Image-to-Image and Text-to-Image retrieval across Overall, Indian Ethnic, and Western slices."""
    img_e = l2_normalize(img_embeds.astype(np.float32))
    disp_e = l2_normalize(display_text_embeds.astype(np.float32))
    attr_e = l2_normalize(attr_text_embeds.astype(np.float32))

    n = len(img_e)
    art_arr = np.asarray(article_types)
    col_arr = np.asarray([c.lower().strip() for c in base_colours])

    same_cat = art_arr[:, None] == art_arr[None, :]
    same_cat_col = same_cat & (col_arr[:, None] == col_arr[None, :])
    exact_eye = np.eye(n, dtype=bool)

    sim_i2i = img_e @ img_e.T
    sim_disp_t2i = disp_e @ img_e.T
    sim_attr_t2i = attr_e @ img_e.T

    slices = {
        "overall": list(range(n)),
        "indian_ethnic": [i for i, d in enumerate(domains) if d == "indian_ethnic"],
        "western": [i for i, d in enumerate(domains) if d == "western"],
    }

    results: Dict[str, Any] = {
        "image_to_image_same_category": {},
        "image_to_image_same_category_and_color": {},
        "text_to_image_exact_product": {},
        "text_to_image_attribute_query": {},
        "per_article_type_i2i_category": {},
    }

    for sname, idxs in slices.items():
        results["image_to_image_same_category"][sname] = _eval_rank_matrix(
            sim_i2i, same_cat, idxs, exclude_self=True
        )
        results["image_to_image_same_category_and_color"][sname] = _eval_rank_matrix(
            sim_i2i, same_cat_col, idxs, exclude_self=True
        )
        results["text_to_image_exact_product"][sname] = _eval_rank_matrix(
            sim_disp_t2i, exact_eye, idxs, exclude_self=False
        )
        results["text_to_image_attribute_query"][sname] = _eval_rank_matrix(
            sim_attr_t2i, same_cat_col, idxs, exclude_self=False
        )

    for art in sorted(set(article_types)):
        a_idxs = [i for i, a in enumerate(article_types) if a == art]
        results["per_article_type_i2i_category"][art] = _eval_rank_matrix(
            sim_i2i, same_cat, a_idxs, exclude_self=True
        )

    return results


def compare_embedding_consistency(
    ref_embeds: np.ndarray,
    quant_embeds: np.ndarray,
    ks: Sequence[int] = (5, 10),
) -> Dict[str, Any]:
    """Quantify FP32 vs INT8 embedding alignment and top-K nearest-neighbor rank agreement."""
    a = l2_normalize(ref_embeds.astype(np.float32))
    b = l2_normalize(quant_embeds.astype(np.float32))
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"

    cos = np.sum(a * b, axis=-1)
    l2 = np.linalg.norm(a - b, axis=-1)

    sim_a = a @ a.T
    sim_b = b @ b.T
    np.fill_diagonal(sim_a, -1e9)
    np.fill_diagonal(sim_b, -1e9)

    out: Dict[str, Any] = {
        "num_vectors": int(len(a)),
        "embedding_dim": int(a.shape[1]),
        "cosine_sim_mean": round(float(np.mean(cos)), 5),
        "cosine_sim_std": round(float(np.std(cos)), 5),
        "cosine_sim_p05": round(float(np.percentile(cos, 5)), 5),
        "cosine_sim_median": round(float(np.percentile(cos, 50)), 5),
        "cosine_sim_min": round(float(np.min(cos)), 5),
        "l2_error_mean": round(float(np.mean(l2)), 5),
        "l2_error_max": round(float(np.max(l2)), 5),
    }

    for k in ks:
        jaccards: List[float] = []
        for i in range(len(a)):
            top_a = set(np.argsort(-sim_a[i])[:k].tolist())
            top_b = set(np.argsort(-sim_b[i])[:k].tolist())
            jaccards.append(len(top_a & top_b) / float(len(top_a | top_b)))
        out[f"top{k}_neighbor_jaccard_mean"] = round(float(np.mean(jaccards)), 4)

    return out
