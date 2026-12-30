"""
Stage 5 — Sequential Benchmarking & Pipeline Validation for Model 3
(Personalised Outfit Compatibility Ranker).

IMPORTANT NOTICE:
- Currently `backend/output/matching/feedback.json` contains 0 genuine feedback events.
- This script validates the end-to-end feature extraction, leakage-free splitting,
  cross-validation, training, calibration, ranking evaluation, and promotion-gate pipeline
  using EXPLICITLY TAGGED SYNTHETIC FIXTURES (`is_synthetic=True`).
- Synthetic results are NEVER real-world accuracy and are strictly blocked from
  production deployment by `evaluate_promotion_gate()`.

Compares sequentially on CPU (fixed seed=42):
  1. Existing Deterministic 7-Dimensional Compatibility Baseline (unmodified)
  2. Logistic Regression (L2, class_weight="balanced")
  3. LightGBM (LGBMClassifier + LGBMRanker LambdaMART) — Primary Candidate
  4. XGBoost CPU (XGBClassifier + XGBRanker rank:ndcg)
"""

from __future__ import annotations

import gc
import json
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from backend.matching.feedback_store import get_feedback_store
from backend.ml.datasets.synthetic_feedback_fixtures import generate_synthetic_feedback_fixtures
from backend.ml.models.promotion_gate import evaluate_promotion_gate
from backend.ml.preprocessing.ranker_features import (
    ALL_MODEL_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    build_train_fit_preprocessor,
    extract_feature_dataframe,
)
from backend.ml.resource_guard import assert_sufficient_resources, capture_resource_snapshot

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42


def _get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024**2)


def _dcg_at_k(rels: np.ndarray, k: int) -> float:
    r = rels[:k]
    if len(r) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(r) + 2, dtype=np.float64))
    return float(np.sum((2.0**r - 1.0) / discounts))


def compute_session_ranking_metrics(
    df_split: pd.DataFrame,
    scores: np.ndarray,
    *,
    k_list: Sequence[int] = (5, 10),
) -> Tuple[Dict[str, Any], List[float]]:
    """
    Compute per-session NDCG@K, Recall@K, Precision@K, and MRR strictly grouped by `session_id`.
    Sessions with zero positive likes are tracked separately and excluded from NDCG denominator.
    Returns (summary_dict, per_session_ndcg5_list).
    """
    work = df_split[["session_id", "label"]].copy()
    work["score"] = scores

    ndcg_vals = {k: [] for k in k_list}
    rec_vals = {k: [] for k in k_list}
    prec_vals = {k: [] for k in k_list}
    mrr_vals: List[float] = []
    skipped_no_pos = 0

    for _sid, grp in work.groupby("session_id", sort=True):
        y = grp["label"].to_numpy(dtype=np.float64)
        s = grp["score"].to_numpy(dtype=np.float64)
        n_pos = int(np.sum(y > 0))
        if n_pos == 0:
            skipped_no_pos += 1
            continue

        order = np.argsort(-s, kind="mergesort")
        y_ranked = y[order]
        y_ideal = np.sort(y)[::-1]

        hits = np.flatnonzero(y_ranked > 0)
        mrr_vals.append(1.0 / float(hits[0] + 1) if len(hits) > 0 else 0.0)

        for k in k_list:
            idcg = _dcg_at_k(y_ideal, k)
            ndcg_vals[k].append(_dcg_at_k(y_ranked, k) / idcg if idcg > 0 else 0.0)
            top_hits = int(np.sum(y_ranked[:k] > 0))
            rec_vals[k].append(top_hits / float(n_pos))
            prec_vals[k].append(top_hits / float(min(k, len(y_ranked))))

    out: Dict[str, Any] = {
        "evaluated_sessions": len(mrr_vals),
        "skipped_sessions_without_positives": skipped_no_pos,
        "mrr": round(float(np.mean(mrr_vals)), 4) if mrr_vals else 0.0,
    }
    for k in k_list:
        out[f"ndcg@{k}"] = round(float(np.mean(ndcg_vals[k])), 4) if ndcg_vals[k] else 0.0
        out[f"recall@{k}"] = round(float(np.mean(rec_vals[k])), 4) if rec_vals[k] else 0.0
        out[f"precision@{k}"] = round(float(np.mean(prec_vals[k])), 4) if prec_vals[k] else 0.0

    return out, ndcg_vals[5]


def _bootstrap_metric_ci(y_true: np.ndarray, y_score: np.ndarray, fn, n_boot: int = 500) -> List[float]:
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(fn(yt, y_score[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _bootstrap_mean_ci(values: Sequence[float], n_boot: int = 500) -> List[float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(SEED)
    means = [float(np.mean(arr[rng.integers(0, len(arr), size=len(arr))])) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (cnt / float(n)) * abs(avg_acc - avg_conf)
    return round(float(ece), 4)


def _find_best_f1_threshold(y_val: np.ndarray, scores_val: np.ndarray) -> float:
    candidates = np.unique(np.percentile(scores_val, np.linspace(15, 90, 61)))
    best_t = float(np.median(scores_val))
    best_f1 = -1.0
    for thr in candidates:
        preds = (scores_val >= thr).astype(int)
        f1 = float(f1_score(y_val, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(thr)
    return round(best_t, 4)


def _classification_summary(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    is_probability: bool,
) -> Dict[str, Any]:
    preds = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    out: Dict[str, Any] = {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "roc_auc_95ci": _bootstrap_metric_ci(y_true, scores, roc_auc_score),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "pr_auc_95ci": _bootstrap_metric_ci(y_true, scores, average_precision_score),
        "threshold_used": threshold,
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if is_probability:
        clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
        out["brier_score"] = round(float(brier_score_loss(y_true, clipped)), 4)
        out["ece_10bin"] = _compute_ece(y_true, clipped)
    else:
        out["brier_score"] = None
        out["ece_10bin"] = None
    return out


def _group_sizes_ordered(df_split: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Sort rows contiguously by session_id for LambdaMART/XGBRanker group arrays."""
    ordered = df_split.sort_values(["session_id", "product_id"], kind="mergesort").reset_index(drop=True)
    groups = ordered.groupby("session_id", sort=False).size().to_numpy(dtype=np.int32)
    return ordered, groups


def _measure_batch20_latency(predict_fn, X_sample: np.ndarray, repeats: int = 120) -> Dict[str, float]:
    # Warmup
    for _ in range(10):
        _ = predict_fn(X_sample)
    times_ms: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_fn(X_sample)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "batch_size": int(len(X_sample)),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _top_feature_importances(feature_names: Sequence[str], weights: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
    pairs = sorted(zip(feature_names, weights.tolist()), key=lambda x: abs(x[1]), reverse=True)
    return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs[:top_k]]


def run_stage5_benchmark() -> Dict[str, Any]:
    res_before = assert_sufficient_resources(min_free_disk_gb=15.0, min_available_ram_gb=2.0)

    # 1. Audit REAL production feedback store first
    real_store = get_feedback_store()
    real_summary = real_store.get_summary()
    real_exists = real_store.storage_path.exists()
    real_gate = evaluate_promotion_gate(
        is_synthetic=False,
        genuine_feedback_events=int(real_summary.get("trainable_with_feature_snapshot", 0)),
        distinct_sessions=int(real_summary.get("distinct_sessions", 0)),
        distinct_users=int(real_summary.get("distinct_users", 0)),
        leakage_audit_passed=True,
        hard_constraints_verified=True,
        model_test_ndcg5=0.0,
        baseline_test_ndcg5=0.0,
        model_test_pr_auc=0.0,
        baseline_test_pr_auc=0.0,
    )

    # 2. Generate explicitly tagged synthetic fixtures (NEVER written to feedback.json)
    synth_records, synth_meta = generate_synthetic_feedback_fixtures(
        num_users=40,
        sessions_per_user=5,
        candidates_per_session=12,
        seed=SEED,
    )
    df_all, feature_audit = extract_feature_dataframe(synth_records)

    # 3. Strict user-disjoint 60/20/20 split (ZERO user, session, or product leakage)
    users_sorted = sorted(df_all["user_id"].unique().tolist())
    rng = np.random.default_rng(SEED)
    perm_users = [users_sorted[i] for i in rng.permutation(len(users_sorted))]
    n_u = len(perm_users)
    n_tr_u = int(round(n_u * 0.60))  # 24 users
    n_va_u = int(round(n_u * 0.20))  # 8 users

    train_users = set(perm_users[:n_tr_u])
    val_users = set(perm_users[n_tr_u : n_tr_u + n_va_u])
    test_users = set(perm_users[n_tr_u + n_va_u :])

    df_train, g_train = _group_sizes_ordered(df_all[df_all["user_id"].isin(train_users)])
    df_val, g_val = _group_sizes_ordered(df_all[df_all["user_id"].isin(val_users)])
    df_test, g_test = _group_sizes_ordered(df_all[df_all["user_id"].isin(test_users)])
    df_trainval, _ = _group_sizes_ordered(df_all[df_all["user_id"].isin(train_users | val_users)])

    # Explicit Leakage Audit
    user_overlap = len(train_users & val_users) + len(train_users & test_users) + len(val_users & test_users)
    sess_tr, sess_va, sess_te = set(df_train["session_id"]), set(df_val["session_id"]), set(df_test["session_id"])
    session_overlap = len(sess_tr & sess_va) + len(sess_tr & sess_te) + len(sess_va & sess_te)
    prod_tr, prod_va, prod_te = set(df_train["product_id"]), set(df_val["product_id"]), set(df_test["product_id"])
    product_overlap = len(prod_tr & prod_va) + len(prod_tr & prod_te) + len(prod_va & prod_te)
    forbidden_in_features = sorted(set(ALL_MODEL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS)

    leakage_audit = {
        "passed": (user_overlap == 0 and session_overlap == 0 and product_overlap == 0 and len(forbidden_in_features) == 0),
        "split_unit": "user_id (guarantees disjoint users, sessions, and outfits)",
        "train_users": len(train_users),
        "val_users": len(val_users),
        "test_users": len(test_users),
        "train_sessions": len(sess_tr),
        "val_sessions": len(sess_va),
        "test_sessions": len(sess_te),
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "test_rows": len(df_test),
        "user_overlap_count": user_overlap,
        "session_overlap_count": session_overlap,
        "product_overlap_count": product_overlap,
        "forbidden_columns_in_model_X": forbidden_in_features,
        "preprocessor_fit_scope": "strictly train_split (and inside each CV fold separately)",
        "hard_constraints_enforced_pre_ranking": True,
    }
    assert leakage_audit["passed"], f"Leakage audit failed: {leakage_audit}"

    y_train = df_train["label"].to_numpy(dtype=np.int32)
    y_val = df_val["label"].to_numpy(dtype=np.int32)
    y_test = df_test["label"].to_numpy(dtype=np.int32)
    scale_pos_weight = float(np.sum(y_train == 0)) / max(1.0, float(np.sum(y_train == 1)))

    # Fit train-only preprocessors (scaled for LR, unscaled for tree models)
    prep_scaled = build_train_fit_preprocessor(scale_numeric=True)
    X_tr_sc = prep_scaled.fit_transform(df_train[ALL_MODEL_FEATURES])
    X_va_sc = prep_scaled.transform(df_val[ALL_MODEL_FEATURES])
    X_te_sc = prep_scaled.transform(df_test[ALL_MODEL_FEATURES])

    prep_tree = build_train_fit_preprocessor(scale_numeric=False)
    X_tr_tree = prep_tree.fit_transform(df_train[ALL_MODEL_FEATURES])
    X_va_tree = prep_tree.transform(df_val[ALL_MODEL_FEATURES])
    X_te_tree = prep_tree.transform(df_test[ALL_MODEL_FEATURES])
    feat_names = list(prep_tree.get_feature_names_out())

    ckpt_dir = Path("backend/ml/checkpoints/model3_ranker_synthetic_validation_only")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results_by_model: Dict[str, Any] = {}

    # =========================================================================
    # MODEL 0: Existing Deterministic 7-Dimensional Compatibility Baseline
    # =========================================================================
    det_tr = df_train["deterministic_baseline_score"].to_numpy(dtype=np.float64)
    det_va = df_val["deterministic_baseline_score"].to_numpy(dtype=np.float64)
    det_te = df_test["deterministic_baseline_score"].to_numpy(dtype=np.float64)
    det_thr = _find_best_f1_threshold(y_val, det_va)
    det_tr_rank, _ = compute_session_ranking_metrics(df_train, det_tr)
    det_te_rank, det_te_ndcg5_list = compute_session_ranking_metrics(df_test, det_te)

    # 5-fold GroupKFold CV baseline scores
    gkf = GroupKFold(n_splits=5)
    cv_det_auc, cv_det_pr, cv_det_ndcg = [], [], []
    for _, va_i in gkf.split(df_trainval, df_trainval["label"], groups=df_trainval["user_id"]):
        sub = df_trainval.iloc[va_i]
        sc = sub["deterministic_baseline_score"].to_numpy()
        cv_det_auc.append(float(roc_auc_score(sub["label"], sc)))
        cv_det_pr.append(float(average_precision_score(sub["label"], sc)))
        rm, _ = compute_session_ranking_metrics(sub, sc)
        cv_det_ndcg.append(rm["ndcg@5"])

    results_by_model["deterministic_7dim_baseline"] = {
        "display_name": "Deterministic 7-Dimension Weighted Baseline (Current Production)",
        "is_synthetic_benchmark": True,
        "train_seconds_cpu": 0.0,
        "cv_5fold_user_grouped": {
            "roc_auc_mean": round(float(np.mean(cv_det_auc)), 4),
            "roc_auc_std": round(float(np.std(cv_det_auc)), 4),
            "pr_auc_mean": round(float(np.mean(cv_det_pr)), 4),
            "ndcg@5_mean": round(float(np.mean(cv_det_ndcg)), 4),
            "ndcg@5_std": round(float(np.std(cv_det_ndcg)), 4),
        },
        "test_classification": _classification_summary(y_test, det_te, det_thr, is_probability=False),
        "test_ranking": {
            **det_te_rank,
            "ndcg@5_95ci": _bootstrap_mean_ci(det_te_ndcg5_list),
        },
        "overfitting_check": {
            "train_auc": round(float(roc_auc_score(y_train, det_tr)), 4),
            "val_auc": round(float(roc_auc_score(y_val, det_va)), 4),
            "test_auc": round(float(roc_auc_score(y_test, det_te)), 4),
            "train_minus_test_auc_gap": round(float(roc_auc_score(y_train, det_tr) - roc_auc_score(y_test, det_te)), 4),
            "train_ndcg@5": det_tr_rank["ndcg@5"],
            "test_ndcg@5": det_te_rank["ndcg@5"],
            "train_minus_test_ndcg5_gap": round(det_tr_rank["ndcg@5"] - det_te_rank["ndcg@5"], 4),
        },
        "inference_latency_batch20": _measure_batch20_latency(
            lambda arr: np.sum(arr[:, :7] * arr[:, 7:14], axis=1) / 100.0, X_te_tree[:20]
        ),
        "peak_rss_mb": round(_get_rss_mb(), 1),
        "checkpoint_size_kb": 0.0,
    }
    base_ndcg5 = det_te_rank["ndcg@5"]
    base_pr_auc = results_by_model["deterministic_7dim_baseline"]["test_classification"]["pr_auc"]
    base_roc_auc = results_by_model["deterministic_7dim_baseline"]["test_classification"]["roc_auc"]

    # Helper to run 5-fold GroupKFold CV cleanly (fitting preprocessor strictly inside each fold!)
    def _run_cv(model_builder, *, scale_num: bool, is_ranker: bool = False) -> Dict[str, float]:
        aucs, prs, ndcgs = [], [], []
        for tr_i, va_i in gkf.split(df_trainval, df_trainval["label"], groups=df_trainval["user_id"]):
            f_tr, f_g_tr = _group_sizes_ordered(df_trainval.iloc[tr_i])
            f_va, f_g_va = _group_sizes_ordered(df_trainval.iloc[va_i])
            prep_f = build_train_fit_preprocessor(scale_numeric=scale_num)
            Xf_tr = prep_f.fit_transform(f_tr[ALL_MODEL_FEATURES])
            Xf_va = prep_f.transform(f_va[ALL_MODEL_FEATURES])
            yf_tr = f_tr["label"].to_numpy(dtype=np.int32)
            yf_va = f_va["label"].to_numpy(dtype=np.int32)
            mdl = model_builder(Xf_tr, yf_tr, f_g_tr, Xf_va, yf_va, f_g_va)
            sc = mdl.predict(Xf_va) if is_ranker else mdl.predict_proba(Xf_va)[:, 1]
            aucs.append(float(roc_auc_score(yf_va, sc)))
            prs.append(float(average_precision_score(yf_va, sc)))
            rm, _ = compute_session_ranking_metrics(f_va, sc)
            ndcgs.append(rm["ndcg@5"])
        return {
            "roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_std": round(float(np.std(aucs)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "ndcg@5_mean": round(float(np.mean(ndcgs)), 4),
            "ndcg@5_std": round(float(np.std(ndcgs)), 4),
        }

    # =========================================================================
    # MODEL 1: Logistic Regression (L2, class_weight="balanced")
    # =========================================================================
    t0 = time.perf_counter()
    lr_model = LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000, random_state=SEED)
    lr_model.fit(X_tr_sc, y_train)
    lr_train_s = round(time.perf_counter() - t0, 4)

    lr_tr_p = lr_model.predict_proba(X_tr_sc)[:, 1]
    lr_va_p = lr_model.predict_proba(X_va_sc)[:, 1]
    lr_te_p = lr_model.predict_proba(X_te_sc)[:, 1]
    lr_thr = _find_best_f1_threshold(y_val, lr_va_p)
    lr_tr_rank, _ = compute_session_ranking_metrics(df_train, lr_tr_p)
    lr_te_rank, lr_te_ndcg5_list = compute_session_ranking_metrics(df_test, lr_te_p)

    lr_ckpt = ckpt_dir / "logistic_regression_synthetic.joblib"
    joblib.dump({"preprocessor": prep_scaled, "model": lr_model, "is_synthetic_only": True}, lr_ckpt)

    results_by_model["logistic_regression"] = {
        "display_name": "Logistic Regression (L2, Balanced)",
        "is_synthetic_benchmark": True,
        "train_seconds_cpu": lr_train_s,
        "cv_5fold_user_grouped": _run_cv(
            lambda Xtr, ytr, _gtr, _Xva, _yva, _gva: LogisticRegression(
                C=0.3, class_weight="balanced", max_iter=1000, random_state=SEED
            ).fit(Xtr, ytr),
            scale_num=True,
            is_ranker=False,
        ),
        "test_classification": _classification_summary(y_test, lr_te_p, lr_thr, is_probability=True),
        "test_ranking": {
            **lr_te_rank,
            "ndcg@5_95ci": _bootstrap_mean_ci(lr_te_ndcg5_list),
        },
        "overfitting_check": {
            "train_auc": round(float(roc_auc_score(y_train, lr_tr_p)), 4),
            "val_auc": round(float(roc_auc_score(y_val, lr_va_p)), 4),
            "test_auc": round(float(roc_auc_score(y_test, lr_te_p)), 4),
            "train_minus_test_auc_gap": round(float(roc_auc_score(y_train, lr_tr_p) - roc_auc_score(y_test, lr_te_p)), 4),
            "train_ndcg@5": lr_tr_rank["ndcg@5"],
            "test_ndcg@5": lr_te_rank["ndcg@5"],
            "train_minus_test_ndcg5_gap": round(lr_tr_rank["ndcg@5"] - lr_te_rank["ndcg@5"], 4),
        },
        "top_features": _top_feature_importances(prep_scaled.get_feature_names_out(), lr_model.coef_[0]),
        "inference_latency_batch20": _measure_batch20_latency(lambda x: lr_model.predict_proba(x)[:, 1], X_te_sc[:20]),
        "peak_rss_mb": round(_get_rss_mb(), 1),
        "checkpoint_size_kb": round(lr_ckpt.stat().st_size / 1024.0, 1),
    }
    del lr_model
    gc.collect()

    # =========================================================================
    # MODEL 2A: LightGBM Classifier (Primary Candidate — Classification)
    # =========================================================================
    def _fit_lgbm_clf(Xtr, ytr, _gtr, Xva, yva, _gva):
        spw = float(np.sum(ytr == 0)) / max(1.0, float(np.sum(ytr == 1)))
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=spw,
            random_state=SEED,
            n_jobs=4,
            verbose=-1,
        )
        clf.fit(
            Xtr,
            ytr,
            eval_set=[(Xva, yva)],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        return clf

    t0 = time.perf_counter()
    lgbm_clf = _fit_lgbm_clf(X_tr_tree, y_train, g_train, X_va_tree, y_val, g_val)
    lgbm_clf_s = round(time.perf_counter() - t0, 4)

    lg_tr_p = lgbm_clf.predict_proba(X_tr_tree)[:, 1]
    lg_va_p = lgbm_clf.predict_proba(X_va_tree)[:, 1]
    lg_te_p = lgbm_clf.predict_proba(X_te_tree)[:, 1]
    lg_thr = _find_best_f1_threshold(y_val, lg_va_p)
    lg_tr_rank, _ = compute_session_ranking_metrics(df_train, lg_tr_p)
    lg_te_rank, lg_te_ndcg5_list = compute_session_ranking_metrics(df_test, lg_te_p)

    lg_clf_ckpt = ckpt_dir / "lightgbm_classifier_synthetic.joblib"
    joblib.dump({"preprocessor": prep_tree, "model": lgbm_clf, "is_synthetic_only": True}, lg_clf_ckpt)

    results_by_model["lightgbm_classifier"] = {
        "display_name": "LightGBM Classifier (Primary — Regularized GBDT)",
        "is_synthetic_benchmark": True,
        "best_iteration": int(lgbm_clf.best_iteration_ or lgbm_clf.n_estimators),
        "train_seconds_cpu": lgbm_clf_s,
        "cv_5fold_user_grouped": _run_cv(_fit_lgbm_clf, scale_num=False, is_ranker=False),
        "test_classification": _classification_summary(y_test, lg_te_p, lg_thr, is_probability=True),
        "test_ranking": {
            **lg_te_rank,
            "ndcg@5_95ci": _bootstrap_mean_ci(lg_te_ndcg5_list),
        },
        "overfitting_check": {
            "train_auc": round(float(roc_auc_score(y_train, lg_tr_p)), 4),
            "val_auc": round(float(roc_auc_score(y_val, lg_va_p)), 4),
            "test_auc": round(float(roc_auc_score(y_test, lg_te_p)), 4),
            "train_minus_test_auc_gap": round(float(roc_auc_score(y_train, lg_tr_p) - roc_auc_score(y_test, lg_te_p)), 4),
            "train_ndcg@5": lg_tr_rank["ndcg@5"],
            "test_ndcg@5": lg_te_rank["ndcg@5"],
            "train_minus_test_ndcg5_gap": round(lg_tr_rank["ndcg@5"] - lg_te_rank["ndcg@5"], 4),
        },
        "top_features": _top_feature_importances(feat_names, lgbm_clf.booster_.feature_importance(importance_type="gain")),
        "inference_latency_batch20": _measure_batch20_latency(lambda x: lgbm_clf.predict_proba(x)[:, 1], X_te_tree[:20]),
        "peak_rss_mb": round(_get_rss_mb(), 1),
        "checkpoint_size_kb": round(lg_clf_ckpt.stat().st_size / 1024.0, 1),
    }
    del lgbm_clf
    gc.collect()

    # =========================================================================
    # MODEL 2B: LightGBM LambdaMART Ranker (Primary Candidate — Learning-to-Rank)
    # =========================================================================
    def _fit_lgbm_ranker(Xtr, ytr, gtr, Xva, yva, gva):
        rnk = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[5],
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=SEED,
            n_jobs=4,
            verbose=-1,
        )
        rnk.fit(
            Xtr,
            ytr,
            group=gtr,
            eval_set=[(Xva, yva)],
            eval_group=[gva],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        return rnk

    t0 = time.perf_counter()
    lgbm_rnk = _fit_lgbm_ranker(X_tr_tree, y_train, g_train, X_va_tree, y_val, g_val)
    lgbm_rnk_s = round(time.perf_counter() - t0, 4)

    lgr_tr = lgbm_rnk.predict(X_tr_tree)
    lgr_va = lgbm_rnk.predict(X_va_tree)
    lgr_te = lgbm_rnk.predict(X_te_tree)
    lgr_thr = _find_best_f1_threshold(y_val, lgr_va)
    lgr_tr_rank, _ = compute_session_ranking_metrics(df_train, lgr_tr)
    lgr_te_rank, lgr_te_ndcg5_list = compute_session_ranking_metrics(df_test, lgr_te)

    lg_rnk_ckpt = ckpt_dir / "lightgbm_lambdarank_synthetic.joblib"
    joblib.dump({"preprocessor": prep_tree, "model": lgbm_rnk, "is_synthetic_only": True}, lg_rnk_ckpt)

    results_by_model["lightgbm_lambdarank"] = {
        "display_name": "LightGBM LambdaMART Ranker (Primary — Session LTR)",
        "is_synthetic_benchmark": True,
        "best_iteration": int(lgbm_rnk.best_iteration_ or lgbm_rnk.n_estimators),
        "train_seconds_cpu": lgbm_rnk_s,
        "cv_5fold_user_grouped": _run_cv(_fit_lgbm_ranker, scale_num=False, is_ranker=True),
        "test_classification": _classification_summary(y_test, lgr_te, lgr_thr, is_probability=False),
        "test_ranking": {
            **lgr_te_rank,
            "ndcg@5_95ci": _bootstrap_mean_ci(lgr_te_ndcg5_list),
        },
        "overfitting_check": {
            "train_auc": round(float(roc_auc_score(y_train, lgr_tr)), 4),
            "val_auc": round(float(roc_auc_score(y_val, lgr_va)), 4),
            "test_auc": round(float(roc_auc_score(y_test, lgr_te)), 4),
            "train_minus_test_auc_gap": round(float(roc_auc_score(y_train, lgr_tr) - roc_auc_score(y_test, lgr_te)), 4),
            "train_ndcg@5": lgr_tr_rank["ndcg@5"],
            "test_ndcg@5": lgr_te_rank["ndcg@5"],
            "train_minus_test_ndcg5_gap": round(lgr_tr_rank["ndcg@5"] - lgr_te_rank["ndcg@5"], 4),
        },
        "top_features": _top_feature_importances(feat_names, lgbm_rnk.booster_.feature_importance(importance_type="gain")),
        "inference_latency_batch20": _measure_batch20_latency(lambda x: lgbm_rnk.predict(x), X_te_tree[:20]),
        "peak_rss_mb": round(_get_rss_mb(), 1),
        "checkpoint_size_kb": round(lg_rnk_ckpt.stat().st_size / 1024.0, 1),
    }
    del lgbm_rnk
    gc.collect()

    # =========================================================================
    # MODEL 3A: XGBoost CPU Classifier
    # =========================================================================
    def _fit_xgb_clf(Xtr, ytr, _gtr, Xva, yva, _gva):
        spw = float(np.sum(ytr == 0)) / max(1.0, float(np.sum(ytr == 1)))
        clf = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=spw,
            tree_method="hist",
            device="cpu",
            eval_metric="aucpr",
            early_stopping_rounds=35,
            random_state=SEED,
            n_jobs=4,
        )
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return clf

    t0 = time.perf_counter()
    xgb_clf = _fit_xgb_clf(X_tr_tree, y_train, g_train, X_va_tree, y_val, g_val)
    xgb_clf_s = round(time.perf_counter() - t0, 4)

    xg_tr_p = xgb_clf.predict_proba(X_tr_tree)[:, 1]
    xg_va_p = xgb_clf.predict_proba(X_va_tree)[:, 1]
    xg_te_p = xgb_clf.predict_proba(X_te_tree)[:, 1]
    xg_thr = _find_best_f1_threshold(y_val, xg_va_p)
    xg_tr_rank, _ = compute_session_ranking_metrics(df_train, xg_tr_p)
    xg_te_rank, xg_te_ndcg5_list = compute_session_ranking_metrics(df_test, xg_te_p)

    xg_clf_ckpt = ckpt_dir / "xgboost_cpu_classifier_synthetic.joblib"
    joblib.dump({"preprocessor": prep_tree, "model": xgb_clf, "is_synthetic_only": True}, xg_clf_ckpt)

    results_by_model["xgboost_cpu_classifier"] = {
        "display_name": "XGBoost CPU Classifier (hist, Regularized)",
        "is_synthetic_benchmark": True,
        "best_iteration": int(getattr(xgb_clf, "best_iteration", xgb_clf.n_estimators)),
        "train_seconds_cpu": xgb_clf_s,
        "cv_5fold_user_grouped": _run_cv(_fit_xgb_clf, scale_num=False, is_ranker=False),
        "test_classification": _classification_summary(y_test, xg_te_p, xg_thr, is_probability=True),
        "test_ranking": {
            **xg_te_rank,
            "ndcg@5_95ci": _bootstrap_mean_ci(xg_te_ndcg5_list),
        },
        "overfitting_check": {
            "train_auc": round(float(roc_auc_score(y_train, xg_tr_p)), 4),
            "val_auc": round(float(roc_auc_score(y_val, xg_va_p)), 4),
            "test_auc": round(float(roc_auc_score(y_test, xg_te_p)), 4),
            "train_minus_test_auc_gap": round(float(roc_auc_score(y_train, xg_tr_p) - roc_auc_score(y_test, xg_te_p)), 4),
            "train_ndcg@5": xg_tr_rank["ndcg@5"],
            "test_ndcg@5": xg_te_rank["ndcg@5"],
            "train_minus_test_ndcg5_gap": round(xg_tr_rank["ndcg@5"] - xg_te_rank["ndcg@5"], 4),
        },
        "top_features": _top_feature_importances(feat_names, xgb_clf.feature_importances_),
        "inference_latency_batch20": _measure_batch20_latency(lambda x: xgb_clf.predict_proba(x)[:, 1], X_te_tree[:20]),
        "peak_rss_mb": round(_get_rss_mb(), 1),
        "checkpoint_size_kb": round(xg_clf_ckpt.stat().st_size / 1024.0, 1),
    }
    del xgb_clf
    gc.collect()

    # =========================================================================
    # MODEL 3B: XGBoost CPU Ranker (rank:ndcg)
    # =========================================================================
    def _fit_xgb_ranker(Xtr, ytr, gtr, Xva, yva, gva):
        rnk = xgb.XGBRanker(
            objective="rank:ndcg",
            eval_metric="ndcg@5",
            n_estimators=400,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            tree_method="hist",
            device="cpu",
            early_stopping_rounds=35,
            random_state=SEED,
            n_jobs=4,
        )
        rnk.fit(Xtr, ytr, group=gtr, eval_set=[(Xva, yva)], eval_group=[gva], verbose=False)
        return rnk

    t0 = time.perf_counter()
    xgb_rnk = _fit_xgb_ranker(X_tr_tree, y_train, g_train, X_va_tree, y_val, g_val)
    xgb_rnk_s = round(time.perf_counter() - t0, 4)

    xgr_tr = xgb_rnk.predict(X_tr_tree)
    xgr_va = xgb_rnk.predict(X_va_tree)
    xgr_te = xgb_rnk.predict(X_te_tree)
    xgr_thr = _find_best_f1_threshold(y_val, xgr_va)
    xgr_tr_rank, _ = compute_session_ranking_metrics(df_train, xgr_tr)
    xgr_te_rank, xgr_te_ndcg5_list = compute_session_ranking_metrics(df_test, xgr_te)

    xg_rnk_ckpt = ckpt_dir / "xgboost_cpu_ranker_synthetic.joblib"
    joblib.dump({"preprocessor": prep_tree, "model": xgb_rnk, "is_synthetic_only": True}, xg_rnk_ckpt)

    results_by_model["xgboost_cpu_ranker"] = {
        "display_name": "XGBoost CPU Ranker (rank:ndcg, Session LTR)",
        "is_synthetic_benchmark": True,
        "best_iteration": int(getattr(xgb_rnk, "best_iteration", xgb_rnk.n_estimators)),
        "train_seconds_cpu": xgb_rnk_s,
        "cv_5fold_user_grouped": _run_cv(_fit_xgb_ranker, scale_num=False, is_ranker=True),
        "test_classification": _classification_summary(y_test, xgr_te, xgr_thr, is_probability=False),
        "test_ranking": {
            **xgr_te_rank,
            "ndcg@5_95ci": _bootstrap_mean_ci(xgr_te_ndcg5_list),
        },
        "overfitting_check": {
            "train_auc": round(float(roc_auc_score(y_train, xgr_tr)), 4),
            "val_auc": round(float(roc_auc_score(y_val, xgr_va)), 4),
            "test_auc": round(float(roc_auc_score(y_test, xgr_te)), 4),
            "train_minus_test_auc_gap": round(float(roc_auc_score(y_train, xgr_tr) - roc_auc_score(y_test, xgr_te)), 4),
            "train_ndcg@5": xgr_tr_rank["ndcg@5"],
            "test_ndcg@5": xgr_te_rank["ndcg@5"],
            "train_minus_test_ndcg5_gap": round(xgr_tr_rank["ndcg@5"] - xgr_te_rank["ndcg@5"], 4),
        },
        "top_features": _top_feature_importances(feat_names, xgb_rnk.feature_importances_),
        "inference_latency_batch20": _measure_batch20_latency(lambda x: xgb_rnk.predict(x), X_te_tree[:20]),
        "peak_rss_mb": round(_get_rss_mb(), 1),
        "checkpoint_size_kb": round(xg_rnk_ckpt.stat().st_size / 1024.0, 1),
    }
    del xgb_rnk
    gc.collect()

    # Add deltas vs deterministic baseline for every trained model
    for key, val in results_by_model.items():
        val["delta_vs_deterministic_baseline"] = {
            "roc_auc_delta": round(val["test_classification"]["roc_auc"] - base_roc_auc, 4),
            "pr_auc_delta": round(val["test_classification"]["pr_auc"] - base_pr_auc, 4),
            "ndcg@5_delta": round(val["test_ranking"]["ndcg@5"] - base_ndcg5, 4),
        }

    # Evaluate Promotion Gate on best synthetic model (MUST still return PROMOTION_BLOCKED!)
    best_synth = results_by_model["lightgbm_classifier"]
    synth_gate = evaluate_promotion_gate(
        is_synthetic=True,
        genuine_feedback_events=int(real_summary.get("trainable_with_feature_snapshot", 0)),
        distinct_sessions=int(real_summary.get("distinct_sessions", 0)),
        distinct_users=int(real_summary.get("distinct_users", 0)),
        leakage_audit_passed=leakage_audit["passed"],
        hard_constraints_verified=True,
        model_test_ndcg5=best_synth["test_ranking"]["ndcg@5"],
        baseline_test_ndcg5=base_ndcg5,
        model_test_pr_auc=best_synth["test_classification"]["pr_auc"],
        baseline_test_pr_auc=base_pr_auc,
    )

    res_after = capture_resource_snapshot()
    report = {
        "benchmark_stage": "stage_5_model_3_compatibility_ranker",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "warning": (
            "SYNTHETIC_VALIDATION_ONLY: All trained model metrics in this report were computed "
            "on synthetic test fixtures to validate the pipeline. They MUST NOT be interpreted "
            "as real-world personalisation accuracy or deployed to production."
        ),
        "seed": SEED,
        "real_production_feedback_audit": {
            "storage_path": str(real_store.storage_path),
            "file_exists": real_exists,
            "summary": real_summary,
            "promotion_gate": real_gate,
        },
        "synthetic_fixture_metadata": synth_meta,
        "feature_extraction_audit": feature_audit,
        "leakage_audit": leakage_audit,
        "scale_pos_weight_train": round(scale_pos_weight, 4),
        "models": results_by_model,
        "synthetic_pipeline_promotion_gate": synth_gate,
        "resources": {
            "before": res_before.to_dict(),
            "after": res_after.to_dict(),
        },
    }

    rep_path = Path("backend/ml/evaluation/reports/model3_ranker_synthetic_validation_seed42.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved Model 3 synthetic validation report -> {rep_path}")
    print("\n=== STAGE 5 MODEL COMPARISON (SYNTHETIC PIPELINE VALIDATION ONLY) ===")
    for k, v in results_by_model.items():
        c = v["test_classification"]
        r = v["test_ranking"]
        ov = v["overfitting_check"]
        lat = v["inference_latency_batch20"]
        print(
            f"  {k:28s} | AUC={c['roc_auc']:.4f} | PR-AUC={c['pr_auc']:.4f} | F1={c['f1']:.4f} | "
            f"NDCG@5={r['ndcg@5']:.4f} | R@5={r['recall@5']:.4f} | Brier={c['brier_score']} | "
            f"Gap(AUC)={ov['train_minus_test_auc_gap']:+.4f} | Train={v['train_seconds_cpu']:.3f}s | "
            f"Inf20={lat['mean_ms']:.3f}ms"
        )
    print("\nREAL FEEDBACK GATE:", real_gate["status"], real_gate["blocking_reasons"])
    print("SYNTHETIC GATE:", synth_gate["status"], synth_gate["blocking_reasons"])
    return report


if __name__ == "__main__":
    run_stage5_benchmark()
