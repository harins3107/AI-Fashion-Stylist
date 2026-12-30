"""
Leak-Free Feature Extraction & Train-Fit-Only Preprocessor for Model 3 (Compatibility Ranker).

Strict guarantees:
1. Reuses the exact 7 compatibility dimensions and adaptive weights from `feature_snapshot`.
2. Explicitly EXCLUDES leakage columns (`rank_position`, `feedback_type`, `reason_note`,
   `compatibility_score`, `user_id`, `session_id`, `product_id`, `created_at`, `is_synthetic`).
3. Missing values are analyzed, preserved with explicit missingness indicators (`has_price`,
   `has_rating`, `has_visual_embedding`), and imputed STRICTLY inside the training split.
4. Enforces `hard_constraints_passed == True` (Model 3 never overrides hard constraints).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.matching.feedback_store import SEVEN_COMPATIBILITY_DIMENSIONS

# Explicitly forbidden leakage / identifier fields that must NEVER enter X
FORBIDDEN_LEAKAGE_COLUMNS = frozenset(
    {
        "feedback_id",
        "feedback_type",
        "reason_note",
        "rank_position",          # Position bias from previous ranker!
        "compatibility_score",    # Scalar summary derived from baseline!
        "user_id",
        "session_id",
        "product_id",
        "product_title",
        "created_at",
        "is_synthetic",
        "synthetic_fixture_tag",
        "label",
        "deterministic_baseline_score",
    }
)

NUMERIC_FEATURES: List[str] = [
    # 7 core compatibility dimensions (0..100)
    *SEVEN_COMPATIBILITY_DIMENSIONS,
    # 7 adaptive weights from compatibility_engine.py
    *(f"w_{d}" for d in SEVEN_COMPATIBILITY_DIMENSIONS),
    # Safe ranking/product context + missingness indicators
    "price_to_budget_ratio",
    "has_price",
    "rating",
    "has_rating",
    "is_direct_url",
    "profile_available",
    "visual_embedding_score",
    "has_visual_embedding",
    "alternatives_offset",
    # Safe domain-grounded feature interactions (no target info)
    "min_core_3dim",
    "std_7dim",
    "color_x_occasion",
    "budget_headroom",
]

CATEGORICAL_FEATURES: List[str] = [
    "target_category",
    "garment_main_category",
    "garment_cultural_context",
    "garment_formality",
    "harmony_rule",
    "retailer_id",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def extract_feature_dataframe(
    records: Sequence[Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Parse MatchFeedbackRecord dicts into a clean DataFrame with:
    - Model features (`ALL_MODEL_FEATURES`)
    - Metadata columns (`user_id`, `session_id`, `product_id`, `label`, `deterministic_baseline_score`, `is_synthetic`)
    - Missing-value & schema quality audit stats.
    """
    rows: List[Dict[str, Any]] = []
    skipped_missing_snapshot = 0
    skipped_hard_constraint = 0
    skipped_invalid_label = 0

    for rec in records:
        snap = rec.get("feature_snapshot")
        if not isinstance(snap, dict):
            skipped_missing_snapshot += 1
            continue
        if snap.get("hard_constraints_passed") is False:
            skipped_hard_constraint += 1
            continue
        if any(snap.get(dim) is None for dim in SEVEN_COMPATIBILITY_DIMENSIONS):
            skipped_missing_snapshot += 1
            continue

        ft = str(rec.get("feedback_type") or "").strip().lower()
        if ft == "like":
            label = 1
        elif ft in ("dislike", "fit_comfort_mismatch", "color_style_unsuitable", "request_alternatives"):
            label = 0
        else:
            skipped_invalid_label += 1
            continue

        dims = {d: float(snap[d]) for d in SEVEN_COMPATIBILITY_DIMENSIONS}
        raw_weights = snap.get("weights_used") if isinstance(snap.get("weights_used"), dict) else {}
        # Fallback to uniform weights only if weights_used was omitted
        if raw_weights and all(d in raw_weights for d in SEVEN_COMPATIBILITY_DIMENSIONS):
            weights = {d: float(raw_weights[d]) for d in SEVEN_COMPATIBILITY_DIMENSIONS}
        else:
            weights = {d: 1.0 / 7.0 for d in SEVEN_COMPATIBILITY_DIMENSIONS}

        det_score = sum(dims[d] * weights[d] for d in SEVEN_COMPATIBILITY_DIMENSIONS)

        price_ratio = snap.get("price_to_budget_ratio")
        price_ratio_f = float(price_ratio) if price_ratio is not None else np.nan
        rating = snap.get("rating")
        rating_f = float(rating) if rating is not None else np.nan
        vis_emb = snap.get("visual_embedding_score")
        vis_emb_f = float(vis_emb) if vis_emb is not None else np.nan

        row: Dict[str, Any] = {
            # Metadata / grouping / target (NEVER passed to model X!)
            "user_id": str(rec.get("user_id") or "guest"),
            "session_id": str(rec.get("session_id") or ""),
            "product_id": str(rec.get("product_id") or ""),
            "label": label,
            "deterministic_baseline_score": round(det_score / 100.0, 6),
            "is_synthetic": bool(snap.get("is_synthetic", False)),
            # Numeric features
            **dims,
            **{f"w_{d}": weights[d] for d in SEVEN_COMPATIBILITY_DIMENSIONS},
            "price_to_budget_ratio": price_ratio_f,
            "has_price": 0.0 if np.isnan(price_ratio_f) else 1.0,
            "rating": rating_f,
            "has_rating": 0.0 if np.isnan(rating_f) else 1.0,
            "is_direct_url": 1.0 if str(snap.get("url_type") or "") == "direct_product" else 0.0,
            "profile_available": 1.0 if bool(snap.get("profile_available", False)) else 0.0,
            "visual_embedding_score": vis_emb_f,
            "has_visual_embedding": 0.0 if np.isnan(vis_emb_f) else 1.0,
            "alternatives_offset": float(snap.get("alternatives_offset") or 0),
            "min_core_3dim": min(dims["color_harmony"], dims["style_compatibility"], dims["occasion_compatibility"]),
            "std_7dim": float(np.std(list(dims.values()))),
            "color_x_occasion": (dims["color_harmony"] * dims["occasion_compatibility"]) / 100.0,
            "budget_headroom": (1.0 - price_ratio_f) if not np.isnan(price_ratio_f) else np.nan,
            # Categorical features
            "target_category": str(rec.get("target_category") or "unknown").strip().lower(),
            "garment_main_category": str(snap.get("garment_main_category") or rec.get("garment_category") or "unknown").strip().lower(),
            "garment_cultural_context": str(snap.get("garment_cultural_context") or "universal").strip().lower(),
            "garment_formality": str(snap.get("garment_formality") or "smart_casual").strip().lower(),
            "harmony_rule": str(snap.get("harmony_rule") or "balanced").strip().lower(),
            "retailer_id": str(rec.get("retailer_id") or "unknown").strip().lower(),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    assert set(ALL_MODEL_FEATURES).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS), "Leakage column entered ALL_MODEL_FEATURES!"

    missing_rates: Dict[str, float] = {}
    if not df.empty:
        for col in ALL_MODEL_FEATURES:
            miss = float(df[col].isna().mean())
            if miss > 0.0:
                missing_rates[col] = round(miss, 4)

    audit = {
        "input_records": len(records),
        "usable_rows": len(df),
        "skipped_missing_snapshot": skipped_missing_snapshot,
        "skipped_hard_constraint": skipped_hard_constraint,
        "skipped_invalid_label": skipped_invalid_label,
        "num_numeric_features": len(NUMERIC_FEATURES),
        "num_categorical_features": len(CATEGORICAL_FEATURES),
        "missing_value_rates": missing_rates,
        "forbidden_leakage_columns_excluded": sorted(FORBIDDEN_LEAKAGE_COLUMNS),
    }
    return df, audit


def build_train_fit_preprocessor(*, scale_numeric: bool = True) -> ColumnTransformer:
    """
    Build a scikit-learn preprocessor that MUST be fit strictly on training data only.
    - Numeric: median imputation (+ StandardScaler for linear models)
    - Categorical: constant 'missing' imputation + OneHotEncoder(handle_unknown='ignore')
    """
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
