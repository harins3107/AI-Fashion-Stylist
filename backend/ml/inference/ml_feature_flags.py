"""
Central ML Feature Flags & Status Reporting (`backend/ml/inference/ml_feature_flags.py`).

Stage 8 Controlled Activation:
- `ML_OUTFIT_INTELLIGENCE_V2_ENABLED` defaults to True (approved primary compatibility
  engine with automatic fallback to `baseline_7dim_v1`; set to `false` for instant rollback).
- Optional heavy ML models (Model 1 detector, Model 2 visual matcher, Model 2 projection
  head) remain strictly OFF (`False`) by default.
- Model 3 remains hard-gated OFF until genuine feedback passes `evaluate_promotion_gate()`.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict

from backend.matching.feedback_store import get_feedback_store
from backend.ml.models.promotion_gate import PromotionGateThresholds


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _env_float(name: str, default: float, lo: float = 0.05, hi: float = 0.95) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, float(raw)))
    except ValueError:
        return default


@dataclass(frozen=True)
class MLFeatureFlags:
    model1_detector_enabled: bool = False
    model1_score_threshold: float = 0.45
    model2_visual_matcher_enabled: bool = False
    model2_projection_head_enabled: bool = False
    model3_ranker_enabled: bool = False  # Hard-locked OFF until promotion gate passes
    outfit_intelligence_v2_enabled: bool = True  # Stage 8 approved primary engine (set env=false to roll back)
    min_available_ram_gb: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_ml_feature_flags() -> MLFeatureFlags:
    """Resolve current optional ML flags from process environment.

    Stage 8 approved defaults:
    - `ML_OUTFIT_INTELLIGENCE_V2_ENABLED`: True (set `false` to roll back to baseline_7dim_v1)
    - Model 1, Model 2, Model 2 projection head, Model 3: strictly False
    """
    # Model 3 cannot be enabled by env flag alone when genuine feedback < 300
    fb_summary = get_feedback_store().get_summary()
    thresholds = PromotionGateThresholds()
    real_events = int(fb_summary.get("trainable_with_feature_snapshot", 0))
    real_sessions = int(fb_summary.get("distinct_sessions", 0))
    real_users = int(fb_summary.get("distinct_users", 0))
    gate_eligible = (
        real_events >= thresholds.min_genuine_feedback_events
        and real_sessions >= thresholds.min_distinct_sessions
        and real_users >= thresholds.min_distinct_users
    )
    m3_enabled = _env_bool("ML_MODEL3_RANKER_ENABLED", False) and gate_eligible

    return MLFeatureFlags(
        model1_detector_enabled=_env_bool("ML_MODEL1_DETECTOR_ENABLED", False),
        model1_score_threshold=_env_float("ML_MODEL1_SCORE_THRESHOLD", 0.45, 0.25, 0.85),
        model2_visual_matcher_enabled=_env_bool("ML_MODEL2_VISUAL_MATCHER_ENABLED", False),
        model2_projection_head_enabled=_env_bool("ML_MODEL2_PROJECTION_HEAD_ENABLED", False),
        model3_ranker_enabled=m3_enabled,
        outfit_intelligence_v2_enabled=_env_bool("ML_OUTFIT_INTELLIGENCE_V2_ENABLED", True),
        min_available_ram_gb=_env_float("ML_MIN_AVAILABLE_RAM_GB", 2.0, 0.5, 8.0),
    )


def get_ml_models_status(
    *,
    model1_loaded: bool = False,
    model2_loaded: bool = False,
    cache_summary: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Return lightweight, read-only, secret-safe ML registry & flag status without
    loading any weights or exposing local filesystem paths / API keys.
    """
    import importlib.util

    flags = get_ml_feature_flags()
    fb = get_feedback_store().get_summary()

    has_transformers = importlib.util.find_spec("transformers") is not None
    has_timm = importlib.util.find_spec("timm") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None

    safe_cache = {
        "backend": "sqlite_plus_ram_lru",
        "available": True,
        "stored_vectors": int(cache_summary.get("stored_vectors", 0)) if cache_summary else 0,
        "hit_rate": float(cache_summary.get("hit_rate", 0.0)) if cache_summary else 0.0,
    }

    active_engine = (
        "outfit_intelligence_v2" if flags.outfit_intelligence_v2_enabled else "baseline_7dim_v1"
    )

    return {
        "compatibility_engine": {
            "active_engine": active_engine,
            "active_version": "2.0.0" if flags.outfit_intelligence_v2_enabled else "1.0.0",
            "v2_feature_flag_enabled": flags.outfit_intelligence_v2_enabled,
            "fallback_engine": "baseline_7dim_v1",
            "fallback_available": True,
            "hard_constraints_deterministic": True,
        },
        "feature_flags": flags.to_dict(),
        "model_1_garment_detector": {
            "selected_model_id": "yainage90/fashion-object-detection",
            "architecture": "ConditionalDetrForObjectDetection",
            "license": "MIT",
            "available": has_transformers and has_timm,
            "loaded": bool(model1_loaded),
            "enabled": flags.model1_detector_enabled,
            "score_threshold": flags.model1_score_threshold,
            "fallback_available": True,
            "fallback": "OpenCV foreground segmentation + Gemini/Ollama semantic vision",
            "semantic_authority": "Gemini Vision (primary) -> Ollama VLM (fallback)",
        },
        "model_2_visual_matcher": {
            "selected_model_id": "Marqo/marqo-fashionSigLIP",
            "runtime": "onnx_int8_cpu",
            "license": "Apache-2.0",
            "available": has_ort and has_transformers,
            "loaded": bool(model2_loaded),
            "enabled": flags.model2_visual_matcher_enabled,
            "max_visual_weight_cap": 0.25,
            "embedding_cache": safe_cache,
            "projection_head": {
                "enabled": flags.model2_projection_head_enabled,
                "cultural_restriction": "western_and_universal_only",
                "disabled_for_indian_ethnic": True,
            },
            "fallback_available": True,
            "fallback": "Deterministic texture & CIELAB/CIEDE2000 compatibility scoring",
        },
        "model_3_compatibility_ranker": {
            "selected_candidate": "LightGBM LambdaMART + Classifier (challenger: L2 Logistic Regression)",
            "enabled": False,
            "in_production_path": False,
            "promotion_gate_status": "PROMOTION_BLOCKED",
            "genuine_trainable_feedback_events": int(fb.get("trainable_with_feature_snapshot", 0)),
            "genuine_distinct_sessions": int(fb.get("distinct_sessions", 0)),
            "genuine_distinct_users": int(fb.get("distinct_users", 0)),
            "required_minimum_events": 300,
            "required_minimum_sessions": 50,
            "required_minimum_users": 15,
            "fallback_available": True,
            "fallback": "Deterministic compatibility engine",
        },
    }
