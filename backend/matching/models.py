"""
Typed Data Models for the Match My Outfit Engine.

Every model is JSON-serializable, validates uncertainty explicitly, and preserves
product provenance without fabricating missing attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class UncertainField:
    """Represents a garment attribute with explicit confidence and uncertainty disclosure."""

    value: Optional[str] = None
    confidence: float = 0.0  # 0.0 to 1.0
    uncertain: bool = True
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "confidence": round(max(0.0, min(1.0, float(self.confidence))), 2),
            "uncertain": bool(self.uncertain),
            "note": self.note,
        }


@dataclass
class ImageQualityDiagnostics:
    """Deterministic OpenCV image quality and multi-garment check."""

    width: int = 0
    height: int = 0
    blur_score: float = 0.0
    is_blurry: bool = False
    mean_brightness: float = 128.0
    lighting_quality: str = "good"  # "good" | "low_light" | "overexposed"
    multiple_garments_detected: bool = False
    estimated_garment_regions: int = 1
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "blur_score": round(self.blur_score, 2),
            "is_blurry": self.is_blurry,
            "mean_brightness": round(self.mean_brightness, 1),
            "lighting_quality": self.lighting_quality,
            "multiple_garments_detected": self.multiple_garments_detected,
            "estimated_garment_regions": self.estimated_garment_regions,
            "warnings": list(self.warnings),
        }


@dataclass
class GarmentAnalysisResult:
    """Structured garment analysis extracted from an uploaded photo or Digital Wardrobe item."""

    garment_id: str
    source_type: str  # "upload" | "wardrobe"
    title: str
    main_category: str  # e.g. "tops", "bottoms", "dresses", "outerwear", "ethnic", "footwear", "bags", "accessories"
    subcategory: Optional[str] = None  # e.g. "kurta", "midi dress", "blazer", "palazzo"
    primary_color: str = "Neutral"
    primary_color_hex: Optional[str] = None
    secondary_colors: List[str] = field(default_factory=list)
    pattern: str = "Solid"
    fabric_appearance: UncertainField = field(
        default_factory=lambda: UncertainField(
            value=None,
            confidence=0.0,
            uncertain=True,
            note="Fabric composition cannot be verified from image alone.",
        )
    )
    silhouette: Optional[str] = None
    neckline: Optional[str] = None
    sleeve_type: Optional[str] = None
    length: Optional[str] = None
    embellishments: List[str] = field(default_factory=list)
    formality: str = "smart_casual"  # "casual" | "smart_casual" | "semi_formal" | "formal" | "festive" | "athletic"
    style: str = "Classic"
    cultural_context: str = "universal"  # "indian" | "western" | "fusion" | "universal"
    suitable_occasions: List[str] = field(default_factory=list)
    overall_confidence: float = 0.0
    uncertain_attributes: List[str] = field(default_factory=list)
    quality: Optional[ImageQualityDiagnostics] = None
    visual_representation: Dict[str, Any] = field(default_factory=dict)
    provider: str = "none"
    model: str = ""
    fallback_used: bool = False
    latency_ms: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "garment_id": self.garment_id,
            "source_type": self.source_type,
            "title": self.title,
            "main_category": self.main_category,
            "subcategory": self.subcategory,
            "primary_color": self.primary_color,
            "primary_color_hex": self.primary_color_hex,
            "secondary_colors": list(self.secondary_colors),
            "pattern": self.pattern,
            "fabric_appearance": self.fabric_appearance.to_dict(),
            "silhouette": self.silhouette,
            "neckline": self.neckline,
            "sleeve_type": self.sleeve_type,
            "length": self.length,
            "embellishments": list(self.embellishments),
            "formality": self.formality,
            "style": self.style,
            "cultural_context": self.cultural_context,
            "suitable_occasions": list(self.suitable_occasions),
            "overall_confidence": round(max(0.0, min(1.0, float(self.overall_confidence))), 2),
            "uncertain_attributes": list(self.uncertain_attributes),
            "quality": self.quality.to_dict() if self.quality else None,
            "visual_representation": dict(self.visual_representation),
            "provider": self.provider,
            "model": self.model,
            "fallback_used": self.fallback_used,
            "latency_ms": self.latency_ms,
            "notes": list(self.notes),
        }


@dataclass
class StylingSpecification:
    """Structured styling intent produced from user request + optional UI customisation overrides."""

    raw_request: str
    required_categories: List[str] = field(default_factory=list)  # e.g. ["footwear", "dupatta"]
    occasion: Optional[str] = None
    style: Optional[str] = None
    color_preferences: List[str] = field(default_factory=list)
    color_harmony_preference: str = "balanced"  # "monochrome" | "analogous" | "complementary" | "contrast" | "neutral_accent" | "balanced"
    budget_min_inr: Optional[float] = None
    budget_max_inr: Optional[float] = None
    budget_scope: str = "per_item"  # "per_item" | "total_outfit"
    comfort_constraints: List[str] = field(default_factory=list)  # e.g. ["no high heels", "breathable"]
    excluded_colors: List[str] = field(default_factory=list)
    excluded_styles: List[str] = field(default_factory=list)
    preferred_retailers: List[str] = field(default_factory=list)
    personalization_notes: List[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    conflict_notes: List[str] = field(default_factory=list)
    provider: str = "deterministic"
    model: str = ""
    fallback_used: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_request": self.raw_request,
            "required_categories": list(self.required_categories),
            "occasion": self.occasion,
            "style": self.style,
            "color_preferences": list(self.color_preferences),
            "color_harmony_preference": self.color_harmony_preference,
            "budget_min_inr": self.budget_min_inr,
            "budget_max_inr": self.budget_max_inr,
            "budget_scope": self.budget_scope,
            "comfort_constraints": list(self.comfort_constraints),
            "excluded_colors": list(self.excluded_colors),
            "excluded_styles": list(self.excluded_styles),
            "preferred_retailers": list(self.preferred_retailers),
            "personalization_notes": list(self.personalization_notes),
            "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "conflict_notes": list(self.conflict_notes),
            "provider": self.provider,
            "model": self.model,
            "fallback_used": self.fallback_used,
        }


@dataclass
class CompatibilityBreakdown:
    """Transparent 7-dimension weighted compatibility breakdown (each 0-100) + optional v2 signals."""

    color_harmony: float
    style_compatibility: float
    occasion_compatibility: float
    visual_compatibility: float
    personal_profile_fit: float
    user_preferences: float
    budget_availability: float
    weights_used: Dict[str, float] = field(default_factory=dict)
    harmony_rule: str = "balanced"
    hard_constraints_passed: bool = True
    silhouette_compatibility: Optional[float] = None
    fabric_compatibility: Optional[float] = None
    outfit_compatibility_score: Optional[float] = None
    occasion_context_score: Optional[float] = None
    personal_preference_score: Optional[float] = None
    confidence_score: Optional[float] = None
    conflict_flags: List[str] = field(default_factory=list)
    engine_version: str = "baseline_7dim_v1"

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "color_harmony": round(self.color_harmony, 1),
            "style_compatibility": round(self.style_compatibility, 1),
            "occasion_compatibility": round(self.occasion_compatibility, 1),
            "visual_compatibility": round(self.visual_compatibility, 1),
            "personal_profile_fit": round(self.personal_profile_fit, 1),
            "user_preferences": round(self.user_preferences, 1),
            "budget_availability": round(self.budget_availability, 1),
            "weights_used": {k: round(v, 3) for k, v in self.weights_used.items()},
            "harmony_rule": self.harmony_rule,
            "hard_constraints_passed": self.hard_constraints_passed,
            "engine_version": self.engine_version,
        }
        if self.silhouette_compatibility is not None:
            payload["silhouette_compatibility"] = round(self.silhouette_compatibility, 1)
        if self.fabric_compatibility is not None:
            payload["fabric_compatibility"] = round(self.fabric_compatibility, 1)
        if self.outfit_compatibility_score is not None:
            payload["outfit_compatibility_score"] = round(self.outfit_compatibility_score, 1)
        if self.occasion_context_score is not None:
            payload["occasion_context_score"] = round(self.occasion_context_score, 1)
        if self.personal_preference_score is not None:
            payload["personal_preference_score"] = round(self.personal_preference_score, 1)
        if self.confidence_score is not None:
            payload["confidence_score"] = round(self.confidence_score, 2)
        if self.conflict_flags:
            payload["conflict_flags"] = list(self.conflict_flags)
        return payload


@dataclass
class MatchedProductItem:
    """A real retrieved product enriched with compatibility scoring & concise match rationale."""

    product: Dict[str, Any]
    target_category: str
    compatibility_score: int  # 0 to 100
    breakdown: CompatibilityBreakdown
    why_it_matches: str
    styling_tip: Optional[str] = None
    cautions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "product": dict(self.product),
            "target_category": self.target_category,
            "compatibility_score": int(self.compatibility_score),
            "breakdown": self.breakdown.to_dict(),
            "why_it_matches": self.why_it_matches,
            "styling_tip": self.styling_tip,
            "cautions": list(self.cautions),
        }


@dataclass
class MatchRecommendationResponse:
    """Complete Match My Outfit response returned to frontend."""

    ok: bool
    session_id: str
    garment_analysis: Optional[GarmentAnalysisResult] = None
    styling_spec: Optional[StylingSpecification] = None
    profile_summary: Dict[str, Any] = field(default_factory=dict)
    recommendations_by_category: Dict[str, List[MatchedProductItem]] = field(default_factory=dict)
    all_recommendations: List[MatchedProductItem] = field(default_factory=list)
    search_queries_used: Dict[str, str] = field(default_factory=dict)
    retailer_statuses: List[Dict[str, Any]] = field(default_factory=list)
    outfit_presentation: Dict[str, Any] = field(default_factory=dict)
    whole_outfit_evaluation: Optional[Dict[str, Any]] = None
    recommended_outfits: List[Dict[str, Any]] = field(default_factory=list)
    knowledge_topics_applied: List[str] = field(default_factory=list)
    alternatives_offset: int = 0
    has_more_alternatives: bool = False
    ai_metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    error_code: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ok": self.ok,
            "session_id": self.session_id,
            "garment_analysis": self.garment_analysis.to_dict() if self.garment_analysis else None,
            "styling_spec": self.styling_spec.to_dict() if self.styling_spec else None,
            "profile_summary": dict(self.profile_summary),
            "recommendations_by_category": {
                cat: [item.to_dict() for item in items]
                for cat, items in self.recommendations_by_category.items()
            },
            "all_recommendations": [item.to_dict() for item in self.all_recommendations],
            "search_queries_used": dict(self.search_queries_used),
            "retailer_statuses": list(self.retailer_statuses),
            "outfit_presentation": dict(self.outfit_presentation),
            "whole_outfit_evaluation": dict(self.whole_outfit_evaluation) if isinstance(self.whole_outfit_evaluation, dict) else None,
            "recommended_outfits": [dict(o) for o in self.recommended_outfits],
            "knowledge_topics_applied": list(self.knowledge_topics_applied),
            "alternatives_offset": self.alternatives_offset,
            "has_more_alternatives": self.has_more_alternatives,
            "ai_metadata": dict(self.ai_metadata),
        }
        if self.error:
            payload["error"] = self.error
        if self.error_code:
            payload["error_code"] = self.error_code
        return payload


@dataclass
class MatchFeedbackRecord:
    """Structured user feedback stored for offline evaluation and future ranking improvements."""

    feedback_id: str
    session_id: str
    user_id: str
    product_id: str
    product_title: str
    target_category: str
    retailer_id: Optional[str]
    feedback_type: str  # "like" | "dislike" | "save_outfit" | "choose_preferred_outfit" | "request_alternatives" | "reject_recommendation" | "fit_comfort_mismatch" | "color_style_unsuitable"
    reason_note: Optional[str] = None
    garment_category: Optional[str] = None
    garment_color: Optional[str] = None
    compatibility_score: Optional[int] = None
    feature_snapshot: Optional[Dict[str, Any]] = None
    outfit_id: Optional[str] = None
    selected_product_ids: List[str] = field(default_factory=list)
    outfit_snapshot: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    signal_type: str = "explicit_user_feedback"
    data_environment: str = "production"
    snapshot_status: str = "missing"
    product_availability_at_feedback: str = "unknown"
    engine_config: Optional[Dict[str, Any]] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "feedback_id": self.feedback_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "product_id": self.product_id,
            "product_title": self.product_title,
            "target_category": self.target_category,
            "retailer_id": self.retailer_id,
            "feedback_type": self.feedback_type,
            "reason_note": self.reason_note,
            "garment_category": self.garment_category,
            "garment_color": self.garment_color,
            "compatibility_score": self.compatibility_score,
            "feature_snapshot": dict(self.feature_snapshot) if isinstance(self.feature_snapshot, dict) else None,
            "signal_type": self.signal_type,
            "data_environment": self.data_environment,
            "snapshot_status": self.snapshot_status,
            "product_availability_at_feedback": self.product_availability_at_feedback,
            "created_at": self.created_at,
        }
        if isinstance(self.engine_config, dict) and self.engine_config:
            payload["engine_config"] = dict(self.engine_config)
        if self.outfit_id:
            payload["outfit_id"] = self.outfit_id
        if self.selected_product_ids:
            payload["selected_product_ids"] = list(self.selected_product_ids)
        if isinstance(self.outfit_snapshot, dict):
            payload["outfit_snapshot"] = dict(self.outfit_snapshot)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload
