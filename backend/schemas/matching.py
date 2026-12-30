"""Pydantic v2 request schemas for Match My Outfit FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MatchGarmentAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: Optional[str] = None
    image: Optional[str] = None
    image_data_url: Optional[str] = None
    additional_images: Optional[List[str]] = None
    wardrobe_item_id: Optional[str] = None
    wardrobe_item: Optional[Dict[str, Any]] = None


class MatchIntentInterpretRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    styling_request: str = ""
    garment_analysis: Optional[Dict[str, Any]] = None
    customizations: Optional[Dict[str, Any]] = None


class MatchCustomizations(BaseModel):
    model_config = ConfigDict(extra="allow")

    required_categories: Optional[List[str]] = None
    occasion: Optional[str] = None
    style: Optional[str] = None
    color_preferences: Optional[List[str]] = None
    color_harmony_preference: Optional[str] = None
    budget_min_inr: Optional[float] = None
    budget_max_inr: Optional[float] = None
    comfort_constraints: Optional[List[str]] = None
    excluded_colors: Optional[List[str]] = None
    excluded_styles: Optional[List[str]] = None
    preferred_retailers: Optional[List[str]] = None

    @field_validator("budget_min_inr", "budget_max_inr", mode="before")
    @classmethod
    def _coerce_optional_budget(cls, value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        return float(value)


class MatchRecommendRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: Optional[str] = None
    image: Optional[str] = None
    image_data_url: Optional[str] = None
    additional_images: Optional[List[str]] = None
    wardrobe_item_id: Optional[str] = None
    wardrobe_item: Optional[Dict[str, Any]] = None
    garment_analysis: Optional[Dict[str, Any]] = None
    styling_request: str = ""
    customizations: Optional[MatchCustomizations] = None
    user_context: Optional[Dict[str, Any]] = None
    exclude_product_ids: List[str] = Field(default_factory=list)
    alternatives_offset: int = Field(default=0, ge=0, le=20)
    per_category_limit: int = Field(default=6, ge=1, le=12)
    use_ai_presentation: bool = True


class MatchFeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: str = Field(..., min_length=1)
    product_id: str = Field(..., min_length=1)
    product_title: str = Field(..., min_length=1)
    target_category: str = Field(..., min_length=1)
    retailer_id: Optional[str] = None
    feedback_type: Literal[
        "like",
        "dislike",
        "save_outfit",
        "choose_preferred_outfit",
        "request_alternatives",
        "reject_recommendation",
        "fit_comfort_mismatch",
        "color_style_unsuitable",
    ]
    reason_note: Optional[str] = Field(default=None, max_length=400)
    rejection_reason: Optional[str] = Field(default=None, max_length=400)
    garment_category: Optional[str] = None
    garment_color: Optional[str] = None
    compatibility_score: Optional[int] = Field(default=None, ge=0, le=100)
    feature_snapshot: Optional[Dict[str, Any]] = None
    outfit_id: Optional[str] = None
    selected_product_ids: Optional[List[str]] = None
    outfit_snapshot: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
