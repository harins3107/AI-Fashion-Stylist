"""Pydantic schemas for AI Stylist, Wardrobe Vision, Outfits, and Shopping AI helpers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessageIn(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str | None = Field(default=None, description="Message role: user, assistant, or stylist")
    sender: str | None = Field(default=None, description="Legacy alias for role")
    content: str = Field(..., min_length=1, description="Message text content")


class StylistChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    messages: list[ChatMessageIn] = Field(..., min_length=1)
    user_context: dict[str, Any] | None = None
    model: str | None = None


class GarmentAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    image: str | None = None
    image_data_url: str | None = None
    filename: str | None = None
    model: str | None = None


class OutfitRecommendRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    occasion: str = Field(..., min_length=1, max_length=200)
    weather: str | None = Field(default=None, max_length=120)
    mood: str | None = Field(default=None, max_length=120)
    count: int = Field(default=3, ge=1, le=5)
    user_context: dict[str, Any] | None = None


class ShoppingQueryInterpretRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    query: str = Field(..., min_length=1, max_length=500)
    user_context: dict[str, Any] | None = None


class ProductCompareRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    products: list[dict[str, Any]] = Field(..., min_length=2, max_length=6)
    criteria: str | None = Field(default=None, max_length=400)
    user_context: dict[str, Any] | None = None
