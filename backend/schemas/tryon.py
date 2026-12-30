"""Pydantic schemas for Virtual Try-On & Saved Looks endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PrepareGarmentRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    image: str | None = None
    garment_image: str | None = None
    image_data_url: str | None = None
    category: str = "upper_body"
    name: str = "Uploaded Garment"


class TryOnExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    person_image: str | None = None
    person: str | None = None
    garment_image: str | None = None
    garment: str | None = None
    bottom_image: str | None = None
    bottom: str | None = None
    category: str = "upper_body"
    mode: str | None = None
    wardrobe_item_id: str | None = None


class SaveLookRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str | None = None
    name: str = "Curated Look"
    items: list[dict[str, Any]] = Field(default_factory=list)
    result_data_url: str | None = None
    person_data_url: str | None = None


class DeleteLookRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    look_id: str | None = None
    id: str | None = None
