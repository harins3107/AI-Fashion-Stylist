"""Pydantic schemas for Shopping Studio endpoints preserving Phase 1 & Phase 2A contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ShoppingSearchRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    query: str | None = None
    category: str | None = "all"
    retailer_id: str | None = "all"
    retailers: list[str] | None = None
    color: str | None = None
    min_price: float | None = None
    max_price: float | None = None
    limit: int = Field(default=24, ge=1, le=60)
    user_context: dict[str, Any] | None = None

    @field_validator("min_price", "max_price", mode="before")
    @classmethod
    def _coerce_optional_price(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        return float(value)
