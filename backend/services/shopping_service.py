"""
Shopping Service Facade for FastAPI.

Preserves all existing multi-provider shopping retrieval, ranking, retailer selection,
deduplication, caching, telemetry, and price filtering logic inside `backend/shopping/`.
Completely independent of the LLM provider.
"""

from __future__ import annotations

import asyncio
from typing import Any

from backend.core.auth import validate_supabase_token
from backend.shopping.models import (
    PRODUCT_CATEGORIES,
    SUPPORTED_RETAILERS,
    ShoppingFilter,
    UserProfileContext,
)
from backend.shopping.providers.factory import get_provider_status_info
from backend.shopping.service import (
    asearch_and_rank_products,
    fetch_user_profile_context_from_supabase,
)


def get_shopping_config_payload() -> dict[str, Any]:
    """Return existing shopping multi-provider status & supported retailers/categories."""
    info = get_provider_status_info()
    return {
        "ok": True,
        **info,
        "supported_retailers": SUPPORTED_RETAILERS,
        "supported_categories": PRODUCT_CATEGORIES,
    }


async def execute_shopping_search(
    *,
    query: str | None = None,
    category: str | None = "all",
    retailer_id: str | None = "all",
    retailers: list[str] | None = None,
    color: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    limit: int = 24,
    raw_user_context: dict[str, Any] | None = None,
    auth_header: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run existing async shopping search & ranking pipeline."""
    filter_params = ShoppingFilter(
        query=query,
        category=category or "all",
        retailer_id=retailer_id or "all",
        retailers=[str(r) for r in retailers] if retailers else None,
        color=color,
        min_price=min_price,
        max_price=max_price,
        limit=max(1, min(limit, 60)),
    )

    user_context: UserProfileContext | None = None
    if raw_user_context and isinstance(raw_user_context, dict):
        user_context = UserProfileContext(
            user_id=raw_user_context.get("user_id"),
            skin_tone_category=raw_user_context.get("skin_tone_category"),
            undertone_code=raw_user_context.get("undertone_code"),
            palette_name=raw_user_context.get("palette_name"),
            palette_core_colors=raw_user_context.get("palette_core_colors") or [],
            palette_avoid_colors=raw_user_context.get("palette_avoid_colors") or [],
            face_shape=raw_user_context.get("face_shape"),
            body_proportion=raw_user_context.get("body_proportion"),
            preferred_styles=raw_user_context.get("preferred_styles") or [],
            favorite_colors=raw_user_context.get("favorite_colors") or [],
            clothing_sizes=raw_user_context.get("clothing_sizes") or {},
            fit_preferences=raw_user_context.get("fit_preferences") or [],
            budget_tier=raw_user_context.get("budget_tier", "mid"),
            wardrobe_categories=raw_user_context.get("wardrobe_categories") or [],
        )
    elif auth_header:
        verified_user = await asyncio.to_thread(validate_supabase_token, auth_header)
        if verified_user:
            user_context = await asyncio.to_thread(
                fetch_user_profile_context_from_supabase,
                verified_user["id"],
                auth_header,
            )

    res = await asearch_and_rank_products(filter_params, user_context)
    status_code = 200 if res.get("ok") else 503
    return status_code, res
