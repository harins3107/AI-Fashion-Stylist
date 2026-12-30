"""
Shopping Studio Service
Coordinates async multi-retailer product retrieval, query parsing,
user style profile context fetching, and profile-aware candidate ranking.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.request
from typing import Any, Dict, List, Optional

from ..ai.ollama_service import SUPABASE_PUBLISHABLE_KEY, SUPABASE_URL
from .models import (
    ProviderSearchResult,
    ShoppingFilter,
    UserProfileContext,
)
from .providers.base import BaseProductSearchProvider
from .providers.factory import get_active_provider, get_provider_status_info
from .ranking import ShoppingRankingEngine
from .retailers import normalize_retailer_list, parse_shopping_query

logger = logging.getLogger("ai_fashion_stylist.shopping.service")


def fetch_user_profile_context_from_supabase(
    user_id: str,
    auth_header: Optional[str] = None,
) -> UserProfileContext:
    """
    Retrieve genuine style profile context from Supabase using user credentials.
    Honors Row Level Security and uses only fields that genuinely exist in the schema.
    Treats missing/unrecorded fields as None/empty.
    """
    ctx = UserProfileContext(user_id=user_id)
    if not auth_header:
        return ctx

    headers = {
        "apikey": SUPABASE_PUBLISHABLE_KEY,
        "Authorization": auth_header,
        "Accept": "application/json",
    }

    # 1. Fetch user preferences
    try:
        url = f"{SUPABASE_URL}/rest/v1/user_preferences?user_id=eq.{user_id}&select=*"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and isinstance(data, list) and len(data) > 0:
                pref = data[0]
                ctx.preferred_styles = pref.get("preferred_styles") or []
                ctx.favorite_colors = pref.get("favorite_colors") or []
                ctx.clothing_sizes = pref.get("clothing_sizes") or {}
                ctx.fit_preferences = pref.get("fit_preferences") or []
                ctx.budget_tier = pref.get("budget_tier") or "mid"
    except Exception as exc:
        logger.warning("Could not fetch user preferences: %s", exc)

    # 2. Fetch skin tone analysis from analysis_results
    try:
        url = (
            f"{SUPABASE_URL}/rest/v1/analysis_results?"
            f"user_id=eq.{user_id}&analysis_type=in.(skin,skin_tone)&"
            f"order=created_at.desc&limit=1&select=*"
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and isinstance(data, list) and len(data) > 0:
                row = data[0]
                ctx.skin_tone_category = row.get("classification")
                meas = row.get("measurements") or {}
                recom = row.get("recommendations") or {}
                raw = row.get("raw_output") or {}

                undertone = meas.get("undertone") or raw.get("undertone") or {}
                ctx.undertone_code = undertone.get("undertone_code")

                palette = recom.get("palette") or raw.get("palette") or {}
                ctx.palette_name = palette.get("palette_name")
                ctx.palette_core_colors = palette.get("core_colors") or []
                ctx.palette_avoid_colors = palette.get("avoid_colors") or []
    except Exception as exc:
        logger.warning("Could not fetch skin analysis: %s", exc)

    # 3. Fetch face and body analysis from analysis_results
    try:
        url = (
            f"{SUPABASE_URL}/rest/v1/analysis_results?"
            f"user_id=eq.{user_id}&analysis_type=in.(face,body,full)&"
            f"order=created_at.desc&limit=1&select=*"
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and isinstance(data, list) and len(data) > 0:
                row = data[0]
                a_type = row.get("analysis_type")
                if a_type in ["face", "full"]:
                    ctx.face_shape = row.get("classification")
                if a_type in ["body", "full"]:
                    ctx.body_proportion = row.get("classification")
    except Exception as exc:
        logger.warning("Could not fetch biometric analysis: %s", exc)

    # 4. Fetch wardrobe item categories
    try:
        url = f"{SUPABASE_URL}/rest/v1/wardrobe_items?user_id=eq.{user_id}&select=category"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and isinstance(data, list):
                categories = {item["category"].lower() for item in data if item.get("category")}
                ctx.wardrobe_categories = list(categories)
    except Exception as exc:
        logger.warning("Could not fetch wardrobe items: %s", exc)

    return ctx


async def asearch_and_rank_products(
    filter_params: ShoppingFilter,
    user_context: Optional[UserProfileContext] = None,
    provider_override: Optional[BaseProductSearchProvider] = None,
) -> Dict[str, Any]:
    """
    Async end-to-end multi-retailer shopping search:
    1. Parses inline constraints (e.g. 'under ₹1,000') alongside explicit UI filters.
    2. Retrieves verified candidates asynchronously across requested retailers.
    3. Ranks candidates via ShoppingRankingEngine.
    4. Returns ranked products, parsed filters, per-retailer statuses, search metadata,
       and search duration without exposing secrets.
    """
    t0 = time.perf_counter()
    provider = provider_override or get_active_provider()
    requested_retailers = normalize_retailer_list(
        retailers=filter_params.retailers,
        retailer_id=filter_params.retailer_id,
    )
    parsed = parse_shopping_query(
        raw_query=filter_params.query,
        explicit_min_price=filter_params.min_price,
        explicit_max_price=filter_params.max_price,
        explicit_color=filter_params.color,
        explicit_category=filter_params.category,
    )

    provider_result: ProviderSearchResult = await provider.asearch_with_metadata(filter_params)

    ranking_engine = ShoppingRankingEngine()
    scored_products = ranking_engine.rank_products(provider_result.candidates, user_context)

    duration_ms = int((time.perf_counter() - t0) * 1000)
    provider_info = get_provider_status_info()
    # Reflect override provider accurately if injected (e.g. tests)
    if provider_override is not None:
        provider_info["active_provider_id"] = provider.provider_id
        provider_info["active_provider_name"] = provider.provider_name
        provider_info["is_configured"] = provider.is_configured
        provider_info["is_live"] = provider.is_live

    statuses_dicts = [s.to_dict() for s in provider_result.retailer_statuses]
    succeeded_ids = [s.retailer_id for s in provider_result.retailer_statuses if s.status == "success"]
    empty_ids = [s.retailer_id for s in provider_result.retailer_statuses if s.status == "empty"]
    failed_ids = [
        s.retailer_id
        for s in provider_result.retailer_statuses
        if s.status in ("error", "timeout", "unconfigured")
    ]

    all_failed = bool(statuses_dicts) and len(failed_ids) == len(statuses_dicts)
    response: Dict[str, Any] = {
        "ok": not all_failed,
        "provider": provider_info,
        "count": len(scored_products),
        "products": [sp.to_dict() for sp in scored_products],
        "applied_filters": {
            "query": filter_params.query,
            "category": parsed["category"],
            "retailer_id": (
                requested_retailers[0] if len(requested_retailers) == 1 else "all"
            ),
            "retailers": requested_retailers,
            "color": parsed["color"],
            "min_price": parsed["min_price"],
            "max_price": parsed["max_price"],
        },
        "parsed_filters": {
            **parsed,
            "retailers": requested_retailers,
        },
        "retailer_statuses": statuses_dicts,
        "search_metadata": {
            "provider_id": provider.provider_id,
            "provider_name": provider.provider_name,
            "is_live": provider.is_live,
            "cache_hit": provider_result.cache_hit,
            "api_calls_made": provider_result.api_calls_made,
            "fallback_activated": provider_result.fallback_activated,
            "fallback_provider_id": provider_result.fallback_provider_id,
            "dedupe_stats": provider_result.dedupe_stats,
            "provider_events": provider_result.provider_events,
            "retailers_requested": requested_retailers,
            "retailers_succeeded": succeeded_ids,
            "retailers_empty": empty_ids,
            "retailers_failed": failed_ids,
        },
        "search_duration_ms": duration_ms,
        "user_profile_applied": bool(
            user_context and (user_context.skin_tone_category or user_context.preferred_styles)
        ),
    }

    if provider_result.error and all_failed:
        response["error"] = provider_result.error

    return response


def search_and_rank_products(
    filter_params: ShoppingFilter,
    user_context: Optional[UserProfileContext] = None,
    provider_override: Optional[BaseProductSearchProvider] = None,
) -> Dict[str, Any]:
    """Synchronous entry point for HTTP handlers and CLI tests."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                asearch_and_rank_products(filter_params, user_context, provider_override),
            ).result()

    return asyncio.run(asearch_and_rank_products(filter_params, user_context, provider_override))
