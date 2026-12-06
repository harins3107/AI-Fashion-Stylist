"""
Shopping Studio Service
Coordinates search provider retrieval, user style profile context fetching,
and profile-aware candidate ranking.
"""

from typing import List, Dict, Any, Optional
import os
import json
import urllib.request
from .models import ShoppingFilter, UserProfileContext, ScoredProduct
from .providers.factory import get_active_provider, get_provider_status_info
from .ranking import ShoppingRankingEngine
from ..ai.ollama_service import SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, generate_stylist_chat, check_ollama_status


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
    except Exception as e:
        print(f"[ShoppingService] Could not fetch user preferences: {e}")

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

                # Extract undertone and palette
                undertone = meas.get("undertone") or raw.get("undertone") or {}
                ctx.undertone_code = undertone.get("undertone_code")

                palette = recom.get("palette") or raw.get("palette") or {}
                ctx.palette_name = palette.get("palette_name")
                ctx.palette_core_colors = palette.get("core_colors") or []
                ctx.palette_avoid_colors = palette.get("avoid_colors") or []
    except Exception as e:
        print(f"[ShoppingService] Could not fetch skin analysis: {e}")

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
    except Exception as e:
        print(f"[ShoppingService] Could not fetch biometric analysis: {e}")

    # 4. Fetch wardrobe item categories
    try:
        url = f"{SUPABASE_URL}/rest/v1/wardrobe_items?user_id=eq.{user_id}&select=category"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and isinstance(data, list):
                categories = {item["category"].lower() for item in data if item.get("category")}
                ctx.wardrobe_categories = list(categories)
    except Exception as e:
        print(f"[ShoppingService] Could not fetch wardrobe items: {e}")

    return ctx


def search_and_rank_products(
    filter_params: ShoppingFilter,
    user_context: Optional[UserProfileContext] = None,
) -> Dict[str, Any]:
    """
    End-to-end shopping search:
    1. Retrieves real candidates from active search provider.
    2. Ranks candidates via transparent ShoppingRankingEngine.
    3. Returns products, provider status, and applied criteria.
    """
    provider = get_active_provider()
    candidates = provider.search_products(filter_params)

    ranking_engine = ShoppingRankingEngine()
    scored_products = ranking_engine.rank_products(candidates, user_context)

    provider_info = get_provider_status_info()

    return {
        "ok": True,
        "provider": provider_info,
        "count": len(scored_products),
        "products": [sp.to_dict() for sp in scored_products],
        "applied_filters": {
            "query": filter_params.query,
            "category": filter_params.category,
            "retailer_id": filter_params.retailer_id,
            "color": filter_params.color,
            "min_price": filter_params.min_price,
            "max_price": filter_params.max_price,
        },
        "user_profile_applied": bool(
            user_context and (user_context.skin_tone_category or user_context.preferred_styles)
        ),
    }
