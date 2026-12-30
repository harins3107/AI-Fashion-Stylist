"""
Phase 5 — Product Retrieval Bridge for Match My Outfit.

Integrates 100% with the existing multi-provider Shopping Studio router
(`backend.shopping.providers.factory.get_active_provider` -> `HybridShoppingRouter`)
and existing deduplication/URL classification utilities.

Never builds a second shopping provider system.
Never fabricates products, prices, ratings, retailer names, images, or URLs.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from backend.matching.knowledge_base import get_harmonious_colors
from backend.matching.models import GarmentAnalysisResult, StylingSpecification
from backend.shopping.deduplication import merge_and_deduplicate_products
from backend.shopping.models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from backend.shopping.providers.base import BaseProductSearchProvider
from backend.shopping.providers.factory import get_active_provider
from backend.shopping.retailers import normalize_retailer_list

# Map Match My Outfit target categories -> existing ShoppingFilter categories
_SHOPPING_CATEGORY_MAP: Dict[str, str] = {
    "footwear": "footwear",
    "dupatta": "accessories",
    "scarf": "accessories",
    "bottoms": "bottoms",
    "tops": "tops",
    "outerwear": "tops",
    "bags": "bags",
    "jewellery": "jewellery",
    "accessories": "accessories",
    "dresses": "dresses",
}


def build_category_search_query(
    *,
    target_category: str,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    alternatives_offset: int = 0,
) -> str:
    """
    Construct a concise, high-signal Indian retail search query for a single target category
    grounded in garment attributes, colour harmony, style, occasion, and comfort constraints.
    """
    cat = target_category.strip().lower()
    is_indian = garment.cultural_context == "indian"
    no_high_heels = any("no high heels" in c.lower() for c in spec.comfort_constraints) or any(
        "high heel" in s.lower() for s in spec.excluded_styles
    )
    want_comfort = any("comfort" in c.lower() or "flat" in c.lower() for c in spec.comfort_constraints)

    # Pick top non-excluded harmonious color or explicit user preferred color
    excluded_low = {c.lower() for c in spec.excluded_colors}
    harmonious, _ = get_harmonious_colors(garment.primary_color, spec.color_harmony_preference)
    candidate_colors = [
        c for c in [*spec.color_preferences, *harmonious]
        if c and c.lower() not in excluded_low
    ]

    # Rotate accent color slightly when user clicks "Show Alternatives"
    accent_color = ""
    if candidate_colors:
        idx = alternatives_offset % min(len(candidate_colors), 3)
        accent_color = candidate_colors[idx]

    style_word = ""
    if spec.style and spec.style.lower() not in ("classic", "casual"):
        style_word = spec.style.lower()

    sub_low = (garment.subcategory or garment.title or "").lower()
    is_saree_or_lehenga = any(k in sub_low for k in ("saree", "sari", "lehenga", "ghagra"))
    is_fusion = bool(spec.style and ("fusion" in spec.style.lower() or "indo-western" in spec.style.lower()))

    if cat == "footwear":
        if is_indian and not is_fusion:
            item_term = "embroidered jutti flats" if (no_high_heels or want_comfort) else "ethnic juttis sandals"
        elif is_fusion:
            item_term = "embroidered jutti loafers" if (no_high_heels or want_comfort) else "block heel sandals juttis"
        else:
            item_term = "loafers flat sandals" if (no_high_heels or want_comfort) else "block heel sandals"
        parts = [accent_color, item_term, "women"]
    elif cat == "dupatta":
        texture = "organza embroidered" if garment.embellishments or (spec.occasion and "cultural" in spec.occasion.lower()) else "chanderi silk"
        parts = [accent_color, texture, "dupatta"]
    elif cat == "scarf":
        parts = [accent_color, style_word, "stole scarf women"]
    elif cat == "bottoms":
        if is_indian and not is_fusion:
            item_term = "cotton palazzo trousers" if "minimal" not in (spec.style or "").lower() else "straight pants"
        else:
            item_term = "tailored trousers"
        parts = [accent_color, item_term, "women"]
    elif cat == "tops":
        if is_saree_or_lehenga:
            parts = [accent_color, "silk saree blouse readymade"]
        else:
            parts = [accent_color, style_word, "shirt top women"]
    elif cat == "outerwear":
        item_term = "structured blazer jacket" if (not is_indian or is_fusion) else "ethnic shrug jacket"
        parts = [accent_color, item_term, "women"]
    elif cat == "bags":
        item_term = "embroidered potli clutch bag" if (is_indian and not is_fusion) else "structured sling clutch bag"
        parts = [accent_color, item_term, "women"]
    elif cat == "jewellery":
        if is_fusion:
            item_term = "oxidized silver jhumka earrings"
        elif is_indian:
            item_term = "kundan jhumka earrings"
        else:
            item_term = "minimal gold earrings"
        parts = [accent_color if accent_color in ("gold", "silver", "pearl", "rose gold") else "", item_term, "women"]
    elif cat == "dresses":
        parts = [accent_color, style_word, "midi dress women"]
    else:
        parts = [accent_color, style_word, cat, "women"]

    cleaned = " ".join(p.strip() for p in parts if p and p.strip())
    return " ".join(cleaned.split())


def compute_per_item_budget_max(spec: StylingSpecification) -> Optional[float]:
    """Compute effective per-item budget ceiling respecting budget_scope."""
    if spec.budget_max_inr is None:
        return None
    n_cats = max(1, len(spec.required_categories))
    if spec.budget_scope == "total_outfit" and n_cats > 1:
        # Allocate generous share per category while capping well below total so combined outfit can stay under budget
        return round(spec.budget_max_inr / max(1.0, n_cats * 0.85), 2)
    return spec.budget_max_inr


async def retrieve_candidates_for_categories(
    *,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    alternatives_offset: int = 0,
    per_category_fetch_limit: int = 18,
    provider_override: Optional[BaseProductSearchProvider] = None,
) -> Dict[str, Any]:
    """
    Retrieve real product candidates for each required category using the existing
    Shopping Studio multi-provider router (`HybridShoppingRouter`).
    """
    provider = provider_override or get_active_provider()
    retailers = normalize_retailer_list(retailers=spec.preferred_retailers or None)
    per_item_max = compute_per_item_budget_max(spec)
    categories = list(spec.required_categories or ["footwear"])

    queries_used: Dict[str, str] = {}

    async def _fetch_one(target_cat: str) -> Tuple[str, List[ProductCandidate], List[RetailerSearchStatus], Optional[str]]:
        query_str = build_category_search_query(
            target_category=target_cat,
            garment=garment,
            spec=spec,
            alternatives_offset=alternatives_offset,
        )
        queries_used[target_cat] = query_str
        shop_filter = ShoppingFilter(
            query=query_str,
            category=_SHOPPING_CATEGORY_MAP.get(target_cat, "all"),
            retailer_id=retailers[0] if len(retailers) == 1 else "all",
            retailers=retailers,
            min_price=spec.budget_min_inr,
            max_price=per_item_max,
            limit=per_category_fetch_limit,
        )
        try:
            result: ProviderSearchResult = await provider.asearch_with_metadata(shop_filter)
            deduped, _ = merge_and_deduplicate_products(result.candidates)
            return target_cat, deduped, result.retailer_statuses, result.error
        except Exception as exc:
            return target_cat, [], [], f"Product retrieval failed for {target_cat}: {exc}"

    tasks = [_fetch_one(cat) for cat in categories]
    results = await asyncio.gather(*tasks)

    candidates_by_category: Dict[str, List[ProductCandidate]] = {}
    all_retailer_statuses: List[Dict[str, Any]] = []
    retrieval_errors: Dict[str, str] = {}

    for target_cat, cands, statuses, err in results:
        candidates_by_category[target_cat] = cands
        for st in statuses:
            st_dict = st.to_dict()
            st_dict["target_category"] = target_cat
            all_retailer_statuses.append(st_dict)
        if err:
            retrieval_errors[target_cat] = err

    return {
        "candidates_by_category": candidates_by_category,
        "search_queries_used": queries_used,
        "retailer_statuses": all_retailer_statuses,
        "retrieval_errors": retrieval_errors,
        "per_item_budget_max": per_item_max,
        "provider_id": provider.provider_id,
        "provider_name": provider.provider_name,
        "is_live": provider.is_live,
    }
