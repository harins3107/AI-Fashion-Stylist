"""
Canonical Product Deduplication & Metadata Merging Across Shopping Providers.

Rules:
1. Amazon India: Primary identity is verified ASIN. Also conservatively merges
   a SerpApi Amazon listing (missing ASIN) into an Amazon Data listing (with ASIN)
   when normalized title similarity >= 0.85 and INR price is within 12%.
2. Non-Amazon retailers: Primary identity is normalized direct product URL (when non-Google).
   Secondary conservative match requires same retailer_id + non-conflicting brands +
   title token Jaccard >= 0.85 + non-conflicting colors + INR price within 12%.
   Never merges merely similar products from different brands.
3. Merging preserves the best verified URL (preferring direct_product_page over
   google_shopping_offer), keeps all non-empty richer metadata (ASIN, MRP, rating,
   reviews, availability, variants, image), and records provider provenance cleanly.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import ProductCandidate
from .url_utils import (
    URL_TYPE_PRIORITY,
    classify_product_url,
    extract_asin,
    normalize_product_url,
)

_STOP_WORDS = frozenset(
    {
        "women",
        "womens",
        "women's",
        "girl",
        "girls",
        "for",
        "with",
        "and",
        "the",
        "in",
        "of",
        "on",
        "to",
        "by",
        "at",
    }
)


def _title_tokens(title: Optional[str]) -> Set[str]:
    if not title:
        return set()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", title.lower())
    return {t for t in cleaned.split() if len(t) > 1 and t not in _STOP_WORDS}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _prices_compatible(p1: Optional[float], p2: Optional[float]) -> bool:
    if p1 is None or p2 is None:
        return True
    diff = abs(p1 - p2)
    threshold = max(15.0, 0.12 * max(p1, p2))
    return diff <= threshold


def _brands_conflict(b1: Optional[str], b2: Optional[str]) -> bool:
    if not b1 or not b2:
        return False
    n1 = re.sub(r"[^a-z0-9]", "", b1.lower())
    n2 = re.sub(r"[^a-z0-9]", "", b2.lower())
    if not n1 or not n2:
        return False
    return n1 != n2 and n1 not in n2 and n2 not in n1


def _colors_conflict(c1: Optional[str], c2: Optional[str]) -> bool:
    if not c1 or not c2:
        return False
    n1 = c1.strip().lower()
    n2 = c2.strip().lower()
    if n1 in ("multi", "multicolor", "selected hue") or n2 in ("multi", "multicolor", "selected hue"):
        return False
    return n1 != n2 and n1 not in n2 and n2 not in n1


def _richness_score(p: ProductCandidate) -> int:
    url_type = p.url_type or classify_product_url(p.product_url)
    score = URL_TYPE_PRIORITY.get(url_type, 0) * 10
    if p.asin:
        score += 8
    if p.price is not None:
        score += 4
    if p.original_price is not None:
        score += 3
    if p.image_url:
        score += 3
    if p.rating is not None:
        score += 2
    if p.reviews is not None:
        score += 2
    if p.availability:
        score += 2
    if p.has_variations is not None:
        score += 1
    if p.brand:
        score += 2
    if p.description:
        score += 1
    return score


def _merge_two_candidates(primary: ProductCandidate, secondary: ProductCandidate) -> ProductCandidate:
    """
    Merge two records of the same canonical product, keeping the higher-priority
    product as base and filling any missing fields from the secondary without
    overwriting richer data. Preserves provenance from both providers.
    """
    if _richness_score(secondary) > _richness_score(primary):
        primary, secondary = secondary, primary

    merged = copy.deepcopy(primary)

    # Ensure url_type is set and keep highest-priority verified URL
    p_url_type = merged.url_type or classify_product_url(merged.product_url)
    s_url_type = secondary.url_type or classify_product_url(secondary.product_url)
    if URL_TYPE_PRIORITY.get(s_url_type, 0) > URL_TYPE_PRIORITY.get(p_url_type, 0) and secondary.product_url:
        merged.product_url = secondary.product_url
        merged.url_type = s_url_type
    else:
        merged.url_type = p_url_type

    # Fill missing fields without overwriting valid richer values
    if not merged.asin and secondary.asin:
        merged.asin = secondary.asin
    if not merged.brand and secondary.brand:
        merged.brand = secondary.brand
    if not merged.image_url and secondary.image_url:
        merged.image_url = secondary.image_url
    if merged.price is None and secondary.price is not None:
        merged.price = secondary.price
    if merged.original_price is None and secondary.original_price is not None:
        merged.original_price = secondary.original_price
    if not merged.color and secondary.color:
        merged.color = secondary.color
    if not merged.color_hex and secondary.color_hex:
        merged.color_hex = secondary.color_hex
    if not merged.category and secondary.category:
        merged.category = secondary.category
    if not merged.description and secondary.description:
        merged.description = secondary.description
    if merged.in_stock is None and secondary.in_stock is not None:
        merged.in_stock = secondary.in_stock
    if not merged.availability and secondary.availability:
        merged.availability = secondary.availability
    if merged.rating is None and secondary.rating is not None:
        merged.rating = secondary.rating
    if merged.reviews is None and secondary.reviews is not None:
        merged.reviews = secondary.reviews
    if merged.has_variations is None and secondary.has_variations is not None:
        merged.has_variations = secondary.has_variations

    # Preserve provenance metadata cleanly
    raw = dict(merged.raw_attributes or {})
    provenance: List[Dict[str, Any]] = list(raw.get("provider_provenance") or [])
    if not provenance:
        provenance.append(
            {
                "provider": primary.source_provider,
                "price": primary.price,
                "url_type": p_url_type,
                "retrieval_timestamp": primary.retrieval_timestamp,
            }
        )
    sec_prov = {
        "provider": secondary.source_provider,
        "price": secondary.price,
        "url_type": s_url_type,
        "retrieval_timestamp": secondary.retrieval_timestamp,
    }
    if sec_prov not in provenance:
        provenance.append(sec_prov)

    merged_providers = list(
        dict.fromkeys(
            [primary.source_provider, *(raw.get("merged_providers") or []), secondary.source_provider]
        )
    )
    sec_raw = dict(secondary.raw_attributes or {})
    merged_ids = list(
        dict.fromkeys(
            [
                str(primary.id),
                *(str(x) for x in (raw.get("merged_product_ids") or []) if x),
                str(secondary.id),
                *(str(x) for x in (sec_raw.get("merged_product_ids") or []) if x),
            ]
        )
    )
    raw["merged_providers"] = merged_providers
    raw["merged_product_ids"] = merged_ids
    raw["provider_provenance"] = provenance
    merged.raw_attributes = raw

    return merged


def merge_and_deduplicate_products(
    candidates: List[ProductCandidate],
) -> Tuple[List[ProductCandidate], Dict[str, int]]:
    """
    Deduplicate and canonically merge product records across providers.
    Returns (merged_candidates, dedupe_stats).
    """
    merged_list: List[ProductCandidate] = []
    asin_index: Dict[str, int] = {}
    url_index: Dict[str, int] = {}
    tokens_cache: List[Set[str]] = []

    asin_merges = 0
    url_merges = 0
    title_merges = 0

    for raw_cand in candidates:
        cand = copy.deepcopy(raw_cand)
        if not cand.asin:
            cand.asin = extract_asin(cand.product_url)
        if not cand.url_type or cand.url_type == "unknown":
            cand.url_type = classify_product_url(cand.product_url)

        cand_norm_url = normalize_product_url(cand.product_url)
        cand_tokens = _title_tokens(cand.title)

        matched_idx: Optional[int] = None
        match_reason: Optional[str] = None

        # 1. Exact ASIN match (Amazon primary identity)
        if cand.asin and cand.asin in asin_index:
            matched_idx = asin_index[cand.asin]
            match_reason = "asin"

        # 2. Exact normalized non-Google URL match
        if (
            matched_idx is None
            and cand_norm_url
            and "google." not in cand_norm_url
            and cand_norm_url in url_index
        ):
            matched_idx = url_index[cand_norm_url]
            match_reason = "url"

        # 3. Conservative retailer + brand + title + color + price match
        if matched_idx is None and cand_tokens:
            for idx, existing in enumerate(merged_list):
                if cand.retailer_id != existing.retailer_id:
                    continue
                if _brands_conflict(cand.brand, existing.brand):
                    continue
                if _colors_conflict(cand.color, existing.color):
                    continue
                if not _prices_compatible(cand.price, existing.price):
                    continue
                # Never merge two DIFFERENT verified ASINs
                if cand.asin and existing.asin and cand.asin != existing.asin:
                    continue

                sim = _jaccard(cand_tokens, tokens_cache[idx])
                if sim >= 0.85:
                    matched_idx = idx
                    match_reason = "title"
                    break

        if matched_idx is not None:
            combined = _merge_two_candidates(merged_list[matched_idx], cand)
            merged_list[matched_idx] = combined
            tokens_cache[matched_idx] = _title_tokens(combined.title)
            if combined.asin:
                asin_index[combined.asin] = matched_idx
            comb_norm = normalize_product_url(combined.product_url)
            if comb_norm and "google." not in comb_norm:
                url_index[comb_norm] = matched_idx

            if match_reason == "asin":
                asin_merges += 1
            elif match_reason == "url":
                url_merges += 1
            else:
                title_merges += 1
        else:
            new_idx = len(merged_list)
            merged_list.append(cand)
            tokens_cache.append(cand_tokens)
            if cand.asin:
                asin_index[cand.asin] = new_idx
            if cand_norm_url and "google." not in cand_norm_url:
                url_index[cand_norm_url] = new_idx

    stats = {
        "input_count": len(candidates),
        "output_count": len(merged_list),
        "merged_duplicates": asin_merges + url_merges + title_merges,
        "asin_merges": asin_merges,
        "url_merges": url_merges,
        "title_merges": title_merges,
    }
    return merged_list, stats
