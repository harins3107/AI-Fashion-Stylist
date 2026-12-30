"""
Feature-Specific Prompts & Structured Schemas for AI Fashion Stylist.

Keeps all AI prompts and JSON schemas organized separately from provider transport logic.
Preserves the existing stylist and garment-analysis prompts verbatim from `ollama_service.py`.
"""

from __future__ import annotations

import json
from typing import Any

from backend.ai.ollama_service import _build_stylist_system_prompt

# Preserved garment analysis prompt matching existing Ollama VLM prompt
GARMENT_ANALYSIS_PROMPT = (
    "Identify this clothing item. Return ONLY a JSON object:\n"
    "{\n"
    '  "name": "concise garment title",\n'
    '  "category": "Tops" | "Bottoms" | "Dresses" | "Outerwear" | "Shoes" | "Bags" | "Accessories",\n'
    '  "primary_color": "main visible color",\n'
    '  "secondary_color": "accent color or None",\n'
    '  "pattern": "Solid" | "Striped" | "Plaid" | "Floral" | "Graphic" | "Textured" | "Other",\n'
    '  "style": "Casual" | "Formal" | "Athletic" | "Streetwear" | "Minimalist" | "Workwear" | "Bohemian",\n'
    '  "details": "1-2 brief observations about cut, neckline, or fabric"\n'
    "}"
)

GARMENT_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "category": {
            "type": "string",
            "enum": [
                "Tops",
                "Bottoms",
                "Dresses",
                "Outerwear",
                "Shoes",
                "Bags",
                "Accessories",
            ],
        },
        "primary_color": {"type": "string"},
        "secondary_color": {"type": ["string", "null"]},
        "pattern": {"type": "string"},
        "style": {"type": "string"},
        "details": {"type": "string"},
    },
    "required": [
        "name",
        "category",
        "primary_color",
        "pattern",
        "style",
        "details",
    ],
}


def build_stylist_system_prompt(user_context: dict[str, Any] | None = None) -> str:
    """Delegate directly to the preserved stylist prompt builder in ollama_service."""
    return _build_stylist_system_prompt(user_context)


OUTFIT_RECOMMENDATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "outfits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "occasion": {"type": "string"},
                    "wardrobe_items_used": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "suggested_additions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "color_palette": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "styling_rationale": {"type": "string"},
                },
                "required": [
                    "title",
                    "occasion",
                    "wardrobe_items_used",
                    "suggested_additions",
                    "styling_rationale",
                ],
            },
        },
    },
    "required": ["summary", "outfits"],
}


def build_outfit_recommendation_prompt(
    *,
    occasion: str,
    weather: str | None = None,
    mood: str | None = None,
    count: int = 3,
    user_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build (system_instruction, user_prompt) for wardrobe-aware outfit recommendations."""
    system_instruction = (
        build_stylist_system_prompt(user_context)
        + "\n\nOUTPUT REQUIREMENT: Return ONLY valid JSON matching the requested schema. "
        "Only place items from CLIENT'S CURRENT DIGITAL WARDROBE in `wardrobe_items_used`; "
        "put any recommended new items in `suggested_additions`."
    )
    parts = [
        f"Create {max(1, min(count, 5))} distinct outfit recommendations for the occasion: {occasion}.",
    ]
    if weather:
        parts.append(f"Weather / Climate: {weather}.")
    if mood:
        parts.append(f"Desired Vibe / Mood: {mood}.")
    parts.append(
        "Return ONLY JSON with keys: `summary` (string) and `outfits` (array of objects with "
        "`title`, `occasion`, `wardrobe_items_used`, `suggested_additions`, `color_palette`, `styling_rationale`)."
    )
    return system_instruction, "\n".join(parts)


SHOPPING_QUERY_INTERPRETATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "search_query": {"type": "string"},
        "category": {
            "type": "string",
            "enum": [
                "all",
                "tops",
                "bottoms",
                "dresses",
                "outerwear",
                "footwear",
                "accessories",
                "ethnic",
            ],
        },
        "color": {"type": ["string", "null"]},
        "min_price_inr": {"type": ["number", "null"]},
        "max_price_inr": {"type": ["number", "null"]},
        "retailers": {"type": "array", "items": {"type": "string"}},
        "occasion": {"type": ["string", "null"]},
        "style_keywords": {"type": "array", "items": {"type": "string"}},
        "explanation": {"type": "string"},
    },
    "required": ["search_query", "category", "explanation"],
}


def build_shopping_query_interpretation_prompt(
    *,
    natural_query: str,
    user_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """
    Build (system_instruction, user_prompt) for translating a natural-language shopping request
    into structured search filters compatible with the independent shopping search pipeline.
    """
    system_instruction = (
        "You are a fashion shopping search query interpreter for Indian online fashion retailers "
        "(amazon_in, westside, meesho, max_fashion, savana). "
        "Convert a user's natural-language shopping request into clean structured filters. "
        "Never invent products, prices, or URLs. Return ONLY valid JSON."
    )
    ctx_snippet = ""
    if user_context:
        safe_ctx = {
            k: user_context[k]
            for k in (
                "skin_tone_category",
                "palette_name",
                "preferred_styles",
                "favorite_colors",
                "budget_tier",
            )
            if user_context.get(k)
        }
        if safe_ctx:
            ctx_snippet = f"\nOptional user style context: {json.dumps(safe_ctx)}"

    user_prompt = (
        f"User request: {natural_query.strip()}{ctx_snippet}\n\n"
        "Return ONLY JSON with keys:\n"
        "- `search_query`: concise clean product query string\n"
        "- `category`: one of all|tops|bottoms|dresses|outerwear|footwear|accessories|ethnic\n"
        "- `color`: primary color string or null\n"
        "- `min_price_inr`: number or null\n"
        "- `max_price_inr`: number or null\n"
        "- `retailers`: subset of ['amazon_in','westside','meesho','max_fashion','savana'] if explicitly requested, else []\n"
        "- `occasion`: string or null\n"
        "- `style_keywords`: list of concise keywords\n"
        "- `explanation`: 1-sentence explanation of how the query was interpreted"
    )
    return system_instruction, user_prompt


PRODUCT_COMPARISON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "recommended_product_index": {"type": ["integer", "null"]},
        "comparisons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "product_index": {"type": "integer"},
                    "title": {"type": "string"},
                    "pros": {"type": "array", "items": {"type": "string"}},
                    "cons": {"type": "array", "items": {"type": "string"}},
                    "best_for": {"type": "string"},
                },
                "required": ["product_index", "title", "pros", "cons", "best_for"],
            },
        },
        "styling_tip": {"type": "string"},
    },
    "required": ["summary", "comparisons", "styling_tip"],
}


def build_product_comparison_prompt(
    *,
    products: list[dict[str, Any]],
    criteria: str | None = None,
    user_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build (system_instruction, user_prompt) to compare shopping products honestly."""
    system_instruction = (
        "You are an objective fashion product advisor. Compare ONLY the products provided below. "
        "Do not fabricate specs, prices, ratings, or materials not present in the input. "
        "Return ONLY valid JSON."
    )
    sanitized_products = []
    for idx, p in enumerate(products[:6]):
        sanitized_products.append(
            {
                "product_index": idx,
                "title": p.get("title") or p.get("name") or f"Product {idx + 1}",
                "retailer": p.get("retailer") or p.get("brand"),
                "price": p.get("formatted_price") or p.get("price"),
                "color": p.get("color"),
                "category": p.get("category"),
                "rating": p.get("rating"),
                "description": (str(p.get("description") or ""))[:240] or None,
            }
        )

    parts = [f"Products to compare:\n{json.dumps(sanitized_products, indent=2)}"]
    if criteria:
        parts.append(f"User comparison priorities: {criteria}")
    if user_context:
        safe_ctx = {
            k: user_context[k]
            for k in (
                "face_shape",
                "body_type",
                "body_proportion",
                "skin_tone",
                "palette_name",
                "preferred_styles",
                "budget_tier",
            )
            if user_context.get(k)
        }
        if safe_ctx:
            parts.append(f"User profile context: {json.dumps(safe_ctx)}")

    parts.append(
        "Return ONLY JSON with keys: `summary`, `recommended_product_index` (0-based integer or null), "
        "`comparisons` (array of {product_index, title, pros, cons, best_for}), and `styling_tip`."
    )
    return system_instruction, "\n\n".join(parts)
