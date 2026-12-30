"""
High-Level AI Feature Services Routed Through AIModelManager.

Routes all AI-dependent application features through the central Gemini -> Ollama manager:
1. AI Stylist conversation (`stylist_chat`)
2. Garment image understanding (`analyze_garment_with_ai`)
3. Outfit recommendations & wardrobe-based outfit suggestions (`recommend_outfits`)
4. Natural-language shopping query interpretation (`interpret_shopping_query`)
5. Product comparisons (`compare_shopping_products`)

Keeps shopping retrieval, ranking, retailer selection, deduplication, price filtering,
CV pipelines, and Virtual Try-On completely independent from the LLM provider.
"""

from __future__ import annotations

import json
from typing import Any

from backend.ai.base import AIRequest, AIResponse
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.ai.ollama_service import (
    MAX_IMAGE_SIZE_BYTES,
    _clean_and_parse_garment_json,
    _normalize_garment_attributes,
    _prepare_vlm_image,
)
from backend.ai.prompts import (
    GARMENT_ANALYSIS_PROMPT,
    GARMENT_ANALYSIS_SCHEMA,
    OUTFIT_RECOMMENDATION_SCHEMA,
    PRODUCT_COMPARISON_SCHEMA,
    SHOPPING_QUERY_INTERPRETATION_SCHEMA,
    build_outfit_recommendation_prompt,
    build_product_comparison_prompt,
    build_shopping_query_interpretation_prompt,
    build_stylist_system_prompt,
)
from backend.shopping.retailers import CANONICAL_RETAILER_IDS, parse_shopping_query


def _attach_ai_meta(payload: dict[str, Any], resp: AIResponse) -> dict[str, Any]:
    """Attach consistent AI provider telemetry fields without breaking existing response contracts."""
    payload["provider"] = resp.provider
    payload["model"] = resp.model
    payload["fallback_used"] = resp.fallback_used
    payload["latency_ms"] = resp.latency_ms
    if resp.primary_provider:
        payload["primary_provider"] = resp.primary_provider
    if resp.fallback_reason:
        payload["fallback_reason"] = resp.fallback_reason
    if resp.usage:
        payload["usage"] = resp.usage
    if not resp.ok:
        payload["error"] = resp.error
        payload["error_code"] = resp.error_code
        payload["error_category"] = resp.error_category
    return payload


def _extract_json_object(resp: AIResponse) -> dict[str, Any] | None:
    if isinstance(resp.parsed_json, dict):
        return resp.parsed_json
    if not resp.content:
        return None
    parsed, _ = _clean_and_parse_garment_json(resp.content)
    if isinstance(parsed, dict):
        return parsed
    try:
        loaded = json.loads(resp.content)
        return loaded if isinstance(loaded, dict) else None
    except Exception:
        return None


def run_stylist_chat(
    *,
    messages: list[dict[str, str]],
    user_context: dict[str, Any] | None = None,
    model_override: str | None = None,
    manager: AIModelManager | None = None,
) -> dict[str, Any]:
    """1. AI Stylist conversation (preserves `{ok, reply, model}` contract + provider metadata)."""
    mgr = manager or get_ai_manager()
    system_prompt = build_stylist_system_prompt(user_context)
    req = AIRequest(
        feature="stylist_chat",
        messages=messages,
        system_instruction=system_prompt,
        temperature=0.65,
        max_output_tokens=700,
        model_override=model_override,
    )
    resp = mgr.generate(req)
    if not resp.ok:
        return _attach_ai_meta({"ok": False}, resp)

    return _attach_ai_meta(
        {
            "ok": True,
            "reply": resp.content,
        },
        resp,
    )


def run_garment_analysis(
    *,
    image_bytes: bytes,
    filename: str | None = None,
    image_mime_type: str = "image/jpeg",
    model_override: str | None = None,
    manager: AIModelManager | None = None,
) -> dict[str, Any]:
    """Wardrobe garment image cataloging via multimodal AI (Gemini primary -> Ollama VLM backup)."""
    if not image_bytes:
        return {
            "ok": False,
            "error_code": "EMPTY_IMAGE",
            "error": "No image data was provided.",
        }
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        return {
            "ok": False,
            "error_code": "IMAGE_TOO_LARGE",
            "error": f"Image exceeds maximum allowable size (10MB). Received {len(image_bytes)/(1024*1024):.1f}MB.",
        }

    # Validate image upfront (same decode check as existing Ollama pipeline)
    b64_preview, orig_dims, new_dims, prep_err = _prepare_vlm_image(image_bytes)
    if prep_err or not b64_preview:
        return {
            "ok": False,
            "error_code": "INVALID_IMAGE_FORMAT",
            "error": prep_err or "Could not decode image.",
        }

    mgr = manager or get_ai_manager()
    req = AIRequest(
        feature="garment_analysis",
        prompt=GARMENT_ANALYSIS_PROMPT,
        response_mime_type="application/json",
        response_schema=GARMENT_ANALYSIS_SCHEMA,
        image_bytes=image_bytes,
        image_mime_type=image_mime_type,
        temperature=0.2,
        max_output_tokens=350,
        model_override=model_override,
    )
    resp = mgr.generate(req)
    if not resp.ok:
        return _attach_ai_meta({"ok": False}, resp)

    parsed = _extract_json_object(resp)
    if not parsed:
        return _attach_ai_meta(
            {
                "ok": False,
                "error_code": "MALFORMED_JSON",
                "error": "Could not parse garment attributes JSON from AI output.",
                "raw_output": resp.content[:300],
            },
            resp,
        )

    garment_data = _normalize_garment_attributes(parsed)
    return _attach_ai_meta(
        {
            "ok": True,
            "garment": garment_data,
            "image_metadata": resp.metadata.get(
                "image_metadata",
                {
                    "original_dimensions": orig_dims,
                    "processed_dimensions": new_dims,
                },
            ),
        },
        resp,
    )


def run_outfit_recommendations(
    *,
    occasion: str,
    weather: str | None = None,
    mood: str | None = None,
    count: int = 3,
    user_context: dict[str, Any] | None = None,
    manager: AIModelManager | None = None,
) -> dict[str, Any]:
    """2 & 5. Outfit recommendations and wardrobe-based outfit suggestions."""
    mgr = manager or get_ai_manager()
    system_instruction, user_prompt = build_outfit_recommendation_prompt(
        occasion=occasion,
        weather=weather,
        mood=mood,
        count=count,
        user_context=user_context,
    )
    req = AIRequest(
        feature="outfit_recommendation",
        prompt=user_prompt,
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=OUTFIT_RECOMMENDATION_SCHEMA,
        temperature=0.65,
        max_output_tokens=1000,
    )
    resp = mgr.generate(req)
    if not resp.ok:
        return _attach_ai_meta({"ok": False}, resp)

    parsed = _extract_json_object(resp)
    if not parsed:
        return _attach_ai_meta(
            {
                "ok": True,
                "summary": resp.content,
                "outfits": [],
            },
            resp,
        )

    return _attach_ai_meta(
        {
            "ok": True,
            "summary": str(parsed.get("summary") or "").strip(),
            "outfits": parsed.get("outfits") if isinstance(parsed.get("outfits"), list) else [],
        },
        resp,
    )


def run_shopping_query_interpretation(
    *,
    natural_query: str,
    user_context: dict[str, Any] | None = None,
    manager: AIModelManager | None = None,
) -> dict[str, Any]:
    """
    3. Natural-language shopping query interpretation.
    Converts natural language into structured filters without replacing
    the deterministic shopping retrieval/ranking/filtering pipeline.
    """
    if not natural_query or not natural_query.strip():
        return {
            "ok": False,
            "error_code": "AI_INVALID_REQUEST",
            "error": "Please provide a shopping query to interpret.",
        }

    mgr = manager or get_ai_manager()
    # Deterministic parser always provides a baseline safety check for INR budget/color
    deterministic = parse_shopping_query(raw_query=natural_query)

    system_instruction, user_prompt = build_shopping_query_interpretation_prompt(
        natural_query=natural_query,
        user_context=user_context,
    )
    req = AIRequest(
        feature="shopping_query_interpretation",
        prompt=user_prompt,
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=SHOPPING_QUERY_INTERPRETATION_SCHEMA,
        temperature=0.2,
        max_output_tokens=400,
    )
    resp = mgr.generate(req)
    if not resp.ok:
        return _attach_ai_meta(
            {
                "ok": False,
                "deterministic_fallback_filters": deterministic,
            },
            resp,
        )

    parsed = _extract_json_object(resp) or {}
    raw_retailers = parsed.get("retailers") if isinstance(parsed.get("retailers"), list) else []
    valid_retailers = [
        str(r).strip().lower()
        for r in raw_retailers
        if str(r).strip().lower() in CANONICAL_RETAILER_IDS
    ]

    interpreted = {
        "search_query": str(parsed.get("search_query") or deterministic.get("clean_query") or natural_query).strip(),
        "category": str(parsed.get("category") or deterministic.get("category") or "all").strip().lower(),
        "color": parsed.get("color") or deterministic.get("color"),
        "min_price": parsed.get("min_price_inr") if parsed.get("min_price_inr") is not None else deterministic.get("min_price"),
        "max_price": parsed.get("max_price_inr") if parsed.get("max_price_inr") is not None else deterministic.get("max_price"),
        "retailers": valid_retailers,
        "occasion": parsed.get("occasion"),
        "style_keywords": parsed.get("style_keywords") if isinstance(parsed.get("style_keywords"), list) else [],
        "explanation": str(parsed.get("explanation") or "").strip(),
    }

    return _attach_ai_meta(
        {
            "ok": True,
            "interpreted_filters": interpreted,
        },
        resp,
    )


def run_product_comparison(
    *,
    products: list[dict[str, Any]],
    criteria: str | None = None,
    user_context: dict[str, Any] | None = None,
    manager: AIModelManager | None = None,
) -> dict[str, Any]:
    """4. AI-assisted comparison of retrieved shopping products."""
    if not products or len(products) < 2:
        return {
            "ok": False,
            "error_code": "AI_INVALID_REQUEST",
            "error": "Provide at least 2 products to compare.",
        }

    mgr = manager or get_ai_manager()
    system_instruction, user_prompt = build_product_comparison_prompt(
        products=products,
        criteria=criteria,
        user_context=user_context,
    )
    req = AIRequest(
        feature="product_comparison",
        prompt=user_prompt,
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=PRODUCT_COMPARISON_SCHEMA,
        temperature=0.35,
        max_output_tokens=900,
    )
    resp = mgr.generate(req)
    if not resp.ok:
        return _attach_ai_meta({"ok": False}, resp)

    parsed = _extract_json_object(resp)
    if not parsed:
        return _attach_ai_meta(
            {
                "ok": True,
                "comparison": {
                    "summary": resp.content,
                    "recommended_product_index": None,
                    "comparisons": [],
                    "styling_tip": "",
                },
            },
            resp,
        )

    return _attach_ai_meta(
        {
            "ok": True,
            "comparison": {
                "summary": str(parsed.get("summary") or "").strip(),
                "recommended_product_index": parsed.get("recommended_product_index"),
                "comparisons": parsed.get("comparisons") if isinstance(parsed.get("comparisons"), list) else [],
                "styling_tip": str(parsed.get("styling_tip") or "").strip(),
            },
        },
        resp,
    )
