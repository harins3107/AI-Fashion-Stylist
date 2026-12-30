"""AI API router: status, usage, Stylist Chat, Garment Vision, Outfit Recommendations, and Shopping AI helpers."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse

from backend.ai.features import (
    run_garment_analysis,
    run_outfit_recommendations,
    run_product_comparison,
    run_shopping_query_interpretation,
    run_stylist_chat,
)
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.core.auth import validate_supabase_token
from backend.core.image_utils import decode_data_url_bytes
from backend.schemas.ai import (
    GarmentAnalyzeRequest,
    OutfitRecommendRequest,
    ProductCompareRequest,
    ShoppingQueryInterpretRequest,
    StylistChatRequest,
)

router = APIRouter(prefix="/api/ai", tags=["AI Stylist & Models"])


def _get_manager(request: Request) -> AIModelManager:
    mgr = getattr(request.app.state, "ai_manager", None)
    return mgr if isinstance(mgr, AIModelManager) else get_ai_manager()


def _error_status_code(res: dict[str, Any]) -> int:
    code = str(res.get("error_code") or "")
    cat = str(res.get("error_category") or "")
    if code == "UNAUTHORIZED":
        return 401
    if cat == "auth_error" or code in ("AI_AUTH_ERROR", "GEMINI_AUTH_ERROR"):
        return 502
    if cat == "user_error" or code in (
        "AI_INVALID_REQUEST",
        "EMPTY_IMAGE",
        "IMAGE_TOO_LARGE",
        "INVALID_IMAGE_FORMAT",
        "CONTEXT_LENGTH_EXCEEDED",
        "MALFORMED_JSON",
    ):
        return 400
    if cat in ("unavailable", "connection_error", "timeout", "rate_limit", "server_error") or code in (
        "OLLAMA_UNREACHABLE",
        "AI_ALL_PROVIDERS_FAILED",
        "PROVIDER_UNCONFIGURED",
        "GEMINI_RATE_LIMIT",
        "GEMINI_TIMEOUT",
    ):
        return 503
    return 400


@router.get("/status", summary="Check Gemini & Ollama AI provider status")
async def ai_status(request: Request) -> dict[str, Any]:
    manager = _get_manager(request)
    return await asyncio.to_thread(manager.get_status)


@router.get("/usage", summary="Local AI provider usage and latency metrics")
async def ai_usage(request: Request) -> dict[str, Any]:
    manager = _get_manager(request)
    return {
        "ok": True,
        "usage": manager.usage_tracker.get_summary(),
    }


@router.post("/stylist/chat", summary="AI Fashion Stylist multi-turn consultation")
async def stylist_chat(
    payload: StylistChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    user = await asyncio.to_thread(validate_supabase_token, authorization)
    if not user:
        return JSONResponse(
            status_code=401,
            content={
                "ok": False,
                "error_code": "UNAUTHORIZED",
                "error": "Authentication required. Please sign in to consult the AI Stylist.",
            },
        )

    messages_dicts = [m.model_dump(exclude_none=True) for m in payload.messages]
    manager = _get_manager(request)
    res = await asyncio.to_thread(
        run_stylist_chat,
        messages=messages_dicts,
        user_context=payload.user_context,
        model_override=payload.model,
        manager=manager,
    )
    status_code = 200 if res.get("ok") else _error_status_code(res)
    return JSONResponse(status_code=status_code, content=res)


@router.post("/wardrobe/analyze-garment", summary="Multimodal wardrobe garment image cataloging")
async def analyze_garment(
    payload: GarmentAnalyzeRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    user = await asyncio.to_thread(validate_supabase_token, authorization)
    if not user:
        return JSONResponse(
            status_code=401,
            content={
                "ok": False,
                "error_code": "UNAUTHORIZED",
                "error": "Authentication required. Please sign in to analyze wardrobe garments.",
            },
        )

    img_data_url = payload.image or payload.image_data_url
    if not img_data_url or not isinstance(img_data_url, str):
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "error": "No garment image provided. Pass a base64 or data URL in 'image'.",
            },
        )

    try:
        raw_bytes, mime_type = decode_data_url_bytes(img_data_url)
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": f"Invalid base64 image data: {exc}"},
        )

    manager = _get_manager(request)
    res = await asyncio.to_thread(
        run_garment_analysis,
        image_bytes=raw_bytes,
        filename=payload.filename,
        image_mime_type=mime_type,
        model_override=payload.model,
        manager=manager,
    )
    status_code = 200 if res.get("ok") else _error_status_code(res)
    return JSONResponse(status_code=status_code, content=res)


@router.post("/outfits/recommend", summary="Wardrobe-aware outfit recommendations")
async def recommend_outfits(
    payload: OutfitRecommendRequest,
    request: Request,
) -> JSONResponse:
    manager = _get_manager(request)
    res = await asyncio.to_thread(
        run_outfit_recommendations,
        occasion=payload.occasion,
        weather=payload.weather,
        mood=payload.mood,
        count=payload.count,
        user_context=payload.user_context,
        manager=manager,
    )
    status_code = 200 if res.get("ok") else _error_status_code(res)
    return JSONResponse(status_code=status_code, content=res)


@router.post("/shopping/interpret-query", summary="Interpret natural-language shopping query into structured filters")
async def interpret_shopping_query(
    payload: ShoppingQueryInterpretRequest,
    request: Request,
) -> JSONResponse:
    manager = _get_manager(request)
    res = await asyncio.to_thread(
        run_shopping_query_interpretation,
        natural_query=payload.query,
        user_context=payload.user_context,
        manager=manager,
    )
    status_code = 200 if res.get("ok") else _error_status_code(res)
    return JSONResponse(status_code=status_code, content=res)


@router.post("/shopping/compare", summary="Compare retrieved shopping products with AI reasoning")
async def compare_products(
    payload: ProductCompareRequest,
    request: Request,
) -> JSONResponse:
    manager = _get_manager(request)
    res = await asyncio.to_thread(
        run_product_comparison,
        products=payload.products,
        criteria=payload.criteria,
        user_context=payload.user_context,
        manager=manager,
    )
    status_code = 200 if res.get("ok") else _error_status_code(res)
    return JSONResponse(status_code=status_code, content=res)
