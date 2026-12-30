"""Health check and Personal Analysis test harness HTML endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from backend.core.config import get_settings
from backend.shopping.providers.factory import get_provider_status_info

router = APIRouter(tags=["Health & UI"])


def _build_health_payload() -> dict[str, Any]:
    settings = get_settings()
    shopping_info = get_provider_status_info()
    return {
        "ok": True,
        "status": "healthy",
        "service": "ai-fashion-stylist",
        "framework": "fastapi",
        "version": settings.app_version,
        "ai": {
            "primary_provider": settings.ai_primary_provider,
            "fallback_provider": settings.ai_fallback_provider,
            "fallback_enabled": settings.ai_fallback_enabled,
            "gemini_configured": settings.gemini_configured,
            "gemini_model": settings.gemini_model,
            "ollama_base_url": settings.ollama_base_url,
            "ollama_model": settings.ollama_chat_model,
        },
        "shopping": {
            "active_provider_id": shopping_info.get("active_provider_id"),
            "is_live": shopping_info.get("is_live"),
            "is_configured": shopping_info.get("is_configured"),
        },
    }


@router.get("/health", summary="Backend health check")
async def health() -> dict[str, Any]:
    return _build_health_payload()


@router.get("/api/health", summary="API health check")
async def api_health() -> dict[str, Any]:
    return _build_health_payload()


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
@router.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
async def test_ui_home() -> HTMLResponse:
    from backend.ui import HTML_PAGE

    return HTMLResponse(content=HTML_PAGE, status_code=200)
