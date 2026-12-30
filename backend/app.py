"""
FastAPI Application Factory for AI Fashion Stylist.

Configures:
- Application lifespan for shared AIModelManager initialization and clean shutdown
- CORS middleware for frontend development origins
- Modular API routers (Health, AI, Shopping, Virtual Try-On, Personal Analysis/CV)
- Clean, secret-safe error handling and automatic OpenAPI docs at `/docs`
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.ai.model_manager import AIModelManager, get_ai_manager, reset_ai_manager
from backend.api import build_api_router
from backend.core.config import Settings, get_settings, load_env, redact_secrets

logger = logging.getLogger("ai_fashion_stylist.app")


def create_app(
    *,
    settings: Settings | None = None,
    ai_manager: AIModelManager | None = None,
) -> FastAPI:
    """Create and configure the modular FastAPI application."""
    load_env()
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        load_env()
        manager = ai_manager or get_ai_manager()
        application.state.settings = resolved_settings
        application.state.ai_manager = manager
        logger.info(
            "AI Fashion Stylist FastAPI started (primary=%s, fallback=%s, fallback_enabled=%s)",
            resolved_settings.ai_primary_provider,
            resolved_settings.ai_fallback_provider,
            resolved_settings.ai_fallback_enabled,
        )
        try:
            yield
        finally:
            if ai_manager is not None:
                ai_manager.close()
            else:
                reset_ai_manager()
            logger.info("AI Fashion Stylist FastAPI shut down cleanly.")

    application = FastAPI(
        title=resolved_settings.app_title,
        version=resolved_settings.app_version,
        description=(
            "Modular FastAPI backend for AI Fashion Stylist with Google Gemini primary AI, "
            "local Ollama backup failover, Multi-Retailer Shopping Studio, Computer Vision "
            "Personal Analysis, and Virtual Try-On."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        safe_detail = redact_secrets(str(exc))
        logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, safe_detail)
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "error_code": "INTERNAL_SERVER_ERROR",
                "error": "An internal server error occurred.",
            },
        )

    application.state.settings = resolved_settings
    if ai_manager is not None:
        application.state.ai_manager = ai_manager

    application.include_router(build_api_router())
    return application


app = create_app()
