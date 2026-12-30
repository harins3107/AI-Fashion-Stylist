"""FastAPI API router aggregation."""

from fastapi import APIRouter

from .aesthera import router as aesthera_router
from .ai import router as ai_router
from .analysis import router as analysis_router
from .health import router as health_router
from .matching import router as matching_router
from .shopping import router as shopping_router
from .tryon import router as tryon_router


def build_api_router() -> APIRouter:
    """Create the root router combining all feature routers."""
    root = APIRouter()
    root.include_router(health_router)
    root.include_router(ai_router)
    root.include_router(aesthera_router)
    root.include_router(matching_router)
    root.include_router(shopping_router)
    root.include_router(tryon_router)
    root.include_router(analysis_router)
    return root


__all__ = [
    "build_api_router",
    "aesthera_router",
    "ai_router",
    "analysis_router",
    "health_router",
    "matching_router",
    "shopping_router",
    "tryon_router",
]
