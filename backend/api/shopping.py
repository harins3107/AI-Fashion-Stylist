"""Shopping Studio API router preserving existing multi-provider architecture."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse

from backend.schemas.shopping import ShoppingSearchRequest
from backend.services.shopping_service import (
    execute_shopping_search,
    get_shopping_config_payload,
)

router = APIRouter(prefix="/api/shopping", tags=["Shopping Studio"])


@router.get("/config", summary="Get active multi-retailer shopping provider configuration")
async def shopping_config() -> dict[str, Any]:
    return get_shopping_config_payload()


@router.post("/search", summary="Search and rank products across canonical Indian retailers")
async def shopping_search(
    payload: ShoppingSearchRequest,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    try:
        status_code, res = await execute_shopping_search(
            query=payload.query,
            category=payload.category,
            retailer_id=payload.retailer_id,
            retailers=payload.retailers,
            color=payload.color,
            min_price=payload.min_price,
            max_price=payload.max_price,
            limit=payload.limit,
            raw_user_context=payload.user_context,
            auth_header=authorization,
        )
        return JSONResponse(status_code=status_code, content=res)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Shopping search failed: {exc}"},
        )
