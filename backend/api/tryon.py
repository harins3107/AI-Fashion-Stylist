"""Virtual Try-On API router preserving existing CV/image try-on pipelines."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse

from backend.core.auth import validate_supabase_token
from backend.schemas.tryon import (
    DeleteLookRequest,
    PrepareGarmentRequest,
    SaveLookRequest,
    TryOnExecuteRequest,
)
from backend.services.tryon_service import (
    delete_user_look,
    execute_tryon_payload,
    get_tryon_presets_payload,
    list_user_saved_looks,
    prepare_garment_payload,
    save_user_look,
)

router = APIRouter(prefix="/api/try-on", tags=["Virtual Try-On"])


@router.get("/presets", summary="List preset studio models and garments for virtual try-on")
async def tryon_presets() -> dict[str, Any]:
    return await asyncio.to_thread(get_tryon_presets_payload)


@router.get("/looks", summary="List saved virtual try-on looks for current user")
async def tryon_looks(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    user = (
        await asyncio.to_thread(validate_supabase_token, authorization)
        if authorization
        else None
    )
    user_id = user["id"] if user else "guest"
    return await asyncio.to_thread(list_user_saved_looks, user_id)


@router.post("/prepare-garment", summary="Preprocess and segment an uploaded garment image")
async def prepare_garment(payload: PrepareGarmentRequest) -> JSONResponse:
    try:
        garment_image = payload.image or payload.garment_image or payload.image_data_url
        status_code, res = await asyncio.to_thread(
            prepare_garment_payload,
            garment_image=garment_image,
            category=payload.category,
            name=payload.name,
        )
        return JSONResponse(status_code=status_code, content=res)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Garment preparation error: {exc}"},
        )


@router.post("/execute", summary="Execute the Virtual Try-On image transfer pipeline")
async def execute_tryon(
    payload: TryOnExecuteRequest,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    user = (
        await asyncio.to_thread(validate_supabase_token, authorization)
        if authorization
        else None
    )
    user_id = user["id"] if user else None

    try:
        status_code, res = await asyncio.to_thread(
            execute_tryon_payload,
            person_image=payload.person_image or payload.person,
            garment_image=payload.garment_image or payload.garment,
            bottom_image=payload.bottom_image or payload.bottom,
            category=payload.category,
            user_id=user_id,
            wardrobe_item_id=payload.wardrobe_item_id,
        )
        return JSONResponse(status_code=status_code, content=res)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Virtual try-on execution error: {exc}"},
        )


@router.post("/save-look", summary="Save a virtual try-on look")
async def save_look(
    payload: SaveLookRequest,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    user = (
        await asyncio.to_thread(validate_supabase_token, authorization)
        if authorization
        else None
    )
    user_id = user["id"] if user else "guest"
    return await asyncio.to_thread(
        save_user_look,
        user_id=user_id,
        look_id=payload.id,
        name=payload.name,
        items=payload.items,
        result_data_url=payload.result_data_url,
        person_data_url=payload.person_data_url,
    )


@router.post("/delete-look", summary="Delete a saved virtual try-on look")
async def delete_look(
    payload: DeleteLookRequest,
    authorization: str | None = Header(default=None),
) -> JSONResponse:
    user = (
        await asyncio.to_thread(validate_supabase_token, authorization)
        if authorization
        else None
    )
    user_id = user["id"] if user else "guest"
    status_code, res = await asyncio.to_thread(
        delete_user_look,
        user_id=user_id,
        look_id=payload.look_id or payload.id,
    )
    return JSONResponse(status_code=status_code, content=res)
