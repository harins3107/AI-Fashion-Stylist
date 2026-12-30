"""Computer Vision personal analysis, skin tone, sample image, and desktop capture router."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from backend.schemas.analysis import (
    DesktopCaptureRequest,
    PersonalAnalyzeRequest,
    SkinToneAnalyzeRequest,
)
from backend.services.analysis_service import (
    capture_from_desktop_camera,
    load_sample_image,
    resolve_local_image_path,
    run_personal_analysis_pipeline,
    run_skin_tone_pipeline,
)

router = APIRouter(prefix="/api", tags=["Personal Analysis & CV"])


@router.get("/sample", summary="Load a sample test image")
async def get_sample(
    name: str = Query(default="portrait"),
    kind: str = Query(default="face"),
) -> dict[str, Any]:
    return await asyncio.to_thread(load_sample_image, kind=kind, name=name)


@router.get("/image", summary="Serve an image file by local path")
async def get_image(path: str = Query(default="")) -> FileResponse:
    resolved = resolve_local_image_path(path)
    if resolved is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path=str(resolved), media_type="image/jpeg")


@router.post("/capture-desktop", summary="Capture a face or body photo from the desktop OpenCV camera")
async def capture_desktop(payload: DesktopCaptureRequest) -> JSONResponse:
    try:
        res = await asyncio.to_thread(capture_from_desktop_camera, kind=payload.kind)
        return JSONResponse(status_code=200, content=res)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)})


@router.post("/skin-tone", summary="Analyze facial skin tone and seasonal undertone")
async def analyze_skin_tone(payload: SkinToneAnalyzeRequest) -> JSONResponse:
    try:
        face_img = payload.face_image or payload.image
        status_code, res = await asyncio.to_thread(run_skin_tone_pipeline, face_img)
        return JSONResponse(status_code=status_code, content=res)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Skin tone analysis error: {exc}"},
        )


@router.post("/analyze", summary="Run combined Face + Body personal proportion analysis")
async def analyze_personal(payload: PersonalAnalyzeRequest) -> JSONResponse:
    try:
        status_code, res = await asyncio.to_thread(
            run_personal_analysis_pipeline,
            payload.face_image,
            payload.body_image,
        )
        return JSONResponse(status_code=status_code, content=res)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"Analysis failed: {exc}"},
        )
