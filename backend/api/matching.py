"""FastAPI Router for Match My Outfit (`/api/match/*`)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import JSONResponse

from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.core.auth import validate_supabase_token
from backend.matching.feedback_store import get_feedback_store
from backend.matching.garment_analyzer import analyze_garment_for_matching
from backend.matching.intent_interpreter import interpret_styling_intent
from backend.matching.quality_monitor import compute_quality_monitoring_report
from backend.matching.service import (
    _SESSION_CACHE,
    _garment_from_dict,
    get_cached_feature_snapshot,
    get_cached_outfit_snapshot,
    get_matching_capabilities,
    run_match_my_outfit,
)
from backend.schemas.matching import (
    MatchFeedbackRequest,
    MatchGarmentAnalyzeRequest,
    MatchIntentInterpretRequest,
    MatchRecommendRequest,
)

router = APIRouter(prefix="/api/match", tags=["Match My Outfit"])


def _get_manager(request: Request) -> AIModelManager:
    mgr = getattr(request.app.state, "ai_manager", None)
    return mgr if isinstance(mgr, AIModelManager) else get_ai_manager()


@router.get("/capabilities", summary="Get Match My Outfit visual model and feature capabilities")
async def match_capabilities() -> dict[str, Any]:
    return get_matching_capabilities()


@router.post("/analyze-garment", summary="Analyze an uploaded garment photo or Digital Wardrobe item")
async def match_analyze_garment(
    payload: MatchGarmentAnalyzeRequest,
    request: Request,
) -> JSONResponse:
    session_id = (payload.session_id or "").strip() or f"match-{uuid.uuid4().hex[:10]}"
    img = payload.image or payload.image_data_url
    manager = _get_manager(request)

    ok, analysis, err_msg, err_code = await asyncio.to_thread(
        analyze_garment_for_matching,
        image_data_url=img,
        additional_images=payload.additional_images,
        wardrobe_item_id=payload.wardrobe_item_id,
        wardrobe_item=payload.wardrobe_item,
        manager=manager,
    )
    if not ok or analysis is None:
        status_code = 502 if err_code in ("AI_AUTH_ERROR", "GEMINI_AUTH_ERROR") else 400
        return JSONResponse(
            status_code=status_code,
            content={
                "ok": False,
                "session_id": session_id,
                "error": err_msg or "Garment analysis failed.",
                "error_code": err_code or "GARMENT_ANALYSIS_FAILED",
            },
        )

    _SESSION_CACHE.put(session_id, analysis)
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "session_id": session_id,
            "garment_analysis": analysis.to_dict(),
        },
    )


@router.post("/interpret-intent", summary="Interpret a natural-language styling request into structured filters")
async def match_interpret_intent(
    payload: MatchIntentInterpretRequest,
    request: Request,
) -> dict[str, Any]:
    garment = _garment_from_dict(payload.garment_analysis) if payload.garment_analysis else None
    manager = _get_manager(request)
    spec = await asyncio.to_thread(
        interpret_styling_intent,
        user_request=payload.styling_request,
        garment=garment,
        customizations=payload.customizations,
        use_ai=True,
        manager=manager,
    )
    return {
        "ok": True,
        "styling_spec": spec.to_dict(),
    }


@router.post("/recommend", summary="Generate or customise personalised matching product recommendations")
async def match_recommend(
    payload: MatchRecommendRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    manager = _get_manager(request)
    custom_dict = payload.customizations.model_dump(exclude_none=True) if payload.customizations else None

    result = await run_match_my_outfit(
        session_id=payload.session_id,
        image_data_url=payload.image or payload.image_data_url,
        additional_images=payload.additional_images,
        wardrobe_item_id=payload.wardrobe_item_id,
        wardrobe_item=payload.wardrobe_item,
        garment_analysis_override=payload.garment_analysis,
        styling_request=payload.styling_request,
        customizations=custom_dict,
        raw_user_context=payload.user_context,
        auth_header=authorization,
        exclude_product_ids=payload.exclude_product_ids,
        alternatives_offset=payload.alternatives_offset,
        per_category_limit=payload.per_category_limit,
        use_ai_presentation=payload.use_ai_presentation,
        manager=manager,
    )
    status_code = 200 if result.ok else (502 if result.error_code in ("AI_AUTH_ERROR", "GEMINI_AUTH_ERROR") else 400)
    return JSONResponse(status_code=status_code, content=result.to_dict())


async def _resolve_feedback_user_id(authorization: Optional[str]) -> tuple[Optional[str], Optional[JSONResponse]]:
    """
    Derive feedback actor identity strictly from server-side Supabase Auth validation.
    - No Authorization header -> ("guest", None) with mandatory session_id isolation on read/delete.
    - Valid Bearer token -> (verified_user_id, None).
    - Present but invalid/expired Authorization header -> (None, HTTP 401 JSONResponse);
      never silently downgrade an invalid token to "guest".
    """
    if not authorization or not authorization.strip():
        return "guest", None
    user = await asyncio.to_thread(validate_supabase_token, authorization)
    if not user or not user.get("id"):
        return None, JSONResponse(
            status_code=401,
            content={
                "ok": False,
                "error": "Invalid or expired authentication token.",
                "error_code": "UNAUTHORIZED",
            },
        )
    return str(user["id"]), None


@router.post("/feedback", summary="Store structured user feedback on a Match My Outfit recommendation")
async def match_record_feedback(
    payload: MatchFeedbackRequest,
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    user_id, auth_err = await _resolve_feedback_user_id(authorization)
    if auth_err is not None or user_id is None:
        return auth_err or JSONResponse(status_code=401, content={"ok": False, "error": "Unauthorized"})
    store = get_feedback_store()

    try:
        resolved_snapshot = (
            payload.feature_snapshot
            if payload.feature_snapshot is not None
            else get_cached_feature_snapshot(payload.session_id, payload.product_id)
        )
        resolved_outfit_snapshot = (
            payload.outfit_snapshot
            if payload.outfit_snapshot is not None
            else (
                get_cached_outfit_snapshot(payload.session_id, payload.outfit_id)
                if payload.outfit_id
                else None
            )
        )
        effective_reason = payload.reason_note or payload.rejection_reason
        from backend.ml.inference.ml_feature_flags import get_ml_feature_flags

        flags = get_ml_feature_flags()
        engine_cfg = {
            "active_engine": "outfit_intelligence_v2" if flags.outfit_intelligence_v2_enabled else "baseline_7dim_v1",
            "outfit_intelligence_v2_enabled": bool(flags.outfit_intelligence_v2_enabled),
            "model1_detector_enabled": bool(flags.model1_detector_enabled),
            "model2_visual_matcher_enabled": bool(flags.model2_visual_matcher_enabled),
            "model2_projection_head_enabled": bool(flags.model2_projection_head_enabled),
            "model3_ranker_enabled": bool(flags.model3_ranker_enabled),
        }
        record, deduplicated = await asyncio.to_thread(
            store.record_feedback_with_status,
            session_id=payload.session_id,
            user_id=user_id,
            product_id=payload.product_id,
            product_title=payload.product_title,
            target_category=payload.target_category,
            retailer_id=payload.retailer_id,
            feedback_type=payload.feedback_type,
            reason_note=effective_reason,
            garment_category=payload.garment_category,
            garment_color=payload.garment_color,
            compatibility_score=payload.compatibility_score,
            feature_snapshot=resolved_snapshot,
            outfit_id=payload.outfit_id,
            selected_product_ids=payload.selected_product_ids,
            outfit_snapshot=resolved_outfit_snapshot,
            metadata=payload.metadata,
            engine_config=engine_cfg,
        )
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "deduplicated": deduplicated,
            "feedback": record.to_dict(),
        },
    )


@router.get("/feedback", summary="List structured user feedback for Match My Outfit")
async def match_list_feedback(
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    user_id, auth_err = await _resolve_feedback_user_id(authorization)
    if auth_err is not None or user_id is None:
        return auth_err or JSONResponse(status_code=401, content={"ok": False, "error": "Unauthorized"})
    store = get_feedback_store()

    # Privacy isolation: unauthenticated guests may only list records for an explicit session_id
    # so one guest session can never inspect another guest session's individual records.
    clean_sess = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
    if user_id == "guest" and not clean_sess:
        records: list[dict[str, Any]] = []
    else:
        records = await asyncio.to_thread(
            store.list_feedback,
            user_id=user_id,
            session_id=clean_sess,
            limit=limit,
        )
    summary = await asyncio.to_thread(store.get_summary, user_id=user_id, session_id=clean_sess)
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "feedback": records,
            "summary": summary,
        },
    )


@router.delete("/feedback", summary="Delete user's own Match My Outfit feedback records (privacy deletion)")
async def match_delete_feedback(
    session_id: Optional[str] = Query(default=None),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    user_id, auth_err = await _resolve_feedback_user_id(authorization)
    if auth_err is not None or user_id is None:
        return auth_err or JSONResponse(status_code=401, content={"ok": False, "error": "Unauthorized"})
    store = get_feedback_store()
    try:
        deleted_count = await asyncio.to_thread(
            store.delete_feedback,
            user_id=user_id,
            session_id=session_id,
        )
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "deleted_count": deleted_count,
            "scope": "session" if session_id else "user",
        },
    )


@router.get("/quality-monitor", summary="Get aggregated, privacy-safe genuine recommendation quality monitoring metrics")
async def match_quality_monitor() -> dict[str, Any]:
    store = get_feedback_store()
    report = await asyncio.to_thread(compute_quality_monitoring_report, store)
    return {
        "ok": True,
        "report": report,
    }
