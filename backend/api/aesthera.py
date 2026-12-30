"""
FastAPI Router for AESTHÉRA Visual Fashion Intelligence (`/api/aesthera/*`).

Endpoints:
- GET  /api/aesthera/status     — Model status (SegFormer-B2, Marqo-FashionSigLIP, Kaggle Adapter, AI Explainer)
- POST /api/aesthera/analyze    — Segment inspiration look, extract LAB colour, tag aesthetic & Indian wear, AI summary
- POST /api/aesthera/recommend  — Search connected INR shopping APIs, FashionSigLIP re-rank, 3 outfit routes + AI explanation
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from backend.aesthera.explainer import explain_analyzed_look
from backend.aesthera.feedback_engine import get_aesthera_feedback_engine
from backend.aesthera.search import _fetch_thumbnail, run_aesthera_recommendation
from backend.aesthera.vision import get_aesthera_vision_engine
from backend.ai.model_manager import AIModelManager, get_ai_manager

router = APIRouter(prefix="/api/aesthera", tags=["AESTHÉRA Visual Fashion Intelligence"])

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB per AESTHÉRA Section 8


class _LookMemoryStore:
    """Bounded TTL cache for analyzed looks so memory never grows without limit (Section 12)."""

    def __init__(self, max_entries: int = 64, ttl_seconds: int = 1800) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, tuple[float, Dict[str, Any]]] = {}
        self._max_entries = max_entries
        self._ttl = ttl_seconds

    def put(self, look_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            now = time.monotonic()
            expired = [k for k, (ts, _) in self._entries.items() if now - ts > self._ttl]
            for k in expired:
                del self._entries[k]
            if len(self._entries) >= self._max_entries:
                oldest = min(self._entries.items(), key=lambda kv: kv[1][0])[0]
                del self._entries[oldest]
            self._entries[look_id] = (now, payload)

    def get(self, look_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(look_id)
            if not entry:
                return None
            ts, payload = entry
            if time.monotonic() - ts > self._ttl:
                del self._entries[look_id]
                return None
            return payload


_LOOKS = _LookMemoryStore()


def _get_manager(request: Request) -> AIModelManager:
    mgr = getattr(request.app.state, "ai_manager", None)
    return mgr if isinstance(mgr, AIModelManager) else get_ai_manager()


def _decode_data_url_to_pil(data_url: str) -> tuple[Optional[Image.Image], Optional[str], int]:
    if not data_url or not isinstance(data_url, str):
        return None, "Please provide a valid inspiration image.", 400
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(encoded)
    except Exception:
        return None, "Could not decode image data.", 400
    if len(raw) > MAX_IMAGE_BYTES:
        return None, "Image must be under 8 MB.", 413
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img, None, 200
    except Exception:
        return None, "Not a readable image file.", 400


class AestheraAnalyzeRequest(BaseModel):
    image: str = Field(..., description="Base64 data URL of the uploaded inspiration look")
    session_id: Optional[str] = None


class AestheraRecommendRequest(BaseModel):
    look_id: str = Field(..., description="look_id returned by /api/aesthera/analyze")
    gender: str = Field(default="women", description="'women', 'men', or 'all'")
    budget: Optional[float] = Field(default=None, description="Total outfit budget cap in INR")
    preference: str = Field(default="", description="Personal preference twist, e.g. 'more casual'")
    categories: Dict[str, str] = Field(
        default_factory=dict,
        description="User category overrides keyed by piece_id or part, e.g. {'dress': 'saree'}",
    )
    tag_overrides: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="User colour/fit/fabric/pattern/mood overrides per piece_id",
    )
    customizations: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Advanced filters: required_categories, color_preferences, excluded_colors, occasion, style, color_harmony_preference, comfort_constraints, preferred_retailers",
    )
    user_context: Optional[Dict[str, Any]] = None
    excluded_product_ids: List[str] = Field(
        default_factory=list,
        description="Product IDs explicitly excluded or already seen/rejected in this session",
    )
    alternatives_offset: int = Field(default=0, ge=0, le=20)
    user_id: Optional[str] = None
    per_piece_limit: int = Field(default=16, ge=4, le=24)


class AestheraFeedbackRequest(BaseModel):
    product_id: str = Field(..., description="Unique product ID being reviewed")
    product_title: str = Field(default="", description="Product title")
    feedback_type: str = Field(
        ...,
        description="like | dislike | reject_recommendation | fit_comfort_mismatch | color_style_unsuitable",
    )
    reason_note: str = Field(default="", description="Optional user review explaining what to fix or avoid")
    product_url: str = Field(default="")
    image_url: str = Field(default="")
    brand: str = Field(default="")
    retailer_id: str = Field(default="")
    target_category: str = Field(default="")
    detected_colour: str = Field(default="")
    detected_pattern: str = Field(default="")
    price: float = Field(default=0.0)
    user_id: Optional[str] = None


@router.get("/status", summary="Check AESTHÉRA Hugging Face models, Kaggle adapter, and AI explainer status")
async def aesthera_status(request: Request) -> dict[str, Any]:
    vision = get_aesthera_vision_engine()
    ai_mgr = _get_manager(request)
    ai_status = ai_mgr.get_status()
    return {
        "ok": True,
        "vision": vision.get_status(),
        "ai_explainer": {
            "primary_provider": ai_status.get("primary_provider"),
            "fallback_provider": ai_status.get("fallback_provider"),
            "ready": ai_status.get("ready"),
            "active_model": ai_status.get("chat_model"),
        },
    }


@router.post("/analyze", summary="Segment inspiration image, predict Indian/Western categories, and generate AI explanation")
async def aesthera_analyze(payload: AestheraAnalyzeRequest, request: Request) -> JSONResponse:
    img, err, status_code = _decode_data_url_to_pil(payload.image)
    if img is None:
        return JSONResponse(status_code=status_code, content={"ok": False, "error": err})

    vision = get_aesthera_vision_engine()
    ai_mgr = _get_manager(request)

    analysis = await asyncio.to_thread(vision.segment_and_analyze, img)
    items = analysis["items"]

    # Generate AI Stylist look breakdown via Gemini -> Ollama
    ai_look_summary = await asyncio.to_thread(
        explain_analyzed_look,
        items=items,
        inferred_gender=analysis["inferred_gender"],
        inferred_usage=analysis["inferred_usage"],
        indian_wear_detected=analysis["indian_wear_detected"],
        manager=ai_mgr,
    )

    look_id = f"look-{uuid.uuid4().hex[:12]}"
    _LOOKS.put(
        look_id,
        {
            "items": items,
            "inferred_gender": analysis["inferred_gender"],
            "inferred_usage": analysis["inferred_usage"],
            "indian_wear_detected": analysis["indian_wear_detected"],
        },
    )

    public_items = [{k: v for k, v in it.items() if not k.startswith("_")} for it in items]
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "look_id": look_id,
            "items": public_items,
            "inferred_gender": analysis["inferred_gender"],
            "inferred_usage": analysis["inferred_usage"],
            "indian_wear_detected": analysis["indian_wear_detected"],
            "hitl_suggestions": analysis.get("hitl_suggestions", []),
            "models_used": analysis["models_used"],
            "latency_ms": analysis["latency_ms"],
            "ai_look_summary": ai_look_summary,
        },
    )


@router.post("/recommend", summary="Build Closest Match, Smart Budget & Your Version outfits with AI stylist explanations")
async def aesthera_recommend(payload: AestheraRecommendRequest, request: Request) -> JSONResponse:
    stored = _LOOKS.get(payload.look_id)
    if not stored:
        return JSONResponse(
            status_code=404,
            content={"ok": False, "error": "Unknown or expired look_id. Please re-upload your inspiration image."},
        )

    ai_mgr = _get_manager(request)
    res = await run_aesthera_recommendation(
        look_items=stored["items"],
        gender=(payload.gender or stored.get("inferred_gender") or "women").strip().lower(),
        budget_inr=payload.budget,
        preference=payload.preference or "",
        category_overrides=payload.categories,
        tag_overrides=payload.tag_overrides,
        customizations=payload.customizations,
        user_context=payload.user_context,
        excluded_product_ids=payload.excluded_product_ids,
        alternatives_offset=payload.alternatives_offset,
        user_id=payload.user_id,
        per_piece_limit=payload.per_piece_limit,
        ai_manager=ai_mgr,
    )
    res["look_id"] = payload.look_id
    return JSONResponse(status_code=200, content=res)


@router.post("/feedback", summary="Record rejection/disapproval/like review and immediately self-tune AESTHÉRA")
async def aesthera_feedback(payload: AestheraFeedbackRequest) -> JSONResponse:
    fb_engine = get_aesthera_feedback_engine()
    vision = get_aesthera_vision_engine()

    # Embed the reviewed product thumbnail (SQLite-cached if already seen!) for online visual repulsion/taste learning
    img_vec = None
    style_vec = None
    if payload.image_url and payload.image_url.startswith(("http://", "https://")):
        thumb = await asyncio.to_thread(_fetch_thumbnail, payload.image_url, 4.5)
        if thumb is not None:
            ckey = hashlib.sha256((payload.image_url or payload.product_id).encode("utf-8")).hexdigest()[:24]
            embs = await asyncio.to_thread(vision.embed_images, [thumb], [ckey])
            if embs is not None and len(embs) > 0:
                img_vec = embs[0]
                ad = vision.predict_with_adapter(img_vec)
                if ad:
                    style_vec = ad.get("_style_vector")

    result = fb_engine.record_review(
        product_id=payload.product_id,
        product_title=payload.product_title,
        feedback_type=payload.feedback_type,
        user_key=payload.user_id or "default",
        product_url=payload.product_url,
        brand=payload.brand,
        retailer_id=payload.retailer_id,
        target_category=payload.target_category,
        reason_note=payload.reason_note,
        detected_colour=payload.detected_colour,
        detected_pattern=payload.detected_pattern,
        price=payload.price,
        image_vector=img_vec,
        style_vector=style_vec,
    )
    return JSONResponse(status_code=200, content=result)


@router.get("/feedback/profile", summary="Inspect what AESTHÉRA has learned from your past reviews")
async def aesthera_feedback_profile(user_id: Optional[str] = Query(default=None)) -> dict[str, Any]:
    fb_engine = get_aesthera_feedback_engine()
    return {"ok": True, "profile": fb_engine.get_tuning_profile(user_key=user_id or "default")}


@router.delete("/feedback/reset", summary="Reset AESTHÉRA learned rejection & review memory")
async def aesthera_feedback_reset(user_id: Optional[str] = Query(default=None)) -> dict[str, Any]:
    fb_engine = get_aesthera_feedback_engine()
    return fb_engine.reset_memory(user_key=user_id or "default")
