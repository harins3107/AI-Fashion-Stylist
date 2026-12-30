"""
Phase 1 — Garment Analysis Service for Match My Outfit.

Combines:
1. Deterministic OpenCV quality diagnostics (blur, lighting, multi-garment region check)
   and foreground segmentation reused from `backend.analysis.garment_preprocessor`.
2. Perceptual dominant colour extraction in sRGB + CIELAB reused from
   `backend.analysis.color_recommender`.
3. Semantic vision attribute extraction via central `AIModelManager`
   (Google Gemini Vision primary -> local Ollama VLM fallback).
4. Optional visual representation capability reporting for FashionCLIP / Marqo-FashionCLIP
   and Fashionpedia/DeepFashion2 segmentation evaluation without downloading weights unprompted.
5. Digital Wardrobe item metadata + image support with honest confidence & uncertainty fields.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.ai.base import AIRequest
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.ai.ollama_service import (
    MAX_IMAGE_SIZE_BYTES,
    _clean_and_parse_garment_json,
)
from backend.analysis.color_recommender import rgb_to_cielab, rgb_to_hex
from backend.analysis.garment_preprocessor import segment_garment_foreground
from backend.core.image_utils import decode_data_url_bytes
from backend.matching.knowledge_base import normalize_color_family
from backend.matching.models import (
    GarmentAnalysisResult,
    ImageQualityDiagnostics,
    UncertainField,
)
from backend.matching.prompts import (
    GARMENT_ANALYSIS_OUTPUT_SCHEMA,
    build_garment_analysis_prompt,
)

VALID_MAIN_CATEGORIES = frozenset(
    {"tops", "bottoms", "dresses", "outerwear", "ethnic", "footwear", "bags", "accessories"}
)
VALID_FORMALITIES = frozenset(
    {"casual", "smart_casual", "semi_formal", "formal", "festive", "athletic"}
)
VALID_CULTURAL_CONTEXTS = frozenset({"indian", "western", "fusion", "universal"})

_FIBER_PERCENT_RE = re.compile(r"\b\d{1,3}\s*%\s*[a-zA-Z]+", re.IGNORECASE)


def evaluate_visual_model_capabilities() -> Dict[str, Any]:
    """
    Report evaluated fashion vision & representation libraries without triggering
    unexpected large model downloads.
    """
    has_torch = importlib.util.find_spec("torch") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    has_open_clip = importlib.util.find_spec("open_clip") is not None
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None

    return {
        "semantic_vision_primary": "gemini_vision (via AIModelManager)",
        "semantic_vision_fallback": "ollama_vlm (qwen3.5:4b via AIModelManager)",
        "foreground_segmentation": "opencv_grabcut_contour (backend.analysis.garment_preprocessor)",
        "color_science": "cielab_d65_ciede2000 (backend.analysis.color_recommender)",
        "fashionclip_evaluation": {
            "library_available": has_open_clip or (has_torch and has_transformers),
            "open_clip_installed": has_open_clip,
            "transformers_installed": has_transformers,
            "recommended_models": [
                "patrickjohncyh/fashion-clip",
                "Marqo/marqo-fashionCLIP",
            ],
            "active_mode": "lightweight_color_and_attribute_vector",
            "note": (
                "FashionCLIP / Marqo-FashionCLIP can be enabled for image-to-image/image-to-text "
                "visual similarity retrieval when pretrained weights are provisioned. Embedding "
                "similarity is treated as a visual proximity signal, never standalone proof of outfit compatibility."
            ),
        },
        "garment_detection_evaluation": {
            "ultralytics_installed": has_ultralytics,
            "multi_garment_check": "opencv_multi_contour_heuristic + gemini_vision_multi_garment_flag",
            "future_upgrade_candidates": [
                "Fashionpedia Mask-RCNN / Attribute-Mask R-CNN",
                "DeepFashion2 YOLOv8/YOLOv11 garment detector",
            ],
        },
    }


def _normalize_main_category(raw: Optional[str], title_hint: str = "") -> str:
    text = f"{raw or ''} {title_hint}".strip().lower()
    if any(k in text for k in ("kurta", "kurti", "saree", "sari", "lehenga", "anarkali", "salwar", "sherwani", "dupatta", "ethnic")):
        return "ethnic"
    if any(k in text for k in ("dress", "gown", "jumpsuit", "sundress", "maxi", "midi")):
        return "dresses"
    if any(k in text for k in ("jacket", "coat", "blazer", "trench", "cardigan", "shrug", "outerwear")):
        return "outerwear"
    if any(k in text for k in ("trouser", "pant", "jean", "skirt", "palazzo", "short", "bottom", "churidar", "legging")):
        return "bottoms"
    if any(k in text for k in ("shoe", "boot", "sneaker", "heel", "sandal", "jutti", "kolhapuri", "loafer", "flat", "footwear", "mule")):
        return "footwear"
    if any(k in text for k in ("bag", "tote", "purse", "clutch", "potli", "backpack", "sling")):
        return "bags"
    if any(k in text for k in ("earring", "jhumka", "necklace", "scarf", "stole", "belt", "watch", "accessor", "jewel")):
        return "accessories"
    if raw and raw.strip().lower() in VALID_MAIN_CATEGORIES:
        return raw.strip().lower()
    return "tops"


def _detect_cultural_context(
    raw_ctx: Optional[str],
    main_category: str,
    subcategory: Optional[str],
    title: str,
    embellishments: List[str],
) -> str:
    if raw_ctx and raw_ctx.strip().lower() in VALID_CULTURAL_CONTEXTS:
        ctx = raw_ctx.strip().lower()
    else:
        ctx = "universal"

    combined = f"{main_category} {subcategory or ''} {title} {' '.join(embellishments)}".lower()
    indian_tokens = (
        "kurta", "kurti", "anarkali", "dupatta", "saree", "sari", "lehenga",
        "salwar", "churidar", "chanderi", "zari", "gota", "chikankari",
        "banarasi", "jutti", "kolhapuri", "potli", "jhumka", "ethnic",
    )
    if any(tok in combined for tok in indian_tokens):
        return "indian"
    return ctx


def _extract_dominant_foreground_color(
    img_bgr: np.ndarray, mask: np.ndarray
) -> Tuple[str, Tuple[int, int, int], Tuple[float, float, float]]:
    """Compute median foreground RGB, hex, and CIELAB from segmented garment mask."""
    fg_pixels = img_bgr[mask > 128]
    if len(fg_pixels) < 20:
        h, w = img_bgr.shape[:2]
        fg_pixels = img_bgr[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)].reshape(-1, 3)

    # Median is robust to specular highlights and embroidery speckles
    med_bgr = np.median(fg_pixels, axis=0)
    b, g, r = int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2])
    hex_code = rgb_to_hex(r, g, b)
    lab = rgb_to_cielab(r, g, b)
    return hex_code, (r, g, b), lab


def inspect_image_quality(img_bgr: np.ndarray) -> Tuple[ImageQualityDiagnostics, np.ndarray, str, Tuple[float, float, float]]:
    """
    Run deterministic OpenCV image quality diagnostics:
    - Blur via Laplacian variance
    - Lighting via mean luminance
    - Foreground segmentation + multi-region contour heuristic for multiple garments
    - Dominant foreground color hex & CIELAB
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))

    warnings: List[str] = []
    is_blurry = blur_score < 45.0
    if is_blurry:
        warnings.append("Image appears blurry; fine details like pattern, texture, and embellishments may be uncertain.")

    if mean_brightness < 55.0:
        lighting_quality = "low_light"
        warnings.append("Low lighting detected; colour appearance may shift slightly under natural daylight.")
    elif mean_brightness > 235.0:
        lighting_quality = "overexposed"
        warnings.append("Image is brightly overexposed; pale tones and subtle textures may be washed out.")
    else:
        lighting_quality = "good"

    mask, _ = segment_garment_foreground(img_bgr)
    hex_code, _, lab = _extract_dominant_foreground_color(img_bgr, mask)

    # Multi-garment heuristic: check for 2+ substantial distinct foreground regions
    # using edge-aware binary threshold before keeping only largest contour
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(max(1, h * w))
    significant_regions = [c for c in contours if 0.08 * img_area <= cv2.contourArea(c) <= 0.85 * img_area]

    multiple_detected = len(significant_regions) >= 2
    if multiple_detected:
        warnings.append(
            f"Detected {len(significant_regions)} distinct garment/object regions; analysis focuses on the primary garment."
        )

    diagnostics = ImageQualityDiagnostics(
        width=w,
        height=h,
        blur_score=blur_score,
        is_blurry=is_blurry,
        mean_brightness=mean_brightness,
        lighting_quality=lighting_quality,
        multiple_garments_detected=multiple_detected,
        estimated_garment_regions=max(1, len(significant_regions)),
        warnings=warnings,
    )
    return diagnostics, mask, hex_code, lab


def _sanitize_fabric_field(raw_fabric: Any, quality: Optional[ImageQualityDiagnostics]) -> UncertainField:
    """
    Guarantee we never fabricate exact fiber compositions (e.g. '100% silk') from a photo
    and always surface visual uncertainty honestly.
    """
    if isinstance(raw_fabric, dict):
        val = raw_fabric.get("value")
        val_str = str(val).strip() if val not in (None, "", "null", "None") else None
        try:
            conf = float(raw_fabric.get("confidence", 0.45))
        except (TypeError, ValueError):
            conf = 0.45
        uncertain = bool(raw_fabric.get("uncertain", True))
        note = raw_fabric.get("note")
    elif isinstance(raw_fabric, str) and raw_fabric.strip():
        val_str = raw_fabric.strip()
        conf = 0.45
        uncertain = True
        note = "Estimated from visual surface appearance only."
    else:
        return UncertainField(
            value=None,
            confidence=0.0,
            uncertain=True,
            note="Fabric texture cannot be reliably determined from this image.",
        )

    # Strip fabricated percentage claims if any model attempted one
    if val_str and _FIBER_PERCENT_RE.search(val_str):
        val_str = _FIBER_PERCENT_RE.sub("", val_str).strip(" ,;-") + " (visual appearance)"
        uncertain = True
        conf = min(conf, 0.55)

    # Cap visual-only fabric confidence and adjust for poor lighting/blur
    conf = min(conf, 0.72)
    if quality and (quality.is_blurry or quality.lighting_quality != "good"):
        conf = min(conf, 0.4)
        uncertain = True

    if conf < 0.7:
        uncertain = True

    final_note = (
        str(note).strip()
        if note
        else "Visual surface appearance only; exact fiber composition requires garment care label."
    )
    return UncertainField(value=val_str, confidence=conf, uncertain=uncertain, note=final_note)


def _decode_image_input(image_data_url: str) -> Tuple[Optional[bytes], str, Optional[np.ndarray], Optional[str]]:
    """Validate and decode a base64 / data URL image into bytes + BGR ndarray."""
    try:
        raw_bytes, mime_type = decode_data_url_bytes(image_data_url)
    except Exception as exc:
        return None, "image/jpeg", None, f"Invalid base64 image data: {exc}"

    if not raw_bytes:
        return None, mime_type, None, "Empty image payload."
    if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
        return (
            None,
            mime_type,
            None,
            f"Image exceeds 10MB limit ({len(raw_bytes) / (1024 * 1024):.1f}MB).",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[0] < 16 or bgr.shape[1] < 16:
        return None, mime_type, None, "Could not decode image. Provide a valid JPG, PNG, or WEBP photo."
    return raw_bytes, mime_type, bgr, None


def _build_deterministic_fallback_analysis(
    *,
    garment_id: str,
    source_type: str,
    wardrobe_item: Optional[Dict[str, Any]],
    quality: Optional[ImageQualityDiagnostics],
    dominant_hex: Optional[str],
    dominant_lab: Optional[Tuple[float, float, float]],
    fallback_note: str,
    provider: str = "deterministic_cv",
) -> GarmentAnalysisResult:
    """Safe, honest fallback when AI vision is unavailable or wardrobe item has metadata only."""
    item = wardrobe_item or {}
    title = str(item.get("name") or "Uploaded Garment").strip()
    raw_cat = item.get("category")
    main_cat = _normalize_main_category(raw_cat, title)
    subcat = item.get("subcategory")
    color = str(item.get("color") or (item.get("colors", [None])[0] if isinstance(item.get("colors"), list) and item.get("colors") else "") or "Neutral").strip()
    color_hex = item.get("colorHex") or dominant_hex
    occasions = item.get("occasions") if isinstance(item.get("occasions"), list) else []
    cultural_ctx = _detect_cultural_context(None, main_cat, subcat, title, [])

    uncertain_attrs = ["fabric_appearance", "silhouette", "neckline", "sleeve_type", "length"]
    if not item.get("color"):
        uncertain_attrs.append("primary_color")

    conf = 0.62 if wardrobe_item else 0.42
    if quality and (quality.is_blurry or quality.lighting_quality != "good"):
        conf = max(0.25, conf - 0.15)

    return GarmentAnalysisResult(
        garment_id=garment_id,
        source_type=source_type,
        title=title,
        main_category=main_cat,
        subcategory=subcat,
        primary_color=color,
        primary_color_hex=color_hex,
        secondary_colors=[],
        pattern="Solid",
        fabric_appearance=UncertainField(
            value=None,
            confidence=0.0,
            uncertain=True,
            note="Fabric appearance could not be confirmed without vision analysis.",
        ),
        formality="festive" if cultural_ctx == "indian" else "smart_casual",
        style="Classic",
        cultural_context=cultural_ctx,
        suitable_occasions=[str(o) for o in occasions if o] or ["Casual", "Smart Casual"],
        overall_confidence=conf,
        uncertain_attributes=uncertain_attrs,
        quality=quality,
        visual_representation={
            "method": "cielab_color_descriptor",
            "dominant_hex": color_hex,
            "dominant_lab": list(dominant_lab) if dominant_lab else None,
            "color_family": normalize_color_family(color),
        },
        provider=provider,
        model="cv_metadata_fallback",
        fallback_used=True,
        notes=[fallback_note],
    )


def analyze_garment_for_matching(
    *,
    image_data_url: Optional[str] = None,
    additional_images: Optional[List[str]] = None,
    wardrobe_item_id: Optional[str] = None,
    wardrobe_item: Optional[Dict[str, Any]] = None,
    manager: Optional[AIModelManager] = None,
) -> Tuple[bool, Optional[GarmentAnalysisResult], Optional[str], Optional[str]]:
    """
    Analyze an uploaded garment photo (or multiple photos) and/or a Digital Wardrobe item.

    Returns:
        (ok, GarmentAnalysisResult | None, error_message | None, error_code | None)
    """
    source_type = "wardrobe" if (wardrobe_item_id or wardrobe_item) and not image_data_url else "upload"
    if not image_data_url and not wardrobe_item and not wardrobe_item_id:
        return False, None, "Provide either an uploaded garment photo or a Digital Wardrobe item.", "MISSING_GARMENT_INPUT"

    raw_bytes: Optional[bytes] = None
    mime_type = "image/jpeg"
    quality: Optional[ImageQualityDiagnostics] = None
    dominant_hex: Optional[str] = None
    dominant_lab: Optional[Tuple[float, float, float]] = None
    extra_notes: List[str] = []
    detector_meta: Dict[str, Any] = {
        "used_model": False,
        "fallback_reason": "not_applicable",
    }

    if image_data_url:
        raw_bytes, mime_type, bgr, decode_err = _decode_image_input(image_data_url)
        if decode_err or bgr is None or raw_bytes is None:
            return False, None, decode_err or "Invalid garment image.", "INVALID_IMAGE_FORMAT"
        quality, _, dominant_hex, dominant_lab = inspect_image_quality(bgr)

        # Optional Model 1 Garment Detector (OFF by default; lazy-loaded & session-cached)
        # Gemini/Ollama always remain semantic authorities; Model 1 assists cropping & multi-garment isolation.
        try:
            from PIL import Image as _PILImage
            from backend.ml.inference.garment_detector import get_optional_garment_detector

            pil_rgb = _PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            det_res = get_optional_garment_detector().detect(pil_rgb, image_bytes=raw_bytes)
            detector_meta = {
                "used_model": bool(det_res.get("used_model", False)),
                "ok": bool(det_res.get("ok", False)),
                "cache_hit": bool(det_res.get("cache_hit", False)),
                "fallback_reason": det_res.get("fallback_reason"),
                "primary_label": det_res.get("primary_label"),
                "detected_count": len(det_res.get("detections") or []),
                "latency_ms": det_res.get("latency_ms"),
            }
            if det_res.get("ok") and det_res.get("primary_box"):
                x1, y1, x2, y2 = [int(round(v)) for v in det_res["primary_box"]]
                h_img, w_img = bgr.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                    crop_bgr = bgr[y1:y2, x1:x2]
                    crop_mask, _ = segment_garment_foreground(crop_bgr)
                    dominant_hex, _, dominant_lab = _extract_dominant_foreground_color(crop_bgr, crop_mask)
                    detector_meta["primary_box_applied"] = True
                if det_res.get("multiple_garments_detected") and quality is not None:
                    quality.multiple_garments_detected = True
                    quality.estimated_garment_regions = max(
                        quality.estimated_garment_regions,
                        len(det_res.get("detections") or []),
                    )
                    hint = (
                        f"Localized {len(det_res.get('detections') or [])} garment regions "
                        f"(primary region: {det_res.get('primary_label')}); focusing analysis on primary garment."
                    )
                    if hint not in quality.warnings:
                        quality.warnings.append(hint)
        except Exception as _det_exc:
            detector_meta = {
                "used_model": False,
                "ok": False,
                "fallback_reason": f"detector_exception:{type(_det_exc).__name__}",
            }

    # Inspect additional garment images (e.g. back/detail views) deterministically
    extra_hexes: List[str] = []
    if additional_images:
        valid_extra_count = 0
        for extra_url in additional_images[:3]:
            if not extra_url or not isinstance(extra_url, str):
                continue
            _, _, extra_bgr, extra_err = _decode_image_input(extra_url)
            if not extra_err and extra_bgr is not None:
                valid_extra_count += 1
                _, _, e_hex, _ = inspect_image_quality(extra_bgr)
                if e_hex and e_hex != dominant_hex and e_hex not in extra_hexes:
                    extra_hexes.append(e_hex)
        if valid_extra_count > 0:
            extra_notes.append(
                f"Incorporated {valid_extra_count} additional view(s) for secondary colour verification."
            )

    garment_id = (
        str(wardrobe_item_id)
        if wardrobe_item_id
        else (
            str(wardrobe_item.get("id"))
            if wardrobe_item and wardrobe_item.get("id")
            else f"garment-{hashlib.sha256((raw_bytes or b'wardrobe')[:4096]).hexdigest()[:10]}"
        )
    )

    known_meta: Optional[Dict[str, Any]] = None
    if wardrobe_item:
        known_meta = {
            k: wardrobe_item.get(k)
            for k in ("name", "category", "subcategory", "color", "brand", "occasions", "season", "tags")
            if wardrobe_item.get(k) is not None
        }

    # If wardrobe item has NO image bytes, return structured metadata-grounded analysis
    # (or optionally enrich via text LLM if needed, without fabricating visual details)
    if raw_bytes is None:
        result = _build_deterministic_fallback_analysis(
            garment_id=garment_id,
            source_type="wardrobe",
            wardrobe_item=wardrobe_item,
            quality=None,
            dominant_hex=(wardrobe_item or {}).get("colorHex"),
            dominant_lab=None,
            fallback_note="Analyzed from Digital Wardrobe metadata (no image bytes uploaded).",
            provider="wardrobe_metadata",
        )
        result.fallback_used = False
        return True, result, None, None

    # Call central AIModelManager (Gemini Vision primary -> Ollama VLM fallback)
    mgr = manager or get_ai_manager()
    sys_prompt, user_prompt = build_garment_analysis_prompt(
        known_metadata=known_meta,
        quality_warnings=quality.warnings if quality else None,
    )
    req = AIRequest(
        feature="match_garment_analysis",
        prompt=user_prompt,
        system_instruction=sys_prompt,
        response_mime_type="application/json",
        response_schema=GARMENT_ANALYSIS_OUTPUT_SCHEMA,
        image_bytes=raw_bytes,
        image_mime_type=mime_type,
        temperature=0.2,
        max_output_tokens=650,
    )
    ai_resp = mgr.generate(req)

    if not ai_resp.ok:
        # Auth errors must be surfaced clearly, never masked
        if ai_resp.error_category == "auth_error":
            return False, None, ai_resp.error, ai_resp.error_code or "AI_AUTH_ERROR"
        # Graceful CV fallback if both AI providers are temporarily offline
        fallback = _build_deterministic_fallback_analysis(
            garment_id=garment_id,
            source_type=source_type,
            wardrobe_item=wardrobe_item,
            quality=quality,
            dominant_hex=dominant_hex,
            dominant_lab=dominant_lab,
            fallback_note=(
                f"AI vision unavailable ({ai_resp.error_code}); used deterministic OpenCV colour & metadata fallback."
            ),
        )
        fallback.notes.extend(extra_notes)
        return True, fallback, None, None

    parsed: Optional[Dict[str, Any]] = None
    if isinstance(ai_resp.parsed_json, dict):
        parsed = ai_resp.parsed_json
    else:
        candidate, _ = _clean_and_parse_garment_json(ai_resp.content)
        if isinstance(candidate, dict):
            parsed = candidate

    if not parsed:
        fallback = _build_deterministic_fallback_analysis(
            garment_id=garment_id,
            source_type=source_type,
            wardrobe_item=wardrobe_item,
            quality=quality,
            dominant_hex=dominant_hex,
            dominant_lab=dominant_lab,
            fallback_note="Vision model returned non-JSON output; applied deterministic fallback.",
        )
        return True, fallback, None, None

    # Validate & normalize structured fields
    title = str(parsed.get("title") or (wardrobe_item or {}).get("name") or "Garment").strip()
    main_cat = _normalize_main_category(parsed.get("main_category"), title)
    subcategory = (
        str(parsed.get("subcategory")).strip()
        if parsed.get("subcategory") not in (None, "", "null", "None")
        else None
    )
    primary_color = str(
        parsed.get("primary_color") or (wardrobe_item or {}).get("color") or "Neutral"
    ).strip()
    sec_colors_raw = parsed.get("secondary_colors")
    secondary_colors = (
        [str(c).strip() for c in sec_colors_raw if c and str(c).strip().lower() not in ("none", "null")]
        if isinstance(sec_colors_raw, list)
        else []
    )
    pattern = str(parsed.get("pattern") or "Solid").strip()
    fabric_field = _sanitize_fabric_field(parsed.get("fabric_appearance"), quality)

    def _opt_str(key: str) -> Optional[str]:
        val = parsed.get(key)
        if val in (None, "", "null", "None", "unknown", "N/A"):
            return None
        return str(val).strip()

    emb_raw = parsed.get("embellishments")
    embellishments = (
        [str(e).strip() for e in emb_raw if e and str(e).strip().lower() not in ("none", "null")]
        if isinstance(emb_raw, list)
        else []
    )

    raw_formality = str(parsed.get("formality") or "smart_casual").strip().lower().replace(" ", "_").replace("-", "_")
    formality = raw_formality if raw_formality in VALID_FORMALITIES else "smart_casual"
    style = str(parsed.get("style") or "Classic").strip()
    cultural_ctx = _detect_cultural_context(
        parsed.get("cultural_context"), main_cat, subcategory, title, embellishments
    )

    occ_raw = parsed.get("suitable_occasions")
    suitable_occasions = (
        [str(o).strip() for o in occ_raw if o and str(o).strip()]
        if isinstance(occ_raw, list)
        else []
    )

    try:
        overall_conf = float(parsed.get("overall_confidence", 0.78))
    except (TypeError, ValueError):
        overall_conf = 0.75
    overall_conf = max(0.1, min(0.98, overall_conf))

    uncertain_attrs = (
        [str(u).strip() for u in parsed.get("uncertain_attributes", []) if u]
        if isinstance(parsed.get("uncertain_attributes"), list)
        else []
    )
    if fabric_field.uncertain and "fabric_appearance" not in uncertain_attrs:
        uncertain_attrs.append("fabric_appearance")

    notes = (
        [str(n).strip() for n in parsed.get("notes", []) if n]
        if isinstance(parsed.get("notes"), list)
        else []
    )
    notes.extend(extra_notes)

    # Reconcile multi-garment signal between OpenCV and Vision LLM
    vision_multi = bool(parsed.get("multiple_garments_visible", False))
    if quality:
        if vision_multi and not quality.multiple_garments_detected:
            quality.multiple_garments_detected = True
            quality.warnings.append(
                "Multiple garments detected in photo; matching is anchored to the primary garment."
            )
        if quality.is_blurry:
            overall_conf = min(overall_conf, 0.6)
        if quality.lighting_quality != "good":
            overall_conf = min(overall_conf, 0.7)
            if "primary_color" not in uncertain_attrs:
                uncertain_attrs.append("primary_color")

    result = GarmentAnalysisResult(
        garment_id=garment_id,
        source_type=source_type,
        title=title,
        main_category=main_cat,
        subcategory=subcategory,
        primary_color=primary_color,
        primary_color_hex=dominant_hex or (wardrobe_item or {}).get("colorHex"),
        secondary_colors=secondary_colors,
        pattern=pattern,
        fabric_appearance=fabric_field,
        silhouette=_opt_str("silhouette"),
        neckline=_opt_str("neckline"),
        sleeve_type=_opt_str("sleeve_type"),
        length=_opt_str("length"),
        embellishments=embellishments,
        formality=formality,
        style=style,
        cultural_context=cultural_ctx,
        suitable_occasions=suitable_occasions,
        overall_confidence=overall_conf,
        uncertain_attributes=uncertain_attrs,
        quality=quality,
        visual_representation={
            "method": "cielab_color_and_semantic_attributes",
            "dominant_hex": dominant_hex,
            "additional_view_hexes": extra_hexes,
            "dominant_lab": list(dominant_lab) if dominant_lab else None,
            "color_family": normalize_color_family(primary_color),
            "fashionclip_ready": evaluate_visual_model_capabilities()["fashionclip_evaluation"]["library_available"],
            "garment_detector": detector_meta,
        },
        provider=ai_resp.provider,
        model=ai_resp.model,
        fallback_used=ai_resp.fallback_used,
        latency_ms=ai_resp.latency_ms,
        notes=notes,
    )
    return True, result, None, None
