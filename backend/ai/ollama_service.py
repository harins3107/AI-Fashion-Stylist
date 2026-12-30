"""
AI Fashion Stylist — Local Ollama LLM + VLM Integration Service.

Connects the backend directly to the local Ollama instance running Qwen models
(e.g., qwen3.5:4b).

Handles:
- Ollama service reachability and model availability checks
- Fashion stylist natural-language chat completions with personal wardrobe/analysis context injection
- Garment image understanding (VLM) for wardrobe cataloging
- Supabase JWT server-side token validation
- Safe, honest error reporting without fabricated/mocked responses
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np

# Load environment configuration with sensible defaults
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen3.5:4b")
OLLAMA_VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "qwen3.5:4b")
OLLAMA_BACKUP_MODEL = os.environ.get("OLLAMA_BACKUP_MODEL", "").strip() or None

# Context window token size (default: 8192 to prevent 4096 context overflow on VLM)
try:
    OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
except ValueError:
    OLLAMA_NUM_CTX = 8192

# Maximum image dimension in pixels before encoding to VLM (preserves quality & aspect ratio)
try:
    OLLAMA_VLM_MAX_IMAGE_DIM = int(os.environ.get("OLLAMA_VLM_MAX_IMAGE_DIM", "896"))
except ValueError:
    OLLAMA_VLM_MAX_IMAGE_DIM = 896

from backend.shopping.env import load_project_env

load_project_env()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_PUBLISHABLE_KEY = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()

# Supported wardrobe categories matching frontend types
VALID_CATEGORIES = [
    "Tops",
    "Bottoms",
    "Dresses",
    "Outerwear",
    "Shoes",
    "Bags",
    "Accessories",
]

# Max supported clothing upload image size: 10MB
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024


def get_ollama_config() -> dict[str, Any]:
    """Return active Ollama configuration (safe for diagnostics)."""
    return {
        "base_url": OLLAMA_BASE_URL,
        "chat_model": OLLAMA_CHAT_MODEL,
        "vision_model": OLLAMA_VISION_MODEL,
        "backup_model": OLLAMA_BACKUP_MODEL,
        "num_ctx": OLLAMA_NUM_CTX,
        "max_image_dim": OLLAMA_VLM_MAX_IMAGE_DIM,
    }


def _make_http_request(
    url: str,
    method: str = "GET",
    data: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 15,
) -> tuple[int, dict[str, Any] | None, str | None]:
    """Execute an HTTP request and return (status_code, json_dict, error_string)."""
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    encoded_data = None
    if data is not None:
        encoded_data = json.dumps(data).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=encoded_data, headers=req_headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body_bytes = resp.read()
            body_text = body_bytes.decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body_text) if body_text else {}
                return status, parsed, None
            except Exception:
                return status, None, f"Response was not valid JSON: {body_text[:200]}"
    except urllib.error.HTTPError as e:
        err_msg = f"HTTP {e.code}: {e.reason}"
        try:
            err_body = e.read().decode("utf-8", errors="replace")
            err_json = json.loads(err_body)
            if "error" in err_json:
                err_msg = err_json["error"]
        except Exception:
            pass
        return e.code, None, err_msg
    except urllib.error.URLError as e:
        if "actively refused" in str(e).lower() or "connection refused" in str(e).lower():
            return 0, None, f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Is the Ollama service running on your machine?"
        return 0, None, f"Network error contacting Ollama: {e.reason}"
    except TimeoutError:
        return 0, None, f"Request to Ollama timed out after {timeout} seconds."
    except Exception as e:
        return 0, None, f"Unexpected error: {str(e)}"


def check_ollama_status() -> dict[str, Any]:
    """
    Check Ollama reachability, installed models, and specific capabilities.
    Distinguishes between:
    - Ollama unreachable
    - Ollama reachable but configured model missing
    - Text generation available
    - Image understanding (VLM) available
    - AI service ready
    """
    status_code, data, err = _make_http_request(f"{OLLAMA_BASE_URL}/api/tags", method="GET", timeout=6)

    if err or status_code != 200 or not data:
        return {
            "reachable": False,
            "base_url": OLLAMA_BASE_URL,
            "installed_models": [],
            "chat_model": OLLAMA_CHAT_MODEL,
            "chat_model_available": False,
            "vision_model": OLLAMA_VISION_MODEL,
            "vision_model_available": False,
            "vision_supported": False,
            "backup_model": OLLAMA_BACKUP_MODEL,
            "backup_model_available": False,
            "ready": False,
            "status_code": "OLLAMA_UNREACHABLE",
            "message": err or "Ollama service is unreachable.",
        }

    raw_models = data.get("models", [])
    installed_names: list[str] = [m.get("name", "") for m in raw_models]

    def has_model(target: str | None) -> bool:
        if not target:
            return False
        # Matches exact or tag suffix (e.g. "qwen3.5:4b" or "qwen3.5:4b-latest")
        target_clean = target.lower()
        return any(
            m.lower() == target_clean
            or m.lower().startswith(f"{target_clean}:")
            or f"{m.lower()}:latest" == target_clean
            for m in installed_names
        )

    chat_avail = has_model(OLLAMA_CHAT_MODEL)
    vision_avail = has_model(OLLAMA_VISION_MODEL)
    backup_avail = has_model(OLLAMA_BACKUP_MODEL) if OLLAMA_BACKUP_MODEL else False

    # Check whether the vision model reports 'vision' capability in Ollama tags
    vision_supported = False
    for m in raw_models:
        if m.get("name", "").lower() == OLLAMA_VISION_MODEL.lower():
            caps = m.get("capabilities", [])
            if "vision" in caps:
                vision_supported = True
                break

    # If capabilities metadata wasn't present, known vision families (like qwen3.5, llava, moondream)
    if not vision_supported and vision_avail and "qwen3.5" in OLLAMA_VISION_MODEL.lower():
        vision_supported = True

    if not chat_avail:
        code = "MODEL_NOT_FOUND"
        msg = f"Ollama is running, but chat model '{OLLAMA_CHAT_MODEL}' is not installed."
        ready = False
    else:
        code = "AI_SERVICE_READY"
        ready = True
        msg = f"Ollama is running with {OLLAMA_CHAT_MODEL} ready (Vision: {'Enabled' if vision_supported else 'Text-only'})."

    return {
        "reachable": True,
        "base_url": OLLAMA_BASE_URL,
        "installed_models": installed_names,
        "chat_model": OLLAMA_CHAT_MODEL,
        "chat_model_available": chat_avail,
        "vision_model": OLLAMA_VISION_MODEL,
        "vision_model_available": vision_avail,
        "vision_supported": vision_supported,
        "backup_model": OLLAMA_BACKUP_MODEL,
        "backup_model_available": backup_avail,
        "ready": ready,
        "status_code": code,
        "message": msg,
    }


def validate_supabase_token(auth_header: str | None) -> dict[str, Any] | None:
    """
    Validate the Supabase JWT access token on the server side by querying Supabase Auth.
    Returns the user payload (containing 'id', 'email', 'user_metadata') if valid, else None.
    Never trusts client-supplied user IDs.
    """
    if not auth_header or not auth_header.strip():
        return None

    parts = auth_header.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None

    token = parts[1]

    load_project_env()
    supabase_url = os.environ.get("SUPABASE_URL", SUPABASE_URL).strip().rstrip("/")
    supabase_key = os.environ.get("SUPABASE_PUBLISHABLE_KEY", SUPABASE_PUBLISHABLE_KEY).strip()
    if not supabase_url or not supabase_key:
        return None

    # Query Supabase Auth endpoint
    user_endpoint = f"{supabase_url}/auth/v1/user"
    headers = {
        "apikey": supabase_key,
        "Authorization": f"Bearer {token}",
    }

    status, user_data, err = _make_http_request(user_endpoint, method="GET", headers=headers, timeout=8)
    if status == 200 and isinstance(user_data, dict) and "id" in user_data:
        return user_data

    return None


def _build_stylist_system_prompt(user_context: dict[str, Any] | None = None) -> str:
    """
    Construct an expert fashion stylist system prompt injected with the user's
    genuine wardrobe and physical analysis context.
    """
    prompt_lines = [
        "You are 'The Atelier Stylist', an elite AI personal fashion stylist and wardrobe architect.",
        "Your goal is to provide sophisticated, actionable, and personalized style recommendations.",
        "Tone: Warm, discerning, encouraging, and highly knowledgeable about color theory, silhouette balance, fabrics, and occasion dress codes.",
        "",
        "RULES OF ENGAGEMENT:",
        "1. GROUNDING: Only reference specific wardrobe items when they are listed in the user's ACTUAL WARDROBE below. Never fabricate items or pretend the user owns something they do not.",
        "2. RECOMMENDATIONS: If recommending an item the user does not own, clearly label it as a 'Suggested Addition' or 'Capsule Recommendation'.",
        "3. BODY & FACE HARMONY: If face shape or body proportion analysis is provided, reference specific necklines, collars, trouser cuts, or proportions that complement their natural features.",
        "4. COLOR THEORY: Explain *why* certain color combinations work together (e.g., tonal layering, complementary contrast, seasonal palette harmony).",
        "5. OCCASION FOCUS: Address the requested occasion directly (e.g. college, casual, cocktail, corporate, interview, date night).",
        "6. CONCISENESS: Be structured and concise. Use clear bullet points or short paragraphs. Avoid filler, and do not repeat these system instructions.",
    ]

    if user_context:
        prompt_lines.append("\n=== USER PERSONAL STYLE PROFILE ===")

        # Name / Pronouns
        name = user_context.get("name")
        if name:
            prompt_lines.append(f"Client Name: {name}")

        # Face Shape
        face_shape = user_context.get("face_shape")
        if face_shape and face_shape != "unknown":
            prompt_lines.append(f"Face Shape: {face_shape}")

        # Body Silhouette
        body_type = user_context.get("body_type")
        if body_type and body_type != "unknown":
            prompt_lines.append(f"Body Silhouette / Proportion: {body_type.replace('_', ' ').title()}")

        # Skin Tone & Seasonal Palette
        skin_tone = user_context.get("skin_tone")
        if skin_tone and isinstance(skin_tone, dict):
            shade = skin_tone.get("shade")
            undertone = skin_tone.get("undertone")
            palette = skin_tone.get("palette_name")
            if shade or undertone:
                prompt_lines.append(f"Skin Tone & Undertone: {shade or 'Natural'} ({undertone or 'Neutral'} undertone)")
            if palette:
                prompt_lines.append(f"Recommended Color Season: {palette}")

        # User Preferences
        styles = user_context.get("preferred_styles")
        if styles and isinstance(styles, list):
            prompt_lines.append(f"Preferred Aesthetics: {', '.join(styles)}")

        occasions = user_context.get("preferred_occasions")
        if occasions and isinstance(occasions, list):
            prompt_lines.append(f"Frequent Occasions: {', '.join(occasions)}")

        # Real Wardrobe Items
        wardrobe = user_context.get("wardrobe_items")
        prompt_lines.append("\n=== CLIENT'S CURRENT DIGITAL WARDROBE ===")
        if wardrobe and isinstance(wardrobe, list) and len(wardrobe) > 0:
            prompt_lines.append(f"Total pieces in wardrobe: {len(wardrobe)}")
            for idx, item in enumerate(wardrobe[:25], 1):
                item_name = item.get("name", "Item")
                cat = item.get("category", "General")
                colors = ", ".join(item.get("colors", [])) if item.get("colors") else "Neutral"
                brand = f" by {item.get('brand')}" if item.get("brand") else ""
                prompt_lines.append(f"- [{cat}] {item_name}{brand} (Color: {colors})")
        else:
            prompt_lines.append("(No wardrobe items recorded yet. Recommend versatile foundational pieces and advise how to build a starting capsule.)")

    return "\n".join(prompt_lines)


def generate_stylist_chat(
    messages: list[dict[str, str]],
    user_context: dict[str, Any] | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """
    Send stylist conversation messages to Ollama LLM and return the assistant response.
    Never returns fake or mocked text on failure.
    """
    status = check_ollama_status()
    if not status["reachable"]:
        return {
            "ok": False,
            "error_code": "OLLAMA_UNREACHABLE",
            "error": "Ollama service is unreachable. Please ensure Ollama is running on your machine (http://localhost:11434).",
        }

    target_model = model_override or OLLAMA_CHAT_MODEL
    if not status["chat_model_available"] and not model_override:
        # Check if backup model is available
        if OLLAMA_BACKUP_MODEL and status.get("backup_model_available"):
            target_model = OLLAMA_BACKUP_MODEL
        else:
            return {
                "ok": False,
                "error_code": "MODEL_NOT_FOUND",
                "error": f"Required model '{target_model}' is not installed in Ollama. Available models: {', '.join(status['installed_models']) or 'None'}.",
            }

    system_prompt = _build_stylist_system_prompt(user_context)

    # Format messages array for Ollama
    ollama_messages = [{"role": "system", "content": system_prompt}]
    for m in messages:
        role = m.get("role") or m.get("sender")
        if role in ("assistant", "stylist"):
            role = "assistant"
        else:
            role = "user"
        content = m.get("content", "").strip()
        if content:
            ollama_messages.append({"role": role, "content": content})

    payload = {
        "model": target_model,
        "messages": ollama_messages,
        # Disable thinking monologue to allow immediate responsive stylist answers
        "think": False,
        "stream": False,
        "options": {
            "temperature": 0.65,
            "num_predict": 600,
            "num_ctx": OLLAMA_NUM_CTX,
        },
    }

    # First attempt with primary model
    status_code, resp_data, err = _make_http_request(
        f"{OLLAMA_BASE_URL}/api/chat",
        method="POST",
        data=payload,
        timeout=120,
    )

    # Fallback logic if primary failed and backup model is configured
    if err and OLLAMA_BACKUP_MODEL and OLLAMA_BACKUP_MODEL != target_model:
        if status.get("backup_model_available"):
            payload["model"] = OLLAMA_BACKUP_MODEL
            status_code, resp_data, err = _make_http_request(
                f"{OLLAMA_BASE_URL}/api/chat",
                method="POST",
                data=payload,
                timeout=120,
            )
            if not err and resp_data:
                target_model = OLLAMA_BACKUP_MODEL

    if err or not resp_data:
        return {
            "ok": False,
            "error_code": "LLM_REQUEST_FAILED",
            "error": f"Ollama generation failed: {err}",
        }

    msg = resp_data.get("message", {})
    content = msg.get("content", "").strip()

    # If content was empty due to raw thinking block, extract cleanly
    if not content and msg.get("thinking"):
        content = msg["thinking"].strip()

    if not content:
        return {
            "ok": False,
            "error_code": "EMPTY_RESPONSE",
            "error": "The AI model returned an empty response. Please rephrase or try again.",
        }

    return {
        "ok": True,
        "reply": content,
        "model": target_model,
    }


def _prepare_vlm_image(
    image_bytes: bytes,
    max_dimension: int = OLLAMA_VLM_MAX_IMAGE_DIM,
    quality: int = 85,
) -> tuple[str | None, tuple[int, int] | None, tuple[int, int] | None, str | None]:
    """
    Validates, downscales, and encodes an uploaded image for VLM consumption.
    Preserves aspect ratio, image fidelity (cv2.INTER_AREA), and bounds visual token count.

    Returns:
        (b64_string, (orig_w, orig_h), (new_w, new_h), error_message)
    """
    if not image_bytes:
        return None, None, None, "No image data provided."

    np_buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None, None, None, "Could not decode image. Please upload a valid JPG, PNG, or WEBP file."

    orig_h, orig_w = img_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        return None, None, None, "Image has invalid dimensions (0x0)."

    max_dim = max(orig_h, orig_w)
    if max_dim > max_dimension:
        scale = max_dimension / float(max_dim)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        new_w, new_h = orig_w, orig_h
        resized_bgr = img_bgr

    success, enc_buf = cv2.imencode(
        ".jpg",
        resized_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not success or enc_buf is None:
        return None, None, None, "Failed to encode processed image for vision model."

    b64_str = base64.b64encode(enc_buf.tobytes()).decode("ascii")
    return b64_str, (orig_w, orig_h), (new_w, new_h), None


def _clean_and_parse_garment_json(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract and parse structured garment JSON from VLM output."""
    clean_text = raw_text.strip()
    if "```json" in clean_text:
        clean_text = clean_text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in clean_text:
        clean_text = clean_text.split("```", 1)[1].split("```", 1)[0].strip()

    match = re.search(r"\{.*\}", clean_text, re.DOTALL)
    if match:
        clean_text = match.group(0)

    try:
        parsed = json.loads(clean_text)
        if not isinstance(parsed, dict):
            return None, "Parsed JSON is not an object."
        return parsed, None
    except Exception as e:
        return None, f"Could not parse VLM output as JSON: {e}"


def _normalize_garment_attributes(parsed: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize garment attributes into consistent catalog schema."""
    raw_cat = str(parsed.get("category", "")).strip().title()
    if raw_cat not in VALID_CATEGORIES:
        cat_lower = raw_cat.lower()
        if any(w in cat_lower for w in ["shirt", "blouse", "sweater", "t-shirt", "top", "hoodie", "cardigan", "tee"]):
            raw_cat = "Tops"
        elif any(w in cat_lower for w in ["pants", "trouser", "jean", "skirt", "short", "bottom", "legging", "pant"]):
            raw_cat = "Bottoms"
        elif any(w in cat_lower for w in ["jacket", "coat", "blazer", "parka", "outerwear", "trench", "vest"]):
            raw_cat = "Outerwear"
        elif any(w in cat_lower for w in ["dress", "gown", "sundress", "bodycon", "frock"]):
            raw_cat = "Dresses"
        elif any(w in cat_lower for w in ["shoe", "boot", "sneaker", "heel", "sandal", "loafer", "flat"]):
            raw_cat = "Shoes"
        elif any(w in cat_lower for w in ["bag", "tote", "purse", "clutch", "backpack", "satchel"]):
            raw_cat = "Bags"
        else:
            raw_cat = "Accessories"

    # Normalize details if returned as dictionary or list
    raw_details = parsed.get("details", "")
    if isinstance(raw_details, dict):
        details_str = ", ".join(f"{k.replace('_', ' ').title()}: {v}" for k, v in raw_details.items() if v)
    elif isinstance(raw_details, list):
        details_str = ", ".join(str(d) for d in raw_details if d)
    else:
        details_str = str(raw_details or "").strip()

    sec_color = parsed.get("secondary_color")
    if sec_color in ("None", "none", "null", "", None):
        sec_color = None
    elif isinstance(sec_color, str):
        sec_color = sec_color.strip()

    return {
        "name": str(parsed.get("name", "Clothing Item")).strip(),
        "category": raw_cat,
        "primary_color": str(parsed.get("primary_color", "Neutral")).strip(),
        "secondary_color": sec_color,
        "pattern": str(parsed.get("pattern", "Solid")).strip(),
        "style": str(parsed.get("style", "Casual")).strip(),
        "details": details_str,
    }


def analyze_garment_image(
    image_bytes: bytes,
    filename: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """
    Analyze an uploaded clothing photo using the local VLM (qwen3.5:4b).
    Extracts visible garment type, color, pattern, style, and category.
    Returns structured, validated JSON for user confirmation.
    
    Includes:
    - Aspect-ratio preserving downscaling to avoid token explosion
    - Configured context window (num_ctx)
    - Concise, single-turn prompt without conversation history
    - One safe retry with reduced image resolution if context limit is exceeded
    """
    if not image_bytes:
        return {
            "ok": False,
            "error_code": "EMPTY_IMAGE",
            "error": "No image data was provided.",
        }

    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        return {
            "ok": False,
            "error_code": "IMAGE_TOO_LARGE",
            "error": f"Image exceeds maximum allowable size (10MB). Received {len(image_bytes)/(1024*1024):.1f}MB.",
        }

    status = check_ollama_status()
    if not status["reachable"]:
        return {
            "ok": False,
            "error_code": "OLLAMA_UNREACHABLE",
            "error": "Ollama service is unreachable. Please ensure Ollama is running.",
        }

    target_model = model_override or OLLAMA_VISION_MODEL
    if not status["vision_model_available"]:
        return {
            "ok": False,
            "error_code": "MODEL_NOT_FOUND",
            "error": f"Configured vision model '{target_model}' is not installed in Ollama.",
        }

    if not status["vision_supported"]:
        return {
            "ok": False,
            "error_code": "VISION_UNSUPPORTED",
            "error": f"The installed model '{target_model}' does not support multimodal vision/image input.",
        }

    # Step 1: Prepare and downscale image to bounded dimensions (default: 896px max dimension)
    img_b64, orig_dims, new_dims, prep_err = _prepare_vlm_image(
        image_bytes,
        max_dimension=OLLAMA_VLM_MAX_IMAGE_DIM,
        quality=85,
    )
    if prep_err or not img_b64:
        return {
            "ok": False,
            "error_code": "INVALID_IMAGE_FORMAT",
            "error": prep_err or "Could not process image.",
        }

    # Concise prompt: only request essential attributes without redundant explanations
    prompt = (
        "Identify this clothing item. Return ONLY a JSON object:\n"
        "{\n"
        '  "name": "concise garment title",\n'
        '  "category": "Tops" | "Bottoms" | "Dresses" | "Outerwear" | "Shoes" | "Bags" | "Accessories",\n'
        '  "primary_color": "main visible color",\n'
        '  "secondary_color": "accent color or None",\n'
        '  "pattern": "Solid" | "Striped" | "Plaid" | "Floral" | "Graphic" | "Textured" | "Other",\n'
        '  "style": "Casual" | "Formal" | "Athletic" | "Streetwear" | "Minimalist" | "Workwear" | "Bohemian",\n'
        '  "details": "1-2 brief observations about cut, neckline, or fabric"\n'
        "}"
    )

    payload = {
        "model": target_model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [img_b64],
            }
        ],
        "think": False,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 300,
            "num_ctx": OLLAMA_NUM_CTX,
        },
    }

    status_code, resp_data, err = _make_http_request(
        f"{OLLAMA_BASE_URL}/api/chat",
        method="POST",
        data=payload,
        timeout=120,
    )

    # Safe one-shot retry if context length was exceeded despite initial downscaling
    if err and any(term in err.lower() for term in ["context size", "exceeds", "tokens", "num_ctx"]):
        retry_b64, _, retry_dims, retry_err = _prepare_vlm_image(
            image_bytes,
            max_dimension=512,
            quality=80,
        )
        if retry_b64 and not retry_err:
            compact_prompt = (
                'Return ONLY JSON: {"name": "title", "category": "Tops|Bottoms|Dresses|Outerwear|Shoes|Bags|Accessories", '
                '"primary_color": "color", "secondary_color": "None", "pattern": "Solid", "style": "Casual", "details": "cut"}'
            )
            retry_payload = {
                "model": target_model,
                "messages": [
                    {
                        "role": "user",
                        "content": compact_prompt,
                        "images": [retry_b64],
                    }
                ],
                "think": False,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 200,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            }
            status_code, resp_data, err = _make_http_request(
                f"{OLLAMA_BASE_URL}/api/chat",
                method="POST",
                data=retry_payload,
                timeout=90,
            )

    if err or not resp_data:
        if err and any(term in err.lower() for term in ["context size", "exceeds", "tokens"]):
            return {
                "ok": False,
                "error_code": "CONTEXT_LENGTH_EXCEEDED",
                "error": (
                    f"Image token requirements exceeded available context ({err}). "
                    "Try increasing OLLAMA_NUM_CTX in your .env or uploading a simpler, cropped photo."
                ),
            }
        return {
            "ok": False,
            "error_code": "VLM_REQUEST_FAILED",
            "error": f"VLM analysis failed: {err}",
        }

    raw_text = resp_data.get("message", {}).get("content", "").strip()
    if not raw_text and resp_data.get("message", {}).get("thinking"):
        raw_text = resp_data["message"]["thinking"].strip()

    if not raw_text:
        return {
            "ok": False,
            "error_code": "VLM_EMPTY_OUTPUT",
            "error": "The vision model returned an empty response for this image.",
        }

    parsed, parse_err = _clean_and_parse_garment_json(raw_text)
    if parse_err or not parsed:
        return {
            "ok": False,
            "error_code": "MALFORMED_JSON",
            "error": parse_err or "Invalid JSON received from VLM.",
            "raw_output": raw_text[:300],
        }

    garment_data = _normalize_garment_attributes(parsed)

    return {
        "ok": True,
        "garment": garment_data,
        "model": target_model,
        "image_metadata": {
            "original_dimensions": orig_dims,
            "processed_dimensions": new_dims,
        },
    }
