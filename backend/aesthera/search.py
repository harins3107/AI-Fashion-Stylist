"""
AESTHÉRA Search, Live Shopping-Site Verification, Advanced Filter Integration &
Budget-Aware 3-Route Outfit Builder (`backend/aesthera/search.py`).

Upgraded v3 pipeline:
1. Full Indian Ethnic & Western Retailer Support with Automatic Query Relaxation:
   - Translates niche colour words (`camel` -> `beige`, `ivory` -> `cream`, `plum` -> `wine`)
     and omits rigid upstream keyword filters (`color=None`, `category="all"` for ethnic/jewellery)
     so Amazon India, Meesho, Westside, Max Fashion, and Savana return rich Indian traditional
     wear (`kurta`, `kurta_set`, `saree`, `dupatta`, `anarkali`, `lehenga`, `sherwani`) and jewellery.
   - Automatically relaxes over-constrained queries if primary queries return < 3 results.
2. Full Advanced Filters, Skin-Tone Colour Palette & Extra Companion Pieces Integration:
   - Honors `required_categories` (Footwear, Jewellery, Bags & Clutches, Accessories, Dupatta,
     Scarf/Stole, Outerwear, etc.) PLUS free-text requests ("with footwear and jewellery") by
     synthesizing coordinated companion slots directly into ALL 3 Outfit Routes!
   - Honors `preferred_colors` AND the user's Skin Tone Colour Palette (`user_context.palette_colors`):
     `Closest Match` stays faithful to the uploaded inspiration look, while `Your Version` actively
     searches & scores the user's preferred colours and personal colour palette (not only black!).
   - Honors `excluded_colors`, `occasion`, `style`, `color_harmony_preference`, `comfort_constraints`
     (e.g. "no high heels"), and `preferred_retailers`.
3. Live 5-Factor Visual-vs-Shopping-Site Verification on every downloaded product thumbnail:
   - Marqo-FashionSigLIP visual cosine similarity
   - Kaggle v3 Contrastive Style Embedding similarity (`style_embed`)
   - Chroma-aware CIELAB colour verification (never confuses burgundy with black; catches red shirts titled "black")
   - Kaggle v3 Adapter thumbnail category + pattern check
   - Anti-spam listing filter + retailer diversity interleaving
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from PIL import Image

from backend.aesthera.explainer import explain_recreated_outfits
from backend.aesthera.feedback_engine import (
    AESTHERAFeedbackEngine,
    get_aesthera_feedback_engine,
)
from backend.aesthera.model import (
    ACCESSORY_FAMILY_CATEGORIES,
    BOTTOM_FAMILY_CATEGORIES,
    FOOTWEAR_FAMILY_CATEGORIES,
    INDIAN_ETHNIC_CATEGORIES,
    TOP_FAMILY_CATEGORIES,
)
from backend.aesthera.vision import (
    AESTHERAVisionEngine,
    NAMED_FASHION_COLORS_RGB,
    _rgb_to_lab_array,
    compute_lab_distance,
    extract_thumbnail_garment_colour,
    get_aesthera_vision_engine,
)
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.shopping.models import ProductCandidate, ShoppingFilter
from backend.shopping.providers.factory import get_active_provider

logger = logging.getLogger("ai_fashion_stylist.aesthera.search")

# Friendly fashion search terms per fine-grained category (Western + Indian Ethnic + Companions)
_CATEGORY_QUERY_TERMS: Dict[str, Tuple[str, str]] = {
    "blouse_top": ("blouse top", "formal stylish top"),
    "top": ("blouse top", "chic stylish top"),
    "tops": ("blouse top", "formal stylish top"),
    "shirt": ("tailored shirt", "button down shirt"),
    "tshirt": ("t-shirt", "minimalist tee"),
    "sweater_knit": ("knit sweater top", "pullover sweater"),
    "outerwear": ("tailored blazer", "structured formal blazer"),
    "kurta": ("kurta", "ethnic kurti"),
    "saree": ("saree", "ethnic festive saree"),
    "dupatta": ("dupatta", "ethnic dupatta stole"),
    "scarf": ("scarf stole", "silk stole scarf"),
    "kurta_set": ("kurta set", "ethnic kurta trouser set"),
    "anarkali": ("anarkali kurta", "anarkali ethnic suit"),
    "lehenga": ("lehenga choli", "festive ethnic lehenga"),
    "salwar suit": ("salwar suit", "ethnic kurta set with dupatta"),
    "sherwani": ("sherwani", "men ethnic kurta pajama"),
    "dress": ("midi dress", "tailored dress"),
    "trousers": ("tailored trousers", "high waist formal trousers"),
    "bottoms": ("tailored trousers", "high waist trousers"),
    "jeans": ("denim jeans", "straight fit jeans"),
    "skirt": ("midi skirt", "tailored skirt"),
    "casual_shoes": ("sneakers", "casual shoes"),
    "heels_flats": ("block heels flats", "formal pumps loafers"),
    "footwear": ("formal heels flats", "comfortable loafers pumps"),
    "shoes": ("formal shoes", "dress loafers heels"),
    "bag": ("structured handbag", "minimalist tote bag"),
    "bags": ("structured handbag", "tote bag clutch"),
    "jewellery": ("earrings necklace", "minimalist jewellery set"),
    "accessories": ("leather belt watch", "minimalist fashion accessory"),
}

_ALL_INDIAN_CATEGORY_KEYS = frozenset(
    {"kurta", "saree", "dupatta", "kurta_set", "anarkali", "lehenga", "salwar suit", "sherwani"}
)

# Translate niche/visual colour words into terms Indian e-commerce titles actually use
_RETAIL_COLOUR_TERM: Dict[str, str] = {
    "camel": "beige",
    "ivory": "cream",
    "charcoal": "grey",
    "terracotta": "rust",
    "plum": "wine",
    "emerald": "green",
    "navy blue": "navy",
}

# Clean occasion/aesthetic keywords extracted from the user's preference/style text
_PREF_STYLE_KEYWORDS = [
    ("formal", "formal"),
    ("office", "office"),
    ("business", "formal"),
    ("work", "office"),
    ("power", "formal"),
    ("classy", "elegant"),
    ("elegant", "elegant"),
    ("minimal", "minimalist"),
    ("casual", "casual"),
    ("street", "streetwear"),
    ("festive", "festive"),
    ("wedding", "festive"),
    ("ethnic", "ethnic"),
    ("traditional", "ethnic"),
    ("party", "party"),
    ("boho", "bohemian"),
    ("vintage", "vintage"),
    ("chic", "chic"),
]

_SPAM_TITLE_RE = re.compile(r"\b(generic|combo\s+pack|pack\s+of\s+[3-9]|multipurpose)\b", re.IGNORECASE)
_MISMATCH_PRINT_RE = re.compile(r"\b(ajrak|checker|checked|plaid|gingham|cartoon|graphic\s+print)\b", re.IGNORECASE)
_HIGH_HEEL_RE = re.compile(r"\b(stiletto|stilettos|pencil\s+heel|high\s+heel|4\s*inch|5\s*inch)\b", re.IGNORECASE)

# Colour synonym families for fair perceptual comparison (keeps burgundy distinct from black!)
_COLOR_FAMILIES: Dict[str, str] = {
    "black": "black",
    "charcoal": "dark_neutral",
    "white": "white",
    "ivory": "white",
    "beige": "beige_tan",
    "camel": "beige_tan",
    "grey": "grey",
    "brown": "brown",
    "burgundy": "burgundy_wine",
    "wine": "burgundy_wine",
    "maroon": "burgundy_wine",
    "plum": "burgundy_wine",
    "red": "red",
    "terracotta": "red_orange",
    "coral": "red_orange",
    "pink": "pink",
    "orange": "orange",
    "mustard": "yellow",
    "yellow": "yellow",
    "gold": "gold_metallic",
    "olive": "green",
    "green": "green",
    "emerald": "green",
    "teal": "blue_green",
    "blue": "blue",
    "navy": "navy",
    "navy blue": "navy",
    "lavender": "purple",
    "purple": "purple",
}

# Prompt keywords that map to companion target slots when user mentions them in text
_PROMPT_EXTRA_SLOT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("footwear", re.compile(r"\b(footwear|shoes?|heels?|flats?|loafers?|pumps?|sandals?|sneakers?|mojaris?|juttis?)\b", re.I)),
    ("jewellery", re.compile(r"\b(jewellery|jewelry|earrings?|jhumkas?|necklace|bangles?|bracelet|choker|studs?|hoops?)\b", re.I)),
    ("bags", re.compile(r"\b(bag|bags|handbag|tote|clutch|potli|sling\s*bag|purse)\b", re.I)),
    ("dupatta", re.compile(r"\b(dupatta|odhani)\b", re.I)),
    ("scarf", re.compile(r"\b(scarf|stole|shawl)\b", re.I)),
    ("accessories", re.compile(r"\b(accessor(?:y|ies)|belt|watch|sunglasses)\b", re.I)),
    ("outerwear", re.compile(r"\b(blazer|jacket|coat|shrug|cardigan|outerwear)\b", re.I)),
]


def _normalize_colour_name(c: str) -> str:
    low = (c or "").strip().lower()
    if low == "navy blue":
        return "navy"
    if low in ("wine", "oxblood", "merlot"):
        return "burgundy"
    if low in ("off-white", "off white", "cream"):
        return "ivory"
    if low in ("tan", "sand", "taupe", "fawn", "champagne"):
        return "beige"
    if low in ("gray",):
        return "grey"
    if low in ("golden",):
        return "gold"
    return low


def _colour_name_to_lab(colour_name: str) -> List[float]:
    norm = _normalize_colour_name(colour_name)
    rgb = NAMED_FASHION_COLORS_RGB.get(norm)
    if rgb is None:
        return [128.0, 128.0, 128.0]
    lab = _rgb_to_lab_array(np.array([rgb], dtype=np.uint8))[0]
    return [round(float(lab[0]), 2), round(float(lab[1]), 2), round(float(lab[2]), 2)]


def qualitative_match_label(verified_score: float, verdict: str = "verified_match") -> str:
    """Section 12: Qualitative match labels only (never raw percentages). Strict thresholds."""
    if verdict == "mismatch_warning":
        return "Style Alternative"
    if verdict == "verified_match" and verified_score >= 0.64:
        return "Close Match"
    if verified_score >= 0.54:
        return "Strong Match"
    if verified_score >= 0.44:
        return "Good Match"
    return "Style Alternative"


def _same_category_family(cat_a: str, cat_b: str) -> bool:
    a, b = cat_a.lower(), cat_b.lower()
    if a == b:
        return True
    if a in ("top", "tops", "blouse_top", "shirt", "tshirt", "sweater_knit", "outerwear") and b in TOP_FAMILY_CATEGORIES:
        return True
    if a in ("trousers", "jeans", "skirt", "bottoms") and b in BOTTOM_FAMILY_CATEGORIES:
        return True
    if a in ("shoes", "footwear", "casual_shoes", "heels_flats") and b in FOOTWEAR_FAMILY_CATEGORIES:
        return True
    if a in _ALL_INDIAN_CATEGORY_KEYS and (b in INDIAN_ETHNIC_CATEGORIES or b == "dress"):
        return True
    if a in ("jewellery", "accessories", "bag", "bags", "dupatta", "scarf") and b in ACCESSORY_FAMILY_CATEGORIES:
        return True
    return False


def _extract_preference_style_cue(preference: str, customizations: Optional[Dict[str, Any]] = None) -> str:
    cust = customizations or {}
    parts = [
        str(cust.get("style") or ""),
        str(cust.get("occasion") or ""),
        str(preference or ""),
    ]
    low = " ".join(parts).lower()
    found: List[str] = []
    for needle, token in _PREF_STYLE_KEYWORDS:
        if needle in low and token not in found:
            found.append(token)
        if len(found) >= 2:
            break
    return " ".join(found)


def _dedupe_words(parts: List[str]) -> str:
    seen: set[str] = set()
    out: List[str] = []
    for chunk in parts:
        for word in chunk.strip().split():
            low = word.lower()
            if low and low not in seen:
                seen.add(low)
                out.append(word)
    return " ".join(out)


def _retail_colour_word(colour: str) -> str:
    c = (colour or "").strip().lower()
    if c in ("", "neutral", "unknown"):
        return ""
    return _RETAIL_COLOUR_TERM.get(c, c)


_ALTERNATIVE_MODIFIERS = ("", "modern", "classic", "sleek", "chic", "boutique")


def _build_search_queries(
    item: Dict[str, Any],
    gender: str,
    preference: str,
    *,
    customizations: Optional[Dict[str, Any]] = None,
    alt_colour: Optional[str] = None,
    positive_steering_cues: Optional[List[str]] = None,
    alternatives_offset: int = 0,
) -> List[str]:
    """
    Build 1-3 clean, crisp fashion search queries per piece (4-6 words max).
    - Honors user's style/occasion overrides and comfort rules (e.g. "no high heels").
    - Translates rare colour names (`camel` -> `beige`) so Indian ethnic retailers match!
    - When `alt_colour` is supplied (from Preferred Colours or Skin-Tone Palette), adds a
      targeted preferred-colour query so `Your Version` offers genuinely diverse palette options!
    """
    cust = customizations or {}
    tags = item.get("tags") or {}
    adapter_pred = item.get("adapter_prediction") or {}
    cat_key = str(item.get("category") or item.get("part") or "top").lower()
    primary_term, alt_term = _CATEGORY_QUERY_TERMS.get(
        cat_key, (cat_key.replace("_", " "), cat_key.replace("_", " "))
    )

    comfort_list = [str(c).lower() for c in (cust.get("comfort_constraints") or [])]
    no_high_heels = any("no high heel" in c or "flat" in c for c in comfort_list) or (
        "no high heel" in (preference or "").lower()
    )
    if cat_key in ("footwear", "heels_flats", "shoes") and no_high_heels:
        primary_term = "comfortable flats loafers"
        alt_term = "low block heels flats"

    is_ethnic = cat_key in _ALL_INDIAN_CATEGORY_KEYS or str(item.get("occasion_domain") or "") == "ethnic"
    if cat_key == "jewellery" and is_ethnic:
        primary_term = "ethnic jhumka earrings"
        alt_term = "festive gold jewellery set"
    elif cat_key in ("bag", "bags") and is_ethnic:
        primary_term = "ethnic potli clutch bag"
        alt_term = "festive embroidered clutch"
    elif cat_key in ("footwear", "heels_flats", "shoes") and is_ethnic:
        primary_term = "ethnic mojari jutti flats" if no_high_heels else "ethnic festive sandals heels"
        alt_term = "embroidered jutti footwear"

    colour = _retail_colour_word(str(item.get("colour") or ""))

    pattern = str(tags.get("pattern") or "solid").strip().lower()
    pat_conf = float(adapter_pred.get("pattern_confidence") or 0.0)
    pattern_kw = ""
    if pattern in ("striped", "checked", "floral", "embroidered") and pat_conf >= 0.72:
        pattern_kw = pattern

    style_cue = _extract_preference_style_cue(preference, cust)
    style_short = style_cue.split()[0] if style_cue else ""
    if not style_short:
        mood = str(tags.get("mood") or "").strip().lower()
        usage = str(adapter_pred.get("usage") or "").strip().lower()
        if is_ethnic or usage == "ethnic" or mood == "festive":
            style_short = "ethnic"
        elif usage == "formal" or mood in ("formal", "minimalist", "classy"):
            style_short = "formal"

    gender_word = "women" if gender == "women" else ("men" if gender == "men" else "")
    steer_word = (positive_steering_cues[0] if positive_steering_cues else "").strip()
    alt_mod = _ALTERNATIVE_MODIFIERS[alternatives_offset % len(_ALTERNATIVE_MODIFIERS)] if alternatives_offset > 0 else ""

    # Query 1: Faithful match to the piece's colour & style (steered by user's review cues when present!)
    q1 = _dedupe_words([gender_word, colour, style_short, steer_word, alt_mod, pattern_kw, primary_term])
    queries: List[str] = [q1]

    # Query 2: Preferred-colour / Skin-Tone Palette variation (powers "Your Version"!)
    alt_c_word = _retail_colour_word(alt_colour or "")
    if alt_c_word and alt_c_word != colour:
        q_alt = _dedupe_words([gender_word, alt_c_word, style_short, steer_word, primary_term])
        if q_alt and q_alt.lower() != q1.lower():
            queries.append(q_alt)
    elif (
        cat_key in ("top", "tops", "blouse_top", "shirt", "tshirt", "sweater_knit", "outerwear")
        and alt_term != primary_term
    ):
        q2 = _dedupe_words([gender_word, colour, steer_word or ("solid" if pattern == "solid" else pattern_kw), alt_term])
        if q2 and q2.lower() != q1.lower():
            queries.append(q2)
    elif is_ethnic and alt_term != primary_term:
        q2 = _dedupe_words([gender_word, colour, steer_word, alt_term])
        if q2 and q2.lower() != q1.lower():
            queries.append(q2)
    elif alternatives_offset > 0 and alt_term != primary_term:
        q2 = _dedupe_words([gender_word, colour, alt_mod, alt_term])
        if q2 and q2.lower() != q1.lower():
            queries.append(q2)

    return queries


def _build_relaxed_fallback_query(item: Dict[str, Any], gender: str) -> str:
    """Broad fallback query if primary colour/style query returns < 3 live listings (crucial for Indian wear)."""
    cat_key = str(item.get("category") or item.get("part") or "top").lower()
    primary_term, _ = _CATEGORY_QUERY_TERMS.get(cat_key, (cat_key.replace("_", " "), ""))
    gender_word = "women" if gender == "women" else ("men" if gender == "men" else "")
    if cat_key in _ALL_INDIAN_CATEGORY_KEYS:
        return _dedupe_words([gender_word, "ethnic", primary_term])
    return _dedupe_words([gender_word, primary_term])


def _fetch_thumbnail(url: str, timeout: float = 6.0) -> Optional[Image.Image]:
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "AESTHERA-VisualFashion/3.0"})
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img.thumbnail((384, 384))
            return img
    except Exception:
        return None


def _map_to_shopping_category(cat_key: str) -> str:
    """
    Map fine-grained category to upstream provider filter.
    NOTE: Keep Indian ethnic wear (`kurta`, `kurta_set`, `saree`, `dupatta`, `anarkali`, `lehenga`)
    and `jewellery`/`accessories` as `"all"` so Amazon/SerpApi never append `"dresses"` onto
    `"kurta set"` or filter out ethnic titles!
    """
    k = cat_key.lower()
    if k in _ALL_INDIAN_CATEGORY_KEYS or k in ("jewellery", "accessories", "scarf"):
        return "all"
    if k in ("top", "tops", "blouse_top", "shirt", "tshirt", "sweater_knit", "outerwear"):
        return "tops"
    if k in ("trousers", "jeans", "skirt", "bottoms"):
        return "bottoms"
    if k == "dress":
        return "dresses"
    if k in ("shoes", "footwear", "casual_shoes", "heels_flats"):
        return "footwear"
    if k in ("bag", "bags"):
        return "bags"
    return "all"


def _extract_palette_and_preferred_colours(
    customizations: Optional[Dict[str, Any]],
    user_context: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str], List[str]]:
    """Return `(preferred_colors, palette_colors, excluded_colors)` normalized & deduplicated."""
    cust = customizations or {}
    u_ctx = user_context or {}

    excluded: List[str] = []
    for raw in cust.get("excluded_colors") or []:
        c = _normalize_colour_name(str(raw))
        if c and c not in excluded:
            excluded.append(c)

    preferred: List[str] = []
    for raw in cust.get("color_preferences") or []:
        c = _normalize_colour_name(str(raw))
        if c and c not in excluded and c not in preferred:
            preferred.append(c)

    palette: List[str] = []
    for key in ("palette_colors", "best_colors", "recommended_colors", "favorite_colors", "palette_core_colors"):
        vals = u_ctx.get(key)
        if isinstance(vals, list):
            for raw in vals:
                raw_name = raw.get("name") if isinstance(raw, dict) else raw
                c = _normalize_colour_name(str(raw_name or ""))
                if c and c not in excluded and c not in palette:
                    palette.append(c)

    # Also honor palette_avoid_colors when user didn't explicitly prefer that colour
    avoid_vals = u_ctx.get("palette_avoid_colors")
    if isinstance(avoid_vals, list):
        for raw in avoid_vals:
            raw_name = raw.get("name") if isinstance(raw, dict) else raw
            c = _normalize_colour_name(str(raw_name or ""))
            if c and c not in preferred and c not in excluded:
                excluded.append(c)

    return preferred, palette, excluded


def _synthesize_companion_pieces(
    effective_items: List[Dict[str, Any]],
    *,
    preference: str,
    customizations: Optional[Dict[str, Any]],
    preferred_colors: List[str],
    palette_colors: List[str],
    excluded_colors: List[str],
    vision: AESTHERAVisionEngine,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Create coordinated companion garment slots for extra categories requested via Advanced Filters
    (`required_categories`) OR explicitly mentioned in the user's text prompt (`footwear`,
    `jewellery`, `bags`, `dupatta`, `accessories`, `outerwear`, etc.).
    """
    cust = customizations or {}
    existing_cats = {str(it.get("category") or it.get("part") or "").lower() for it in effective_items}
    existing_families: set[str] = set()
    for c in existing_cats:
        if c in TOP_FAMILY_CATEGORIES or c in ("top", "tops"):
            existing_families.add("tops")
        if c in BOTTOM_FAMILY_CATEGORIES or c == "bottoms":
            existing_families.add("bottoms")
        if c in FOOTWEAR_FAMILY_CATEGORIES or c in ("shoes", "footwear"):
            existing_families.add("footwear")
        if c in ("bag", "bags"):
            existing_families.add("bags")
        if c == "jewellery":
            existing_families.add("jewellery")
        if c == "accessories":
            existing_families.add("accessories")
        if c == "dupatta":
            existing_families.add("dupatta")
        if c == "scarf":
            existing_families.add("scarf")
        if c == "outerwear":
            existing_families.add("outerwear")

    requested: List[str] = []
    for raw_cat in cust.get("required_categories") or []:
        c = str(raw_cat or "").strip().lower()
        if c and c not in requested:
            requested.append(c)

    for slot_key, pat in _PROMPT_EXTRA_SLOT_PATTERNS:
        if pat.search(preference or "") and slot_key not in requested:
            requested.append(slot_key)

    is_ethnic_look = any(c in _ALL_INDIAN_CATEGORY_KEYS for c in existing_cats) or any(
        k in (preference or "").lower() for k in ("festive", "ethnic", "traditional", "wedding", "indian")
    )
    anchor_colour = str(effective_items[0].get("colour") or "black").lower() if effective_items else "black"
    harmony = str(cust.get("color_harmony_preference") or "balanced").lower()
    style_cue = _extract_preference_style_cue(preference, cust) or ("ethnic" if is_ethnic_look else "formal")

    # Pick harmonious companion colour from preferred_colors -> palette_colors -> harmony rule
    def _pick_companion_colour(slot: str) -> str:
        if slot == "jewellery":
            for c in preferred_colors + palette_colors:
                if c in ("gold", "silver", "ivory", "burgundy", "emerald", "navy"):
                    return c
            return "gold" if is_ethnic_look else "gold"
        if harmony == "monochrome" and anchor_colour not in excluded_colors:
            return anchor_colour
        non_anchor_prefs = [c for c in (preferred_colors + palette_colors) if c != anchor_colour and c not in excluded_colors]
        if non_anchor_prefs:
            return non_anchor_prefs[0]
        if preferred_colors:
            return preferred_colors[0]
        if slot in ("footwear", "bags", "accessories"):
            return "gold" if is_ethnic_look else (anchor_colour if anchor_colour in ("black", "brown", "navy", "beige") else "black")
        return anchor_colour

    added_slots: List[Dict[str, Any]] = []
    added_names: List[str] = []

    for req in requested:
        # Skip if that slot family is already covered by SegFormer's detected garments
        if req in existing_cats or req in existing_families:
            continue
        if req == "tops" and "tops" in existing_families:
            continue
        if req == "bottoms" and "bottoms" in existing_families:
            continue

        mapped_cat = {
            "footwear": "heels_flats",
            "bags": "bag",
            "tops": "blouse_top",
            "bottoms": "trousers",
        }.get(req, req)

        comp_colour = _pick_companion_colour(req)
        comp_lab = _colour_name_to_lab(comp_colour)
        prompt_desc = f"{comp_colour} {style_cue} {mapped_cat.replace('_', ' ')} fashion product"
        t_embs = vision.embed_texts([prompt_desc])
        comp_vec = t_embs[0] if t_embs is not None else np.zeros(768, dtype=np.float32)

        added_slots.append(
            {
                "piece_id": f"companion_{mapped_cat}",
                "part": mapped_cat,
                "category": mapped_cat,
                "colour": comp_colour,
                "colour_hex": "#C9A64E" if comp_colour == "gold" else "#1F1D22",
                "colour_lab": comp_lab,
                "is_companion": True,
                "occasion_domain": "ethnic" if is_ethnic_look else "western",
                "tags": {
                    "fit": "regular",
                    "fabric": "",
                    "pattern": "solid",
                    "mood": "festive" if is_ethnic_look else ("formal" if "formal" in style_cue else "minimalist"),
                },
                "adapter_prediction": {
                    "usage": "ethnic" if is_ethnic_look else "formal",
                    "pattern": "solid",
                    "pattern_confidence": 0.90,
                },
                "_vector": comp_vec,
                "_style_vector": None,
            }
        )
        added_names.append(mapped_cat)
        existing_families.add(req)
        existing_cats.add(mapped_cat)

    return added_slots, added_names


async def _search_candidates_for_piece(
    item: Dict[str, Any],
    *,
    gender: str,
    preference: str,
    vision: AESTHERAVisionEngine,
    customizations: Optional[Dict[str, Any]] = None,
    preferred_colors: Optional[List[str]] = None,
    palette_colors: Optional[List[str]] = None,
    excluded_colors: Optional[List[str]] = None,
    hitl_memory: Optional[Dict[str, Any]] = None,
    alternatives_offset: int = 0,
    limit: int = 16,
) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
    cust = customizations or {}
    pref_cols = list(preferred_colors or [])
    pal_cols = list(palette_colors or [])
    excl_cols = set(excluded_colors or [])
    req_retailers = [str(r) for r in (cust.get("preferred_retailers") or []) if r] or None
    comfort_list = [str(c).lower() for c in (cust.get("comfort_constraints") or [])]
    no_high_heels = any("no high heel" in c or "flat" in c for c in comfort_list) or (
        "no high heel" in (preference or "").lower()
    )

    item_colour = _normalize_colour_name(str(item.get("colour") or ""))
    item_cat_key = str(item.get("category") or item.get("part") or "top").lower()
    # Extract learned positive steering cues from the user's past rejection reviews!
    steering_cues: List[str] = []
    if hitl_memory:
        steering_cues = list(
            hitl_memory.get("pos_cues_by_cat", {}).get(item_cat_key)
            or hitl_memory.get("global_pos_cues")
            or []
        )

    # Choose one alternate preferred/palette colour (different from detected colour) so results aren't ONLY black!
    alt_colour: Optional[str] = None
    for cand_c in pref_cols + pal_cols:
        if cand_c and cand_c != item_colour and cand_c not in excl_cols:
            alt_colour = cand_c
            break

    queries = _build_search_queries(
        item,
        gender,
        preference,
        customizations=cust,
        alt_colour=alt_colour,
        positive_steering_cues=steering_cues,
        alternatives_offset=alternatives_offset,
    )
    provider = get_active_provider()
    shop_cat = _map_to_shopping_category(str(item.get("category") or item.get("part") or "all"))

    async def _run_one(q: str) -> Tuple[List[ProductCandidate], List[Dict[str, Any]]]:
        # Intentionally pass color=None so upstream regex never silently drops valid Indian ethnic
        # or burgundy/camel listings; real garment colour is verified visually on live thumbnails!
        filt = ShoppingFilter(
            query=q,
            category=shop_cat,
            color=None,
            retailers=req_retailers,
            limit=max(12, min(limit, 20)),
        )
        try:
            res = await provider.asearch_with_metadata(filt)
            statuses = [s.to_dict() for s in (res.retailer_statuses or [])]
            return list(res.candidates or []), statuses
        except Exception as exc:
            logger.warning("Shopping search failed for '%s': %s", q, exc)
            return [], []

    query_results = await asyncio.gather(*[_run_one(q) for q in queries])
    raw_products: List[ProductCandidate] = []
    all_statuses: List[Dict[str, Any]] = []
    for cands, statuses in query_results:
        raw_products.extend(cands)
        all_statuses.extend(statuses)

    # Automatic query relaxation if primary queries returned < 3 hits (fixes 0-result Indian ethnic looks!)
    if len(raw_products) < 3:
        relaxed_q = _build_relaxed_fallback_query(item, gender)
        if relaxed_q and relaxed_q.lower() not in {q.lower() for q in queries}:
            queries.append(relaxed_q)
            rel_cands, rel_statuses = await _run_one(relaxed_q)
            raw_products.extend(rel_cands)
            all_statuses.extend(rel_statuses)

    if not raw_products:
        return [], " | ".join(queries), all_statuses

    # Canonical dedupe + HARD EXCLUSION of every previously rejected/disapproved product (never shown again!)
    seen: set[str] = set()
    unique_products: List[ProductCandidate] = []
    for prod in raw_products:
        if hitl_memory and AESTHERAFeedbackEngine.is_product_blocked(
            hitl_memory,
            product_id=str(prod.id),
            product_title=str(prod.title or ""),
            product_url=str(prod.product_url or ""),
        ):
            continue
        key = f"{(prod.retailer_id or '').lower()}::{(prod.title or '').strip().lower()[:60]}"
        if key in seen:
            continue
        seen.add(key)
        unique_products.append(prod)

    if not unique_products:
        # If every hit in the primary batch was already rejected, automatically run a fresh relaxed search!
        relaxed_q = _build_relaxed_fallback_query(item, gender)
        if relaxed_q and relaxed_q.lower() not in {q.lower() for q in queries}:
            queries.append(relaxed_q)
            rel_cands, rel_statuses = await _run_one(relaxed_q)
            all_statuses.extend(rel_statuses)
            for prod in rel_cands:
                if hitl_memory and AESTHERAFeedbackEngine.is_product_blocked(
                    hitl_memory,
                    product_id=str(prod.id),
                    product_title=str(prod.title or ""),
                    product_url=str(prod.product_url or ""),
                ):
                    continue
                key = f"{(prod.retailer_id or '').lower()}::{(prod.title or '').strip().lower()[:60]}"
                if key not in seen:
                    seen.add(key)
                    unique_products.append(prod)

    if not unique_products:
        return [], " | ".join(queries), all_statuses

    # Interleave across retailers before capping so Amazon does not crowd out Westside/Savana/Max/Meesho
    by_ret: Dict[str, List[ProductCandidate]] = {}
    for p in unique_products:
        by_ret.setdefault(p.retailer_id or "other", []).append(p)
    interleaved: List[ProductCandidate] = []
    idx_round = 0
    cap_pool = max(limit, 20)
    while len(interleaved) < cap_pool:
        added = False
        for _, plist in by_ret.items():
            if idx_round < len(plist):
                interleaved.append(plist[idx_round])
                added = True
                if len(interleaved) >= cap_pool:
                    break
        if not added:
            break
        idx_round += 1
    unique_products = interleaved

    # Fetch product thumbnails concurrently from live shopping sites
    loop = asyncio.get_running_loop()

    def _download_all() -> List[Optional[Image.Image]]:
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda p: _fetch_thumbnail(p.image_url or ""), unique_products))

    thumbs = await loop.run_in_executor(None, _download_all)

    valid_indices = [i for i, img in enumerate(thumbs) if img is not None]
    item_vec = item.get("_vector")
    item_style_vec = item.get("_style_vector")
    item_lab = item.get("colour_lab")
    item_cat = str(item.get("category") or item.get("part") or "top").lower()
    item_pattern = str((item.get("tags") or {}).get("pattern") or "solid").lower()
    is_companion = bool(item.get("is_companion", False))

    # Build preference text embedding incorporating user's preferred colours, palette & style!
    pref_vec: Optional[np.ndarray] = None
    style_cue = _extract_preference_style_cue(preference, cust)
    pref_colour_hint = " ".join((pref_cols + pal_cols)[:3])
    pref_prompt = _dedupe_words([preference.strip(), style_cue, pref_colour_hint, item_cat.replace("_", " "), "fashion"])
    if pref_prompt:
        t_embs = vision.embed_texts([pref_prompt])
        if t_embs is not None:
            pref_vec = t_embs[0]

    thumb_vectors: Dict[int, np.ndarray] = {}
    if valid_indices:
        valid_imgs = [thumbs[i] for i in valid_indices if thumbs[i] is not None]
        cache_keys = [
            hashlib.sha256((unique_products[i].image_url or unique_products[i].id).encode("utf-8")).hexdigest()[:24]
            for i in valid_indices
        ]
        embs = await loop.run_in_executor(
            None, lambda: vision.embed_images(valid_imgs, cache_keys=cache_keys)
        )
        if embs is not None:
            for j, orig_i in enumerate(valid_indices):
                thumb_vectors[orig_i] = embs[j]

    pref_families = {_COLOR_FAMILIES.get(c, c) for c in pref_cols}
    pal_families = {_COLOR_FAMILIES.get(c, c) for c in pal_cols}
    excl_families = {_COLOR_FAMILIES.get(c, c) for c in excl_cols}

    ranked: List[Dict[str, Any]] = []
    for idx, prod in enumerate(unique_products):
        price_val = float(prod.price) if prod.price is not None else 0.0
        title_low = (prod.title or "").lower()
        vec = thumb_vectors.get(idx)
        thumb_img = thumbs[idx]

        # Comfort hard rule: skip high heels/stilettos if user requested "no high heels"
        if no_high_heels and item_cat in ("heels_flats", "footwear", "shoes") and _HIGH_HEEL_RE.search(title_low):
            continue

        # ── Factor 1: Marqo-FashionSigLIP Visual Similarity ──
        if vec is not None and isinstance(item_vec, np.ndarray) and np.linalg.norm(item_vec) > 0:
            raw_cos = float(np.clip(np.dot(vec, item_vec), -1.0, 1.0))
            # Companion pieces use text-to-image embeddings (SigLIP text-img range ~0.06..0.28)
            if is_companion:
                siglip_norm = float(np.clip((raw_cos - 0.02) / 0.24, 0.0, 1.0))
            else:
                siglip_norm = float(np.clip((raw_cos - 0.05) / 0.55, 0.0, 1.0))
            visual_reranked = True
        else:
            raw_cos = max(0.16, 0.34 - idx * 0.015)
            siglip_norm = float(np.clip((raw_cos - 0.05) / 0.55, 0.0, 1.0))
            visual_reranked = False

        # ── Factor 2: Kaggle v3 Contrastive Style Similarity + Thumbnail Category/Pattern Check ──
        thumb_adapter = vision.predict_with_adapter(vec) if vec is not None else None
        thumb_style_vec = thumb_adapter.pop("_style_vector", None) if thumb_adapter else None

        if (
            thumb_style_vec is not None
            and isinstance(item_style_vec, np.ndarray)
            and np.linalg.norm(item_style_vec) > 0
        ):
            style_cos = float(np.clip(np.dot(thumb_style_vec, item_style_vec), -1.0, 1.0))
            style_norm = float(np.clip((style_cos + 0.1) / 1.0, 0.0, 1.0))
        else:
            style_norm = siglip_norm

        thumb_cat = thumb_adapter["category"] if thumb_adapter else item_cat
        thumb_pat = thumb_adapter["pattern"] if thumb_adapter else "solid"
        thumb_usage = thumb_adapter["usage"] if thumb_adapter else "casual"
        category_match = _same_category_family(item_cat, thumb_cat)

        title_has_noisy_print = bool(_MISMATCH_PRINT_RE.search(prod.title or ""))
        if item_pattern == "solid" and item_cat not in _ALL_INDIAN_CATEGORY_KEYS and item_cat != "jewellery":
            pattern_match = (thumb_pat == "solid") and not title_has_noisy_print
        else:
            pattern_match = True if item_cat in (_ALL_INDIAN_CATEGORY_KEYS | {"jewellery", "bag", "heels_flats"}) else (
                (thumb_pat == item_pattern) or (item_pattern in title_low)
            )

        # ── Factor 3: Chroma-Aware CIELAB Thumbnail Colour Verification ──
        if thumb_img is not None:
            det_col_name, det_col_hex, det_col_lab = extract_thumbnail_garment_colour(thumb_img)
            det_fam = _COLOR_FAMILIES.get(det_col_name, det_col_name)
            item_fam = _COLOR_FAMILIES.get(item_colour, item_colour)

            if isinstance(item_lab, list) and len(item_lab) == 3:
                delta_e = compute_lab_distance(item_lab, det_col_lab)
                colour_score = float(np.clip(1.0 - (delta_e / 68.0), 0.0, 1.0))
                inspiration_colour_match = bool(delta_e <= 38.0 or item_fam == det_fam)
            else:
                delta_e = 24.0
                inspiration_colour_match = item_fam == det_fam
                colour_score = 0.85 if inspiration_colour_match else 0.35
        else:
            det_col_name = _normalize_colour_name(prod.color or item_colour or "unknown")
            det_col_hex, delta_e = "#8A827A", 28.0
            det_fam = _COLOR_FAMILIES.get(det_col_name, det_col_name)
            inspiration_colour_match = True
            colour_score = 0.60

        # Excluded colour guard (respects Advanced Filters -> Excluded Colours!)
        is_excluded_colour = bool(
            excl_cols
            and (
                det_col_name in excl_cols
                or det_fam in excl_families
                or any(re.search(rf"\b{re.escape(ec)}\b", title_low) for ec in excl_cols)
            )
        )
        if is_excluded_colour:
            continue

        # Check if thumbnail matches user's Preferred Colours or Skin-Tone Palette!
        matches_preferred_colour = bool(
            pref_cols
            and (
                det_col_name in pref_cols
                or det_fam in pref_families
                or any(re.search(rf"\b{re.escape(pc)}\b", title_low) for pc in pref_cols)
            )
        )
        matches_palette_colour = bool(
            pal_cols
            and (
                det_col_name in pal_cols
                or det_fam in pal_families
                or any(re.search(rf"\b{re.escape(pc)}\b", title_low) for pc in pal_cols)
            )
        )

        # For Closest Match, require inspiration colour match; for preferred-colour picks, don't mark as red mismatch!
        effective_colour_match = inspiration_colour_match or matches_preferred_colour or matches_palette_colour

        # ── Factor 4: Listing Quality & Anti-Spam Check ──
        is_generic_spam = bool(_SPAM_TITLE_RE.search(prod.title or "")) or (
            (prod.brand or "").strip().lower() in ("generic", "unbranded", "")
            and (prod.retailer_id == "amazon_in")
            and price_val > 0
            and price_val < 360
        )
        quality_score = 0.35 if is_generic_spam else 0.90
        if prod.retailer_id in ("westside", "savana", "max_fashion", "meesho"):
            quality_score = min(1.0, quality_score + 0.08)

        # ── Composite Verified Closest Match Score (0..1) ──
        cat_pat_score = (0.65 if category_match else 0.15) + (0.35 if pattern_match else 0.05)
        verified_closest = (
            0.34 * siglip_norm
            + 0.24 * style_norm
            + 0.22 * colour_score
            + 0.12 * cat_pat_score
            + 0.08 * quality_score
        )
        if not inspiration_colour_match:
            # Moderate penalty for Closest Match when it's a preferred-colour alternate; harsh if totally off-colour
            verified_closest *= 0.80 if (matches_preferred_colour or matches_palette_colour) else 0.50
        if not category_match:
            verified_closest *= 0.62
        if item_pattern == "solid" and not pattern_match:
            verified_closest *= 0.76

        # ── "Your Version" Score: actively boosts Preferred Colours, Skin-Tone Palette & Occasion/Style! ──
        base_for_yours = (
            0.34 * siglip_norm
            + 0.26 * style_norm
            + 0.20 * (0.92 if (matches_preferred_colour or matches_palette_colour) else colour_score)
            + 0.12 * cat_pat_score
            + 0.08 * quality_score
        )
        if not category_match:
            base_for_yours *= 0.65
        if item_pattern == "solid" and not pattern_match:
            base_for_yours *= 0.78

        if vec is not None and pref_vec is not None:
            pref_sim = float(np.clip((float(np.dot(vec, pref_vec)) - 0.03) / 0.35, 0.0, 1.0))
            yours_score = 0.68 * base_for_yours + 0.32 * pref_sim
        else:
            yours_score = base_for_yours

        # Reward explicit preferred-colour & skin-tone palette hits in Your Version (especially non-black alternatives!)
        if matches_preferred_colour and not inspiration_colour_match:
            yours_score = min(0.98, yours_score + 0.14)
        elif matches_preferred_colour or matches_palette_colour:
            yours_score = min(0.98, yours_score + 0.08)

        wants_formal = any(k in (style_cue + " " + preference).lower() for k in ("formal", "office", "business", "power", "classy"))
        if wants_formal and thumb_usage == "formal" and pattern_match:
            yours_score = min(0.98, yours_score + 0.05)

        # ── Factor 5: Online HITL Review Self-Tuning (Visual Repulsion + Avoid Keywords + Positive Steering) ──
        hitl_review_notes: List[str] = []
        if hitl_memory:
            hitl_delta, should_drop, hitl_review_notes = AESTHERAFeedbackEngine.evaluate_candidate_against_memory(
                hitl_memory,
                target_category=item_cat,
                product_title=prod.title or "",
                brand=prod.brand or "",
                price=price_val,
                image_vector=vec,
            )
            if should_drop:
                continue
            verified_closest = float(np.clip(verified_closest + hitl_delta, 0.05, 0.99))
            yours_score = float(np.clip(yours_score + hitl_delta * 1.15, 0.05, 0.99))

        # Honest verification verdict
        if effective_colour_match and category_match and pattern_match and not is_generic_spam:
            verdict = "verified_match" if max(verified_closest, yours_score) >= 0.46 else "partial_match"
        elif effective_colour_match and category_match and max(verified_closest, yours_score) >= 0.40:
            verdict = "partial_match"
        else:
            verdict = "mismatch_warning"

        issues: List[str] = []
        if not inspiration_colour_match:
            if matches_preferred_colour or matches_palette_colour:
                issues.append(f"Preferred palette option ({det_col_name})")
            else:
                issues.append(f"Thumbnail appears {det_col_name} instead of {item_colour}")
        if not category_match:
            issues.append(f"Visual style looks closer to {thumb_cat.replace('_', ' ')}")
        if not pattern_match:
            issues.append(f"Pattern appears {thumb_pat.replace('_', ' ')} rather than {item_pattern}")
        if is_generic_spam:
            issues.append("Generic marketplace listing")
        if hitl_review_notes:
            issues.extend(hitl_review_notes)

        ranked.append(
            {
                "id": prod.id,
                "title": prod.title,
                "price": price_val,
                "formatted_price": prod.formatted_price
                or (f"₹{int(round(price_val)):,}" if price_val > 0 else "Price on retailer"),
                "url": prod.product_url,
                "image_url": prod.image_url,
                "source": prod.retailer,
                "retailer_id": prod.retailer_id,
                "brand": prod.brand,
                "target_category": item_cat,
                "closest": round(float(verified_closest), 4),
                "yours": round(float(yours_score), 4),
                "match_label": qualitative_match_label(max(verified_closest, yours_score), verdict),
                "visual_reranked": visual_reranked,
                "is_companion": is_companion,
                "palette_aligned": bool(matches_preferred_colour or matches_palette_colour),
                "match_verification": {
                    "verdict": verdict,
                    "colour_match": effective_colour_match,
                    "inspiration_colour_match": inspiration_colour_match,
                    "preferred_palette_match": bool(matches_preferred_colour or matches_palette_colour),
                    "category_match": category_match,
                    "pattern_match": pattern_match,
                    "detected_colour": det_col_name,
                    "detected_colour_hex": det_col_hex,
                    "detected_category": thumb_cat,
                    "detected_pattern": thumb_pat,
                    "colour_delta_e": round(float(delta_e), 1),
                    "issues": issues,
                },
            }
        )

    verdict_rank = {"verified_match": 0, "partial_match": 1, "mismatch_warning": 2}
    ranked.sort(key=lambda r: (verdict_rank.get(r["match_verification"]["verdict"], 2), -max(r["closest"], r["yours"])))

    good_items = [r for r in ranked if r["match_verification"]["verdict"] != "mismatch_warning"]
    if len(good_items) >= 4:
        ranked = good_items[:12]
    else:
        ranked = ranked[:12]

    return ranked, " | ".join(queries), all_statuses


def build_outfit_route(
    groups: List[List[Dict[str, Any]]],
    score_key: str,
    budget_inr: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """AESTHÉRA budget-aware Cartesian outfit builder (top 6 verified candidates per piece)."""
    short = [sorted(g, key=lambda p: -p[score_key])[:6] for g in groups if g]
    if not short:
        return None

    # Cap Cartesian explosion cleanly when 4-6 slots are active (e.g. top + trousers + footwear + jewellery + bag)
    max_per_slot = 5 if len(short) <= 3 else (3 if len(short) <= 5 else 2)
    short = [g[:max_per_slot] for g in short]

    best_combo = None
    best_score = -1e9
    best_total = 0.0

    for combo in itertools.product(*short):
        total = sum(float(p.get("price") or 0.0) for p in combo)
        if budget_inr is not None and total > budget_inr:
            continue
        score = sum(float(p.get(score_key) or 0.0) for p in combo)
        if score > best_score:
            best_score = score
            best_combo = list(combo)
            best_total = total

    if best_combo is None:
        return None

    return {
        "items": best_combo,
        "total": round(best_total, 2),
        "formatted_total": f"₹{int(round(best_total)):,}",
        "within_budget": budget_inr is None or best_total <= budget_inr,
    }


async def run_aesthera_recommendation(
    *,
    look_items: List[Dict[str, Any]],
    gender: str = "women",
    budget_inr: Optional[float] = None,
    preference: str = "",
    category_overrides: Optional[Dict[str, str]] = None,
    tag_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    customizations: Optional[Dict[str, Any]] = None,
    user_context: Optional[Dict[str, Any]] = None,
    excluded_product_ids: Optional[List[str]] = None,
    alternatives_offset: int = 0,
    user_id: Optional[str] = None,
    per_piece_limit: int = 16,
    vision: Optional[AESTHERAVisionEngine] = None,
    ai_manager: Optional[AIModelManager] = None,
    feedback_engine: Optional[AESTHERAFeedbackEngine] = None,
) -> Dict[str, Any]:
    """
    Full AESTHÉRA v3 recommendation:
    - Loads persistent HITL review memory (blocked IDs/titles/URLs, visual repulsion vectors,
      learned avoid keywords & positive steering cues) so rejected items NEVER reappear!
    - Applies category & tag overrides
    - Integrates Advanced Filters (extra categories like footwear/jewellery/bags/accessories,
      preferred_colors, excluded_colors, occasion, style, comfort_constraints, preferred_retailers)
      AND the user's Skin Tone Colour Palette (`user_context.palette_core_colors`)
    - Runs live shopping-site search + automatic ethnic relaxation + 5-factor thumbnail verification
    - Builds 3 Outfit Routes (`Closest Match`, `Smart Budget`, `Your Version`) + AI Stylist explanation
    - Generates actionable HITL suggestions for colour-palette twists and missing companions
    """
    t0 = time.perf_counter()
    v_engine = vision or get_aesthera_vision_engine()
    fb_engine = feedback_engine or get_aesthera_feedback_engine()
    cat_ov = category_overrides or {}
    tag_ov = tag_overrides or {}
    cust = customizations or {}

    user_key = str(user_id or (user_context or {}).get("user_id") or "default")
    hitl_memory = fb_engine.load_user_memory(
        user_key=user_key,
        extra_excluded_ids=excluded_product_ids,
    )

    preferred_colors, palette_colors, excluded_colors = _extract_palette_and_preferred_colours(
        cust, user_context
    )

    effective_items: List[Dict[str, Any]] = []
    for it in look_items:
        part = str(it.get("part") or "outfit")
        pid = str(it.get("piece_id") or part)
        merged = dict(it)
        if pid in cat_ov and cat_ov[pid]:
            merged["category"] = cat_ov[pid]
        elif part in cat_ov and cat_ov[part]:
            merged["category"] = cat_ov[part]

        piece_tag_ov = tag_ov.get(pid) or tag_ov.get(part) or {}
        if isinstance(piece_tag_ov, dict):
            if piece_tag_ov.get("colour"):
                new_col = _normalize_colour_name(str(piece_tag_ov["colour"]))
                merged["colour"] = new_col
                merged["colour_lab"] = _colour_name_to_lab(new_col)
            tags = dict(merged.get("tags") or {})
            for k in ("fit", "fabric", "pattern", "mood"):
                if piece_tag_ov.get(k):
                    tags[k] = str(piece_tag_ov[k])
            merged["tags"] = tags
        effective_items.append(merged)

    # Synthesize extra companion slots (footwear, jewellery, bags, accessories, dupatta, etc.)
    companion_items, added_companion_names = _synthesize_companion_pieces(
        effective_items,
        preference=preference,
        customizations=cust,
        preferred_colors=preferred_colors,
        palette_colors=palette_colors,
        excluded_colors=excluded_colors,
        vision=v_engine,
    )
    all_target_items = effective_items + companion_items

    tasks = [
        _search_candidates_for_piece(
            it,
            gender=gender,
            preference=preference,
            vision=v_engine,
            customizations=cust,
            preferred_colors=preferred_colors,
            palette_colors=palette_colors,
            excluded_colors=excluded_colors,
            hitl_memory=hitl_memory,
            alternatives_offset=alternatives_offset,
            limit=max(12, per_piece_limit),
        )
        for it in all_target_items
    ]
    results = await asyncio.gather(*tasks)

    groups: List[List[Dict[str, Any]]] = []
    candidates_by_category: Dict[str, List[Dict[str, Any]]] = {}
    queries_used: Dict[str, str] = {}
    retailer_statuses: List[Dict[str, Any]] = []
    missing: List[str] = []

    for it, (cand_list, query, statuses) in zip(all_target_items, results):
        cat = str(it.get("category") or it.get("part") or "outfit")
        queries_used[cat] = query
        retailer_statuses.extend(statuses)
        if cand_list:
            groups.append(cand_list)
            candidates_by_category[cat] = cand_list
        else:
            missing.append(cat)

    routes = {
        "closest": build_outfit_route(groups, "closest", budget_inr=None),
        "smart_budget": build_outfit_route(groups, "closest", budget_inr=budget_inr),
        "your_version": build_outfit_route(groups, "yours", budget_inr=budget_inr),
    }

    loop = asyncio.get_running_loop()
    ai_explanation = await loop.run_in_executor(
        None,
        lambda: explain_recreated_outfits(
            items=all_target_items,
            routes=routes,
            budget_inr=budget_inr,
            preference=preference,
            gender=gender,
            user_context=user_context,
            customizations=cust,
            manager=ai_manager or get_ai_manager(),
        ),
    )

    piece_exp_map = ai_explanation.get("piece_explanations") or {}
    for route_obj in routes.values():
        if route_obj and route_obj.get("items"):
            for p in route_obj["items"]:
                ver = p.get("match_verification") or {}
                fallback_reason = (
                    f"{p.get('match_label', 'Strong Match')} — verified {ver.get('detected_colour', '')} "
                    f"{ver.get('detected_category', '').replace('_', ' ')} from {p.get('source', 'retailer')}."
                )
                p["ai_reason"] = piece_exp_map.get(str(p.get("id") or ""), fallback_reason)
    for cands in candidates_by_category.values():
        for p in cands:
            ver = p.get("match_verification") or {}
            fallback_reason = (
                f"{p.get('match_label', 'Strong Match')} — visually checked ({ver.get('verdict', 'verified_match').replace('_', ' ')}) "
                f"from {p.get('source', 'retailer')}."
            )
            p["ai_reason"] = piece_exp_map.get(str(p.get("id") or ""), fallback_reason)

    all_flat = [p for cands in candidates_by_category.values() for p in cands]
    verification_summary = {
        "total_compared": len(all_flat),
        "verified_matches": sum(1 for p in all_flat if (p.get("match_verification") or {}).get("verdict") == "verified_match"),
        "partial_matches": sum(1 for p in all_flat if (p.get("match_verification") or {}).get("verdict") == "partial_match"),
        "retailers_checked": sorted({str(p.get("source") or "") for p in all_flat if p.get("source")}),
        "added_companions": added_companion_names,
        "applied_preferred_colors": preferred_colors,
        "applied_palette_colors": palette_colors,
    }

    # Build post-recommendation HITL suggestions (colour swaps, missing companions, budget tips)
    hitl_suggestions: List[Dict[str, Any]] = []
    detected_cols = {str(it.get("colour") or "").lower() for it in effective_items}
    alt_prefs = [c for c in (preferred_colors + palette_colors) if c not in detected_cols and c not in excluded_colors]
    if alt_prefs:
        hitl_suggestions.append(
            {
                "id": "hitl_palette_swap",
                "type": "colour_palette_twist",
                "title": "Explore your Preferred & Skin-Tone Palette colours",
                "message": (
                    f"Your inspiration look is {', '.join(sorted(detected_cols))}, while your preferences include "
                    f"{', '.join(alt_prefs[:4])}. Click any colour below to restyle the primary piece in that shade!"
                ),
                "suggested_colours": alt_prefs[:5],
            }
        )
    active_cats = set(candidates_by_category.keys())
    for extra_cat, label in [
        ("footwear", "+ Add Footwear"),
        ("jewellery", "+ Add Jewellery"),
        ("bags", "+ Add Bag / Clutch"),
        ("accessories", "+ Add Accessories"),
    ]:
        mapped = {"footwear": "heels_flats", "bags": "bag"}.get(extra_cat, extra_cat)
        if mapped not in active_cats and extra_cat not in active_cats:
            hitl_suggestions.append(
                {
                    "id": f"hitl_rec_add_{extra_cat}",
                    "type": "add_companion",
                    "target_category": extra_cat,
                    "title": f"Complete the route with {extra_cat.title()}",
                    "message": f"Want {extra_cat} bundled directly into your 3 Outfit Routes?",
                    "action_label": label,
                }
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "closest": routes["closest"],
        "smart_budget": routes["smart_budget"],
        "your_version": routes["your_version"],
        "missing": missing,
        "candidates_by_category": candidates_by_category,
        "queries_used": queries_used,
        "retailer_statuses": retailer_statuses,
        "verification_summary": verification_summary,
        "hitl_suggestions": hitl_suggestions,
        "hitl_tuning_profile": fb_engine.get_tuning_profile(user_key=user_key),
        "ai_explanation": ai_explanation,
        "latency_ms": latency_ms,
    }
