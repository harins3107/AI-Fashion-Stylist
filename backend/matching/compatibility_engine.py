"""
Phase 4 — Fashion Compatibility Engine for Match My Outfit.

Evaluates real product candidates against the base garment, styling specification,
and optional personal profile using:
1. Strict hard constraints BEFORE ranking (valid URL, availability, budget, category match,
   explicit color/style/comfort exclusions).
2. Transparent adaptive 7-dimension weighted ranking:
   - Colour harmony (CIELAB/CIEDE2000 color science + curated harmony rules)
   - Style compatibility
   - Occasion compatibility
   - Visual & texture compatibility (with explicit hook for FashionCLIP embeddings,
     never claiming embedding similarity alone proves outfit compatibility)
   - Personal fit & profile suggestions (non-dogmatic, user-overridable)
   - Explicit user preferences & feedback penalties
   - Budget & product availability/provenance quality
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.analysis.color_recommender import (
    MASTER_GARMENT_LIBRARY,
    delta_e_ciede2000,
    hex_to_rgb,
    rgb_to_cielab,
)
from backend.matching.knowledge_base import (
    get_harmonious_colors,
    normalize_color_family,
)
from backend.matching.models import (
    CompatibilityBreakdown,
    GarmentAnalysisResult,
    MatchedProductItem,
    StylingSpecification,
)
from backend.matching.profile_context import ExtendedPersonalProfile
from backend.shopping.models import ProductCandidate
from backend.shopping.retailers import COLOR_SYNONYMS, infer_color_from_text
from backend.shopping.url_utils import (
    URL_TYPE_DIRECT_PRODUCT,
    URL_TYPE_INVALID,
    classify_product_url,
    extract_asin,
    normalize_product_url,
)

# Build fast color-name -> CIELAB lookup from existing MASTER_GARMENT_LIBRARY
_COLOR_NAME_TO_LAB: Dict[str, Tuple[float, float, float]] = {}
for _entry in MASTER_GARMENT_LIBRARY:
    _name = str(_entry.get("name", "")).strip().lower()
    _hex = str(_entry.get("hex", "")).strip()
    if _name and _hex.startswith("#"):
        try:
            _rgb = hex_to_rgb(_hex)
            _COLOR_NAME_TO_LAB[_name] = rgb_to_cielab(*_rgb)
        except Exception:
            pass

# Base family reference CIELAB coordinates for fallback perceptual matching
_FAMILY_REF_HEX: Dict[str, str] = {
    "beige": "#D8C8B0",
    "white": "#F7F5F0",
    "black": "#1C1C1C",
    "navy": "#1E2D4F",
    "blue": "#3B6AA0",
    "maroon": "#6E1E2B",
    "red": "#B22222",
    "green": "#2F6B4F",
    "pink": "#D98A9C",
    "yellow": "#D4A017",
    "brown": "#7A5230",
    "grey": "#80858A",
    "purple": "#6B4C7A",
}
_FAMILY_REF_LAB: Dict[str, Tuple[float, float, float]] = {
    k: rgb_to_cielab(*hex_to_rgb(v)) for k, v in _FAMILY_REF_HEX.items()
}

# Category detection tokens for strict hard-constraint verification
_TARGET_CATEGORY_TOKENS: Dict[str, Tuple[str, ...]] = {
    "footwear": ("shoe", "sandal", "heel", "flat", "jutti", "kolhapuri", "loafer", "sneaker", "mule", "boot", "mojri", "mojari", "slipper", "wedge", "pump", "ballerina", "footwear", "slide"),
    "dupatta": ("dupatta", "chunri", "chunni", "odhani", "organza dupatta", "chanderi dupatta", "net dupatta", "silk dupatta"),
    "scarf": ("scarf", "stole", "shawl", "muffler", "wrap", "dupatta"),
    "bottoms": ("trouser", "pant", "jean", "chino", "cargo", "palazzo", "skirt", "churidar", "salwar", "legging", "sharara", "culotte", "dhoti", "jogger", "short"),
    "tops": ("top", "shirt", "blouse", "choli", "saree blouse", "kurta", "kurti", "tee", "t-shirt", "sweater", "tunic", "camisole", "knit"),
    "outerwear": ("jacket", "blazer", "coat", "shrug", "cardigan", "cape", "trench", "vest"),
    "bags": ("bag", "clutch", "potli", "tote", "purse", "sling", "handbag", "satchel", "backpack", "crossbody", "shoulder bag", "baguette", "wristlet"),
    "jewellery": ("earring", "jhumka", "chandbali", "necklace", "choker", "bangle", "bracelet", "ring", "pendant", "jewel", "stud", "hoop", "maang"),
    "accessories": ("belt", "sunglass", "watch", "scarf", "stole", "hair", "brooch", "clutch", "earring", "dupatta"),
    "dresses": ("dress", "gown", "anarkali", "maxi", "midi", "jumpsuit"),
}

_HIGH_HEEL_TOKENS = ("stiletto", "high heel", "pencil heel", "4 inch", "3.5 inch", "5 inch", "platform heel", "pointed heel")
_COMFORT_FOOTWEAR_TOKENS = ("flat", "jutti", "kolhapuri", "loafer", "ballerina", "mule", "low block", "kitten heel", "cushioned", "comfort", "sneaker", "mojri", "mojari")

_OCCASION_HINTS: Dict[str, Tuple[str, ...]] = {
    "college": ("casual", "cotton", "lightweight", "embroidered", "jutti", "flat", "everyday", "chic", "minimal", "boho", "festive", "printed", "tote", "jhumka"),
    "cultural": ("ethnic", "embroidered", "zari", "gota", "organza", "chanderi", "jutti", "kolhapuri", "jhumka", "potli", "festive", "traditional", "silk", "dupatta"),
    "wedding": ("bridal", "zari", "sequin", "banarasi", "silk", "velvet", "pearl", "kundan", "potli", "clutch", "festive", "embroidered", "ethnic", "metallic", "gold"),
    "festive": ("festive", "ethnic", "zari", "embroidered", "organza", "chanderi", "jutti", "jhumka", "gold", "traditional", "silk"),
    "office": ("formal", "tailored", "structured", "classic", "minimal", "solid", "loafer", "tote", "neutral", "clean", "leather", "pump"),
    "casual": ("casual", "everyday", "cotton", "relaxed", "sneaker", "flat", "denim", "sling", "minimal", "lightweight"),
    "party": ("party", "evening", "metallic", "sequin", "satin", "clutch", "statement", "glam", "shimmer", "sleek"),
    "formal": ("formal", "tailored", "satin", "structured", "elegant", "classic", "minimal", "clutch", "heel", "loafer"),
}


def _compute_adaptive_weights(
    spec: StylingSpecification,
    profile: ExtendedPersonalProfile,
) -> Dict[str, float]:
    """Compute adaptive 7-dimension weights summing cleanly to 1.0."""
    weights = {
        "color_harmony": 0.24,
        "style_compatibility": 0.16,
        "occasion_compatibility": 0.15,
        "visual_compatibility": 0.12,
        "personal_profile_fit": 0.12 if profile.has_any_profile else 0.0,
        "user_preferences": 0.11,
        "budget_availability": 0.10,
    }

    if spec.color_preferences or spec.color_harmony_preference != "balanced":
        weights["color_harmony"] += 0.05
        weights["user_preferences"] += 0.03
    if spec.occasion:
        weights["occasion_compatibility"] += 0.04
    if spec.budget_max_inr is not None:
        weights["budget_availability"] += 0.04
    if spec.comfort_constraints:
        weights["user_preferences"] += 0.04

    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _product_text(p: ProductCandidate) -> str:
    return f"{p.title or ''} {p.description or ''} {p.color or ''} {p.brand or ''} {p.category or ''}".lower()


def _resolve_lab(color_name: Optional[str], hex_code: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
    if hex_code and hex_code.startswith("#") and len(hex_code) in (4, 7):
        try:
            return rgb_to_cielab(*hex_to_rgb(hex_code))
        except Exception:
            pass
    if color_name:
        low = color_name.strip().lower()
        if low in _COLOR_NAME_TO_LAB:
            return _COLOR_NAME_TO_LAB[low]
        fam = normalize_color_family(low)
        return _FAMILY_REF_LAB.get(fam)
    return None


def extract_canonical_product_keys(product: ProductCandidate) -> Set[str]:
    """
    Build deterministic canonical identity keys for a product across shopping providers:
    - Exact product ID (`id:<id>`) and any deduplication-merged IDs (`raw_attributes.merged_product_ids`)
    - Verified Amazon ASIN (`asin:<ASIN>`) from explicit `asin`, `amz_in_<ASIN>`, or product URL
    - Normalized non-Google direct product URL (`url:<normalized_url>`)
    - Canonical retailer + normalized title token signature (`rt:<retailer_id>:<norm_title>`)
    """
    keys: Set[str] = set()
    pid = str(product.id or "").strip()
    if pid:
        keys.add(f"id:{pid.lower()}")
        if pid.lower().startswith("amz_in_") and len(pid) >= 17:
            keys.add(f"asin:{pid[7:].upper()}")

    raw = product.raw_attributes if isinstance(product.raw_attributes, dict) else {}
    for mid in raw.get("merged_product_ids") or []:
        mstr = str(mid or "").strip()
        if mstr:
            keys.add(f"id:{mstr.lower()}")
            if mstr.lower().startswith("amz_in_") and len(mstr) >= 17:
                keys.add(f"asin:{mstr[7:].upper()}")

    asin_val = str(product.asin or extract_asin(product.product_url) or "").strip().upper()
    if asin_val:
        keys.add(f"asin:{asin_val}")

    norm_url = normalize_product_url(product.product_url)
    if norm_url and "google." not in norm_url:
        keys.add(f"url:{norm_url.lower()}")

    rid = str(product.retailer_id or "").strip().lower()
    norm_title = re.sub(r"[^a-z0-9]+", " ", (product.title or "").lower()).strip()
    if rid and len(norm_title) >= 12:
        keys.add(f"rt:{rid}:{norm_title[:80]}")

    return keys


def passes_hard_constraints(
    product: ProductCandidate,
    *,
    target_category: str,
    spec: StylingSpecification,
    per_item_budget_max: Optional[float],
    excluded_product_ids: Optional[Set[str]] = None,
    excluded_canonical_keys: Optional[Set[str]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Apply strict hard constraints BEFORE ranking:
    - Valid non-invalid URL
    - Not explicitly out of stock
    - Not in excluded product IDs or canonical product identity keys
      (e.g. disliked / rejected / previously shown alternatives across providers)
    - Budget ceiling & floor
    - Required category alignment
    - Excluded colors & comfort/style exclusions (e.g. 'no high heels')
    """
    if excluded_product_ids:
        if product.id in excluded_product_ids:
            return False, "excluded_by_user_or_pagination"
        raw = product.raw_attributes if isinstance(product.raw_attributes, dict) else {}
        merged_ids = raw.get("merged_product_ids") or []
        if any(str(mid) in excluded_product_ids for mid in merged_ids):
            return False, "excluded_by_user_or_pagination"

    if excluded_canonical_keys:
        cand_keys = extract_canonical_product_keys(product)
        if cand_keys & excluded_canonical_keys:
            return False, "excluded_by_user_or_pagination"

    url_type = product.url_type or classify_product_url(product.product_url)
    if not product.product_url or url_type == URL_TYPE_INVALID:
        return False, "invalid_product_url"

    if product.in_stock is False:
        return False, "out_of_stock"

    # Strict budget enforcement
    if per_item_budget_max is not None and product.price is not None:
        if product.price > per_item_budget_max:
            return False, "exceeds_budget"
    if spec.budget_min_inr is not None and product.price is not None:
        if product.price < spec.budget_min_inr:
            return False, "below_min_budget"

    haystack = _product_text(product)

    # Category verification: ensure candidate actually belongs to target_category
    cat_tokens = _TARGET_CATEGORY_TOKENS.get(target_category.lower(), ())
    if cat_tokens:
        title_cat_text = f"{product.title or ''} {product.category or ''}".lower()
        if not any(tok in title_cat_text for tok in cat_tokens):
            return False, f"category_mismatch:{target_category}"

    # Excluded colors check
    for excl_color in spec.excluded_colors:
        terms = COLOR_SYNONYMS.get(excl_color.lower(), (excl_color.lower(),))
        if any(re.search(rf"\b{re.escape(t)}\b", haystack) for t in terms):
            return False, f"excluded_color:{excl_color}"

    # Comfort & style exclusions (e.g. avoid high heels)
    no_high_heels = any("no high heels" in c.lower() for c in spec.comfort_constraints) or any(
        "high heel" in s.lower() for s in spec.excluded_styles
    )
    if no_high_heels and target_category.lower() == "footwear":
        if any(tok in haystack for tok in _HIGH_HEEL_TOKENS):
            return False, "comfort_violation:high_heels"

    for excl_style in spec.excluded_styles:
        clean_s = excl_style.strip().lower()
        if clean_s and clean_s != "high heels" and re.search(rf"\b{re.escape(clean_s)}\b", haystack):
            return False, f"excluded_style:{clean_s}"

    return True, None


def _score_color_harmony(
    product: ProductCandidate,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
) -> Tuple[float, str]:
    """Score colour harmony (0-100) using curated harmony rules + CIELAB/CIEDE2000 delta-E."""
    haystack = _product_text(product)
    prod_color = product.color or infer_color_from_text(product.title or "")
    if not prod_color:
        try:
            from backend.ml.compatibility.outfit_intelligence import extract_real_product_attributes

            attrs = extract_real_product_attributes(
                title=product.title or "",
                description=product.description or "",
                explicit_color=product.color,
            )
            prod_color = attrs.get("color")
        except Exception:
            prod_color = None
    harmonious_names, rule = get_harmonious_colors(
        garment.primary_color, spec.color_harmony_preference
    )

    score = 60.0
    reason_bits: List[str] = []

    # 1. Curated harmony list match
    matched_harm = [c for c in harmonious_names if re.search(rf"\b{re.escape(c)}\b", haystack)]
    if matched_harm:
        score = 86.0
        reason_bits.append(f"{matched_harm[0].title()} creates {rule.replace('_', ' ')} harmony with {garment.primary_color}")
    elif prod_color and garment.secondary_colors:
        for sec in garment.secondary_colors:
            if sec.lower() in haystack:
                score = 88.0
                reason_bits.append(f"Echoes the garment's {sec} accent")
                break

    # 2. Perceptual CIEDE2000 refinement when CIELAB values are available
    base_lab = _resolve_lab(garment.primary_color, garment.primary_color_hex)
    prod_lab = _resolve_lab(prod_color, product.color_hex)
    if base_lab and prod_lab:
        de00 = delta_e_ciede2000(base_lab, prod_lab)
        if rule == "monochrome":
            if 5.0 <= de00 <= 25.0:
                score = min(98.0, score + 10.0)
            elif de00 > 55.0:
                score = max(40.0, score - 12.0)
        elif rule in ("contrast", "complementary"):
            if de00 >= 28.0:
                score = min(98.0, score + 8.0)
            elif de00 < 12.0:
                score = max(45.0, score - 10.0)
        else:
            # Balanced: moderate contrast avoids washout
            if 15.0 <= de00 <= 65.0:
                score = min(96.0, score + 6.0)

    note = reason_bits[0] if reason_bits else f"Neutral/versatile tone pairing with {garment.primary_color}"
    return min(100.0, max(20.0, score)), note


def _score_style_compatibility(
    product: ProductCandidate,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
) -> Tuple[float, str]:
    haystack = _product_text(product)
    score = 62.0
    desired_style = (spec.style or garment.style or "Classic").lower()

    if desired_style and desired_style in haystack:
        score += 20.0

    # Cultural & aesthetic coherence (Indian ethnic vs Western vs Fusion)
    indian_signals = ("ethnic", "embroidered", "zari", "gota", "organza", "chanderi", "jutti", "kolhapuri", "jhumka", "potli", "traditional", "mojri", "mojari", "silk", "banarasi", "kundan", "chandbali", "saree blouse", "choli")
    western_signals = ("minimal", "structured", "tailored", "leather", "loafer", "sneaker", "denim", "clean", "sleek", "classic", "crossbody", "baguette", "turn-lock", "blazer", "patent", "office wear")
    want_fusion = "fusion" in desired_style or "indo-western" in desired_style

    if garment.cultural_context == "indian":
        hits = sum(1 for tok in indian_signals if tok in haystack)
        sub_low = (garment.subcategory or garment.title or "").lower()
        if "saree" in sub_low and any(tok in haystack for tok in ("saree blouse", "choli", "silk blouse", "blouse")):
            score += 24.0
            return min(100.0, score), "Authentic readymade saree blouse pairing"
        if hits >= 2:
            score += 22.0
            return min(100.0, score), "Strong ethnic craftsmanship coherence"
        elif hits == 1:
            score += 14.0
            return min(100.0, score), "Complements Indian ethnic aesthetic"
        elif want_fusion and any(tok in haystack for tok in western_signals):
            score += 16.0
            return min(100.0, score), "Polished Indo-Western fusion pairing"
    elif garment.cultural_context == "western":
        ceremonial_ethnic = ("potli", "kundan", "chandbali", "mojari", "mojri", "jutti", "banarasi", "zari", "dupatta")
        if not want_fusion and any(tok in haystack for tok in ceremonial_ethnic):
            score -= 24.0
            return min(100.0, max(25.0, score)), "Traditional Indian ethnic piece contrasts with Western aesthetic"
        hits = sum(1 for tok in western_signals if tok in haystack)
        if hits >= 1:
            score += 18.0
            return min(100.0, score), "Aligns cleanly with contemporary styling"

    return min(100.0, max(25.0, score)), f"Compatible with {spec.style or garment.style} styling"


def _score_occasion_compatibility(
    product: ProductCandidate,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
) -> Tuple[float, str]:
    haystack = _product_text(product)
    occasion = (spec.occasion or (garment.suitable_occasions[0] if garment.suitable_occasions else "")).strip()
    if not occasion:
        return 72.0, "Versatile across everyday and dressy occasions"

    occ_low = occasion.lower()
    matched_tokens: List[str] = []
    for key, tokens in _OCCASION_HINTS.items():
        if key in occ_low:
            matched_tokens.extend(t for t in tokens if t in haystack)

    if len(matched_tokens) >= 2:
        return 94.0, f"Well suited for {occasion}"
    if len(matched_tokens) == 1:
        return 82.0, f"Appropriate for {occasion}"
    return 66.0, f"Adaptable for {occasion}"


def _score_visual_compatibility(
    product: ProductCandidate,
    garment: GarmentAnalysisResult,
    target_category: str,
    visual_similarity_score: Optional[float] = None,
) -> Tuple[float, str]:
    """
    Evaluate texture, print/embellishment balance, and optional visual representation signal.
    NOTE: Visual embedding similarity (e.g. FashionCLIP) is blended cautiously as a visual
    coherence signal and never treated as standalone proof of outfit compatibility.
    """
    haystack = _product_text(product)
    score = 68.0
    note = "Balanced visual weight and texture"

    has_heavy_garment_detail = bool(garment.embellishments) or garment.pattern.lower() not in ("solid", "plain")
    if has_heavy_garment_detail:
        # Refined/textured/sheer accents complement embroidered garments better than clashing busy prints
        if any(tok in haystack for tok in ("organza", "chiffon", "chanderi", "border", "solid", "scallop", "subtle", "embroidered", "gold", "pearl", "metallic")):
            score += 18.0
            note = "Refined texture complements the garment's detailing without visual clutter"
        elif any(tok in haystack for tok in ("neon", "camouflage", "tie-dye", "graffiti")):
            score -= 18.0
            note = "Busy graphic contrast may compete with base garment detailing"
    else:
        if any(tok in haystack for tok in ("embroidered", "textured", "printed", "woven", "pleated", "quilted", "metallic")):
            score += 14.0
            note = "Adds tactile visual interest to a clean base garment"

    if target_category == "footwear" and product.image_url:
        score += 4.0

    # Optional FashionCLIP / visual embedding blend (capped influence so compatibility rules dominate)
    if visual_similarity_score is not None:
        clipped_vis = max(0.0, min(100.0, float(visual_similarity_score)))
        score = 0.75 * score + 0.25 * clipped_vis

    return min(100.0, max(25.0, score)), note


def _score_personal_profile_fit(
    product: ProductCandidate,
    profile: ExtendedPersonalProfile,
    target_category: str,
) -> Tuple[float, Optional[str]]:
    """Non-dogmatic personal profile bonus (palette, favorite colors, face/body suggestions)."""
    if not profile.has_any_profile:
        return 70.0, None

    b = profile.base
    haystack = _product_text(product)
    score = 68.0
    note: Optional[str] = None

    for core in b.palette_core_colors:
        cname = (core.get("name") or "").lower() if isinstance(core, dict) else ""
        if cname and cname in haystack:
            score += 20.0
            note = f"Echoes your {b.palette_name or 'personal'} colour palette ({core.get('name')})"
            break

    if note is None and b.undertone_code:
        warm = ("gold", "tan", "beige", "maroon", "rust", "olive", "terracotta", "camel", "bronze")
        cool = ("silver", "navy", "emerald", "blush", "lavender", "white", "grey", "plum")
        if b.undertone_code == "warm" and any(w in haystack for w in warm):
            score += 14.0
            note = "Warm tone aligns with your undertone suggestion"
        elif b.undertone_code == "cool" and any(c in haystack for c in cool):
            score += 14.0
            note = "Cool tone aligns with your undertone suggestion"

    for fav in b.favorite_colors:
        if fav and fav.lower() in haystack:
            score += 10.0
            if not note:
                note = f"Includes your favourite colour ({fav})"
            break

    # Gentle face-proportion hint for jewellery/earrings only
    if target_category == "jewellery" and b.face_shape:
        fs = b.face_shape.lower()
        if fs in ("round", "square") and any(k in haystack for k in ("drop", "dangl", "jhumka", "chandbali", "long")):
            score += 8.0
        elif fs in ("oblong", "oval") and any(k in haystack for k in ("stud", "hoop", "jhumka", "pearl")):
            score += 8.0

    # Gentle avoid-color note (small penalty, never hard ban because user overrides apply)
    for avoid in b.palette_avoid_colors:
        aname = (avoid.get("name") or "").lower() if isinstance(avoid, dict) else ""
        if aname and aname in haystack:
            score -= 8.0
            break

    return min(100.0, max(35.0, score)), note


def _score_user_preferences(
    product: ProductCandidate,
    spec: StylingSpecification,
    target_category: str,
    feedback_penalties: Optional[Dict[str, float]] = None,
) -> Tuple[float, Optional[str]]:
    haystack = _product_text(product)
    score = 70.0
    note: Optional[str] = None

    if spec.color_preferences:
        for pref_c in spec.color_preferences:
            terms = COLOR_SYNONYMS.get(pref_c.lower(), (pref_c.lower(),))
            if any(re.search(rf"\b{re.escape(t)}\b", haystack) for t in terms):
                score += 20.0
                note = f"Matches your requested {pref_c} colour preference"
                break

    if spec.comfort_constraints and target_category == "footwear":
        if any(tok in haystack for tok in _COMFORT_FOOTWEAR_TOKENS):
            score += 18.0
            note = note or "Prioritizes comfortable low/flat footwear as requested"

    if spec.preferred_retailers and product.retailer_id in spec.preferred_retailers:
        score += 10.0

    if feedback_penalties and product.id in feedback_penalties:
        score = max(10.0, score - feedback_penalties[product.id])

    return min(100.0, max(20.0, score)), note


def _score_budget_and_availability(
    product: ProductCandidate,
    per_item_budget_max: Optional[float],
) -> Tuple[float, Optional[str]]:
    score = 65.0
    note: Optional[str] = None

    if product.price is not None:
        if per_item_budget_max is not None and per_item_budget_max > 0:
            ratio = product.price / per_item_budget_max
            if ratio <= 0.85:
                score += 22.0
                note = f"Comfortably within your ₹{int(per_item_budget_max):,} budget"
            elif ratio <= 1.0:
                score += 15.0
                note = f"Fits within your ₹{int(per_item_budget_max):,} budget"
        else:
            score += 10.0
    else:
        score -= 10.0

    url_type = product.url_type or classify_product_url(product.product_url)
    if url_type == URL_TYPE_DIRECT_PRODUCT:
        score += 8.0

    if product.rating is not None and product.rating >= 4.0:
        score += 5.0

    return min(100.0, max(20.0, score)), note


def garment_to_outfit_piece(garment: GarmentAnalysisResult) -> Any:
    """Convert a GarmentAnalysisResult into an OutfitPiece for Outfit Intelligence v2."""
    from backend.ml.compatibility.outfit_intelligence import OutfitPiece

    return OutfitPiece(
        piece_id=garment.garment_id,
        title=garment.title,
        category=garment.main_category,
        subcategory=garment.subcategory,
        color=garment.primary_color,
        color_hex=garment.primary_color_hex,
        secondary_colors=list(garment.secondary_colors),
        pattern=garment.pattern,
        fabric=garment.fabric_appearance.value if garment.fabric_appearance else None,
        fabric_uncertain=bool(garment.fabric_appearance.uncertain) if garment.fabric_appearance else True,
        silhouette=garment.silhouette,
        neckline=garment.neckline,
        length=garment.length,
        embellishments=list(garment.embellishments),
        formality=garment.formality,
        style=garment.style,
        cultural_context=garment.cultural_context,
    )


def product_to_outfit_piece(
    prod: ProductCandidate,
    *,
    target_category: str,
    visual_similarity_score: Optional[float] = None,
) -> Any:
    """Convert a retrieved ProductCandidate into an OutfitPiece for Outfit Intelligence v2."""
    from backend.ml.compatibility.outfit_intelligence import (
        OutfitPiece,
        extract_real_product_attributes,
        infer_formality,
    )

    attrs = extract_real_product_attributes(
        title=prod.title or "",
        description=f"{prod.description or ''} {prod.brand or ''}".strip(),
        explicit_color=prod.color or infer_color_from_text(prod.title or ""),
        category=target_category.lower(),
    )

    piece = OutfitPiece(
        piece_id=prod.id,
        title=prod.title or "Product",
        category=target_category.lower(),
        subcategory=prod.category,
        color=attrs["color"],
        color_hex=prod.color_hex,
        secondary_colors=list(attrs["secondary_colors"]),
        pattern=attrs["pattern"],
        fabric=attrs["fabric"],
        fabric_uncertain=bool(attrs["fabric_uncertain"]),
        silhouette=attrs["silhouette"],
        embellishments=list(attrs["embellishments"]),
        cultural_context=attrs["cultural_context"],
        price=prod.price,
        rating=prod.rating,
        retailer_id=prod.retailer_id,
        url_type=prod.url_type or classify_product_url(prod.product_url),
        in_stock=prod.in_stock,
        raw_text=f"{prod.description or ''} {prod.brand or ''}".strip(),
        visual_embedding_score=visual_similarity_score,
    )
    inferred_form, form_unc = infer_formality(piece)
    if not form_unc:
        piece.formality = inferred_form
    return piece


def rank_matching_candidates(
    *,
    candidates: List[ProductCandidate],
    target_category: str,
    garment: GarmentAnalysisResult,
    spec: StylingSpecification,
    profile: ExtendedPersonalProfile,
    per_item_budget_max: Optional[float] = None,
    excluded_product_ids: Optional[Set[str]] = None,
    excluded_canonical_keys: Optional[Set[str]] = None,
    feedback_penalties: Optional[Dict[str, float]] = None,
    visual_similarity_map: Optional[Dict[str, float]] = None,
    use_outfit_intelligence_v2: Optional[bool] = None,
    limit: int = 8,
) -> Tuple[List[MatchedProductItem], Dict[str, int]]:
    """
    Filter candidates by deterministic hard constraints, score across 7 adaptive dimensions,
    and optionally enrich with Outfit Intelligence v2 (whole-outfit relational scoring +
    confidence shrinkage + MMR diversity), falling back cleanly to baseline_7dim_v1 on any error.
    """
    if use_outfit_intelligence_v2 is None:
        try:
            from backend.ml.inference.ml_feature_flags import get_ml_feature_flags

            v2_active = get_ml_feature_flags().outfit_intelligence_v2_enabled
        except Exception:
            v2_active = False
    else:
        v2_active = bool(use_outfit_intelligence_v2)

    weights = _compute_adaptive_weights(spec, profile)
    rejected_counts: Dict[str, int] = {}
    ranked: List[MatchedProductItem] = []

    base_piece = garment_to_outfit_piece(garment) if v2_active else None

    for prod in candidates:
        ok, reject_reason = passes_hard_constraints(
            prod,
            target_category=target_category,
            spec=spec,
            per_item_budget_max=per_item_budget_max,
            excluded_product_ids=excluded_product_ids,
            excluded_canonical_keys=excluded_canonical_keys,
        )
        if not ok:
            key = reject_reason or "rejected"
            rejected_counts[key] = rejected_counts.get(key, 0) + 1
            continue

        vis_sim = visual_similarity_map.get(prod.id) if visual_similarity_map else None

        c_score, c_note = _score_color_harmony(prod, garment, spec)
        s_score, s_note = _score_style_compatibility(prod, garment, spec)
        o_score, o_note = _score_occasion_compatibility(prod, garment, spec)
        v_score, v_note = _score_visual_compatibility(
            prod, garment, target_category, visual_similarity_score=vis_sim
        )
        p_score, p_note = _score_personal_profile_fit(prod, profile, target_category)
        u_score, u_note = _score_user_preferences(prod, spec, target_category, feedback_penalties)
        b_score, b_note = _score_budget_and_availability(prod, per_item_budget_max)

        weighted_total = (
            c_score * weights["color_harmony"]
            + s_score * weights["style_compatibility"]
            + o_score * weights["occasion_compatibility"]
            + v_score * weights["visual_compatibility"]
            + p_score * weights["personal_profile_fit"]
            + u_score * weights["user_preferences"]
            + b_score * weights["budget_availability"]
        )

        sil_score: Optional[float] = None
        fab_score: Optional[float] = None
        outfit_compat_score: Optional[float] = None
        occ_ctx_score: Optional[float] = None
        pref_ctx_score: Optional[float] = None
        conf_score: Optional[float] = None
        conflict_flags: List[str] = []
        engine_version = "baseline_7dim_v1"
        v2_tip: Optional[str] = None

        if v2_active and base_piece is not None:
            try:
                from backend.ml.compatibility.outfit_intelligence import evaluate_complete_outfit

                cand_piece = product_to_outfit_piece(
                    prod,
                    target_category=target_category,
                    visual_similarity_score=vis_sim,
                )
                pair_eval = evaluate_complete_outfit(
                    outfit_id=f"{garment.garment_id}__{prod.id}",
                    pieces=[base_piece, cand_piece],
                    occasion=spec.occasion,
                    desired_style=spec.style or garment.style,
                    harmony_preference=spec.color_harmony_preference,
                    budget_max_inr=per_item_budget_max,
                    comfort_constraints=spec.comfort_constraints,
                    excluded_colors=spec.excluded_colors,
                    preferred_colors=spec.color_preferences,
                    profile=profile,
                )
                edge0 = pair_eval.pairwise_edges[0] if pair_eval.pairwise_edges else None
                if edge0 is not None:
                    sil_score = edge0.silhouette_score
                    fab_score = edge0.fabric_score
                outfit_compat_score = pair_eval.outfit_compatibility_score
                occ_ctx_score = pair_eval.occasion_context_score
                pref_ctx_score = pair_eval.personal_preference_score
                conf_score = pair_eval.confidence_score
                conflict_flags = list(pair_eval.conflicts)
                v2_tip = pair_eval.styling_tip
                # Blend v2 relational outfit intelligence (65%) with baseline 7-dim signals (35%)
                weighted_total = 0.65 * pair_eval.overall_score + 0.35 * weighted_total
                engine_version = "outfit_intelligence_v2"
            except Exception:
                # Automatic graceful fallback to baseline_7dim_v1
                engine_version = "baseline_7dim_v1"

        final_score = int(round(max(15.0, min(99.0, weighted_total))))

        # Assemble concise, evidence-based match explanation
        evidence: List[str] = [c_note]
        if o_note and spec.occasion:
            evidence.append(o_note)
        elif s_note:
            evidence.append(s_note)
        if u_note:
            evidence.append(u_note)
        elif p_note:
            evidence.append(p_note)
        elif b_note:
            evidence.append(b_note)

        why_text = ". ".join(dict.fromkeys(e.rstrip(".") for e in evidence[:3] if e)) + "."
        cautions: List[str] = []
        if prod.price is None:
            cautions.append("Price unavailable from retailer listing; verify on product page.")
        if conflict_flags:
            cautions.extend(conflict_flags[:2])

        breakdown = CompatibilityBreakdown(
            color_harmony=c_score,
            style_compatibility=s_score,
            occasion_compatibility=o_score,
            visual_compatibility=v_score,
            personal_profile_fit=p_score,
            user_preferences=u_score,
            budget_availability=b_score,
            weights_used=weights,
            harmony_rule=spec.color_harmony_preference,
            hard_constraints_passed=True,
            silhouette_compatibility=sil_score,
            fabric_compatibility=fab_score,
            outfit_compatibility_score=outfit_compat_score,
            occasion_context_score=occ_ctx_score,
            personal_preference_score=pref_ctx_score,
            confidence_score=conf_score,
            conflict_flags=conflict_flags,
            engine_version=engine_version,
        )

        ranked.append(
            MatchedProductItem(
                product=prod.to_dict(),
                target_category=target_category,
                compatibility_score=final_score,
                breakdown=breakdown,
                why_it_matches=why_text,
                styling_tip=v2_tip or v_note,
                cautions=cautions,
            )
        )

    ranked.sort(
        key=lambda item: (
            item.compatibility_score,
            1 if item.product.get("url_type") == URL_TYPE_DIRECT_PRODUCT else 0,
            item.product.get("rating") or 0.0,
        ),
        reverse=True,
    )

    if v2_active and len(ranked) > 2:
        try:
            from backend.ml.compatibility.outfit_intelligence import rerank_diverse_candidates

            item_by_id = {it.product["id"]: it for it in ranked}
            mmr_in = [
                {
                    "id": it.product["id"],
                    "title": it.product.get("title") or "",
                    "brand": it.product.get("brand") or "",
                    "color": it.product.get("color") or infer_color_from_text(it.product.get("title") or ""),
                    "retailer_id": it.product.get("retailer_id") or "",
                    "subcategory": it.product.get("category") or it.target_category,
                    "score": float(it.compatibility_score),
                }
                for it in ranked
            ]
            mmr_out = rerank_diverse_candidates(mmr_in, score_key="score", top_k=max(1, limit), lambda_relevance=0.75)
            return [item_by_id[row["id"]] for row in mmr_out if row["id"] in item_by_id], rejected_counts
        except Exception:
            pass

    return ranked[: max(1, limit)], rejected_counts
