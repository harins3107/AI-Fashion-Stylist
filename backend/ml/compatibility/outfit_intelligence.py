"""
Stage 6 — Strengthened Whole-Outfit Compatibility Intelligence Engine (v2).

Designed as a clean, modular, additive intelligence layer built AROUND the existing
7-dimensional compatibility engine (`backend/matching/compatibility_engine.py`) without
modifying production defaults or bypassing deterministic hard constraints.

Core capabilities:
1. Colour coordination: CIELAB/CIEDE2000 + hue harmony (monochrome, analogous,
   complementary, triadic, neutral-accent) + warm/cool temperature + anti-washout
   + 60-30-10 dominant/accent proportion checking.
2. Silhouette & proportion interactions: fitted-vs-relaxed balance, length/layering
   rules, and neckline-to-jewellery interaction checks.
3. Fabric, texture & seasonal compatibility: visual fabric-family contrast bonuses,
   seasonal/formality material conflict penalties, and uncertainty dampening.
4. Style & formality consistency: formality distance ladder, explicit style-clash
   penalties, and intentional Indo-Western fusion recognition.
5. Indian ethnic fashion intelligence: distinct rules for saree, kurta/anarkali,
   lehenga, salwar suit, dupatta, sherwani/Nehru jacket, juttis/kolhapuris/potlis.
6. Whole-outfit compatibility graph G=(V, E): evaluates ALL pairwise garment edges
   (not just base<->item), weakest-link bottleneck penalties, pattern overload,
   hero-colour clutter, metal hardware continuity, and accessory lift/drag impact.
7. Separate transparent scores (Outfit Compatibility, Occasion Suitability,
   Personal Preference & Value) + confidence-aware shrinkage + MMR diversity ranking.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.analysis.color_recommender import (
    delta_e_ciede2000,
    hex_to_rgb,
    rgb_to_cielab,
)
from backend.matching.compatibility_engine import (
    _FAMILY_REF_HEX,
    _FAMILY_REF_LAB,
    _compute_adaptive_weights,
    _score_budget_and_availability,
    _score_color_harmony,
    _score_occasion_compatibility,
    _score_personal_profile_fit,
    _score_style_compatibility,
    _score_user_preferences,
    _score_visual_compatibility,
    passes_hard_constraints,
)
from backend.matching.knowledge_base import get_harmonious_colors, normalize_color_family
from backend.matching.models import (
    GarmentAnalysisResult,
    StylingSpecification,
)
from backend.matching.profile_context import ExtendedPersonalProfile
from backend.shopping.models import ProductCandidate
from backend.shopping.retailers import infer_color_from_text

# ---------------------------------------------------------------------------
# Color Science Extensions: Temperature, Hue Wheel & Neutrality
# ---------------------------------------------------------------------------

NEUTRAL_FAMILIES = frozenset({"white", "beige", "black", "grey", "navy", "brown"})
WARM_FAMILIES = frozenset({"red", "maroon", "yellow", "brown", "beige"})
COOL_FAMILIES = frozenset({"blue", "navy", "green", "purple", "grey"})

# Approximate hue angle (degrees on 0..360 RYB/perceptual wheel) for chromatic families
_FAMILY_HUE_DEG: Dict[str, float] = {
    "red": 0.0,
    "maroon": 350.0,
    "pink": 330.0,
    "yellow": 55.0,
    "green": 135.0,
    "blue": 215.0,
    "navy": 225.0,
    "purple": 280.0,
    "brown": 30.0,
}

# Warm vs cool metallic hardware tokens
_GOLD_METAL_TOKENS = ("gold", "golden", "antique gold", "light gold", "zari", "brass", "bronze", "copper", "kundan", "polki", "rose gold", "champagne", "gota")
_SILVER_METAL_TOKENS = ("silver", "oxidized", "oxidised", "chrome", "platinum", "pewter", "rhodium", "gunmetal")

# Real-world colour vocabulary for honest extraction from retailer titles/descriptions
# Ordered longest/most-specific first so "off-white" matches before "white", "rose gold" before "gold"
_REAL_PRODUCT_COLORS: Tuple[Tuple[str, str], ...] = (
    ("off-white", "Off-White"),
    ("off white", "Off-White"),
    ("antique gold", "Gold"),
    ("light gold", "Gold"),
    ("rose gold", "Rose Gold"),
    ("oxidised silver", "Silver"),
    ("oxidized silver", "Silver"),
    ("navy blue", "Navy"),
    ("royal blue", "Blue"),
    ("sky blue", "Blue"),
    ("indigo blue", "Navy"),
    ("emerald green", "Green"),
    ("olive green", "Olive"),
    ("sage green", "Sage"),
    ("mint green", "Green"),
    ("forest green", "Green"),
    ("dark brown", "Brown"),
    ("light beige", "Beige"),
    ("dusty rose", "Pink"),
    ("golden", "Gold"),
    ("gold", "Gold"),
    ("silver", "Silver"),
    ("oxidised", "Silver"),
    ("oxidized", "Silver"),
    ("ivory", "Ivory"),
    ("cream", "Cream"),
    ("ecru", "Cream"),
    ("champagne", "Gold"),
    ("beige", "Beige"),
    ("nude", "Beige"),
    ("taupe", "Beige"),
    ("khaki", "Beige"),
    ("camel", "Tan"),
    ("tan", "Tan"),
    ("brown", "Brown"),
    ("mocha", "Brown"),
    ("bronze", "Brown"),
    ("copper", "Rust"),
    ("rust", "Rust"),
    ("terracotta", "Rust"),
    ("maroon", "Maroon"),
    ("burgundy", "Burgundy"),
    ("wine", "Maroon"),
    ("crimson", "Red"),
    ("red", "Red"),
    ("coral", "Pink"),
    ("peach", "Pink"),
    ("blush", "Pink"),
    ("magenta", "Pink"),
    ("fuchsia", "Pink"),
    ("pink", "Pink"),
    ("emerald", "Green"),
    ("olive", "Olive"),
    ("sage", "Sage"),
    ("teal", "Green"),
    ("green", "Green"),
    ("indigo", "Navy"),
    ("navy", "Navy"),
    ("blue", "Blue"),
    ("mustard", "Yellow"),
    ("yellow", "Yellow"),
    ("lavender", "Purple"),
    ("lilac", "Purple"),
    ("plum", "Purple"),
    ("mauve", "Purple"),
    ("purple", "Purple"),
    ("charcoal", "Grey"),
    ("grey", "Grey"),
    ("gray", "Grey"),
    ("black", "Black"),
    ("white", "White"),
    ("pearl", "Ivory"),
)

# Formality numeric ladder (0=athletic .. 4=formal/festive)
FORMALITY_LADDER: Dict[str, float] = {
    "athletic": 0.0,
    "casual": 1.0,
    "smart_casual": 2.0,
    "semi_formal": 3.0,
    "formal": 4.0,
    "festive": 4.0,
}

# Fabric / texture classification & seasonal/formality properties
_FABRIC_TOKENS: Dict[str, Tuple[str, ...]] = {
    "sheer_delicate": ("organza", "orgenza", "chiffon", "georgette", "net", "tulle", "lace", "mesh_lace", "tissue", "supernet"),
    "rich_festive": (
        "banarasi", "kanjeevaram", "brocade", "velvet", "zari", "zardozi", "satin", "jacquard",
        "tussar", "raw silk", "art silk", "silk blend", "cotton silk", "handloom silk", "silk",
        "gota patti", "gota", "sequin", "sequance", "kundan", "polki", "metallic",
    ),
    "breathable_natural": ("cotton", "linen", "khadi", "chanderi", "mulmul", "malmal", "rayon", "viscose", "chambray", "poplin", "muslin", "modal", "slub", "cotton flex"),
    "structured_tailored": (
        "wool", "tweed", "crepe", "twill", "suiting", "patent leather", "faux leather", "vegan leather",
        "pu leather", "pu", "leather", "suede", "structured", "canvas_structured", "polyester", "polyblend",
        "synthetic", "single breasted", "double breasted",
    ),
    "denim": ("denim", "jean", "selvedge"),
    "knit_cozy": ("knit", "cashmere", "fleece", "corduroy", "chunky", "ribbed", "pashmina", "heavy wool"),
    "athletic_tech": ("mesh", "nylon", "dri-fit", "spandex", "neoprene", "running", "gym", "track", "jersey", "sport", "athletic", "eva sole"),
}

_WINTER_FABRICS = frozenset({"knit_cozy", "structured_tailored"})  # heavy wool/fleece/velvet
_SUMMER_FABRICS = frozenset({"breathable_natural", "sheer_delicate"})

# Silhouette / volume tokens
_FITTED_TOKENS = (
    "slim", "fitted", "tailored", "bodycon", "pencil", "straight", "tapered", "churidar",
    "skinny", "cropped", "structured", "cigarette", "regular fit", "single breasted",
    "double breasted", "wrap-style", "button-down", "button down", "sheath",
)
_VOLUMINOUS_TOKENS = (
    "oversized", "relaxed", "flowy", "flared", "flare", "wide-leg", "wide leg", "palazzo",
    "sharara", "anarkali", "lehenga", "maxi", "a-line", "baggy", "boxy", "balloon",
    "draped", "ghera", "tiered", "loose fit",
)

# Loud pattern / heavy detail tokens
_LOUD_PATTERN_TOKENS = (
    "floral", "paisley", "printed", "print", "ikat", "bandhani", "leheriya",
    "tie-dye", "camouflage", "animal print", "leopard", "zebra", "plaid",
    "checkered", "striped", "polka", "geometric", "graphic", "abstract",
    "heavy embroidered", "heavily embroidered", "sequin", "sequance", "mirror work", "zardozi", "brocade",
)
_SUBTLE_TEXTURE_TOKENS = (
    "solid", "plain", "minimal", "subtle", "border", "scallop", "tonal",
    "self-design", "matte", "textured", "pleated", "ribbed", "woven", "embossed",
)

# Embellishments extractable from real titles
_EMBELLISHMENT_TOKENS: Tuple[str, ...] = (
    "zari", "gota patti", "gota", "kundan", "polki", "sequin", "sequance",
    "mirror work", "bead", "beaded", "pearl", "stone", "embroidered", "embroidery",
    "ghungroo", "tassel", "lace", "glitter", "metallic",
)

# Pre-compiled single-pass regexes for fast CPU-only attribute extraction (<1ms per outfit)
_COLOR_TOKEN_MAP: Dict[str, str] = {tok: canon for tok, canon in _REAL_PRODUCT_COLORS}
_COLOR_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok, _ in _REAL_PRODUCT_COLORS) + r")\b"
)
_FABRIC_REGEX_BY_FAMILY: List[Tuple[str, re.Pattern[str]]] = [
    (fam, re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True)) + r")\b"))
    for fam, tokens in _FABRIC_TOKENS.items()
]
_EMBELLISHMENT_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in sorted(_EMBELLISHMENT_TOKENS, key=len, reverse=True)) + r")\b"
)

# Neckline tokens relevant to jewellery interaction
_HIGH_OR_BUSY_NECKLINE_TOKENS = ("mandarin", "high neck", "collar", "turtle", "halter", "boat", "embroidered neck", "heavy yoke", "sweetheart_heavy")
_OPEN_NECKLINE_TOKENS = ("v-neck", "v neck", "scoop", "sweetheart", "round neck", "square neck", "off-shoulder", "strapless", "deep")


@dataclass
class OutfitPiece:
    """Normalized representation of a garment or accessory inside a complete outfit graph."""

    piece_id: str
    title: str
    category: str                  # tops, bottoms, dresses, outerwear, ethnic, footwear, dupatta, bags, jewellery, accessories
    subcategory: Optional[str] = None
    color: Optional[str] = None
    color_hex: Optional[str] = None
    secondary_colors: List[str] = field(default_factory=list)
    pattern: Optional[str] = None
    fabric: Optional[str] = None
    fabric_uncertain: bool = True
    silhouette: Optional[str] = None
    neckline: Optional[str] = None
    length: Optional[str] = None
    embellishments: List[str] = field(default_factory=list)
    formality: Optional[str] = None
    style: Optional[str] = None
    cultural_context: str = "universal"   # indian | western | fusion | universal
    price: Optional[float] = None
    rating: Optional[float] = None
    retailer_id: Optional[str] = None
    url_type: Optional[str] = None
    in_stock: Optional[bool] = True
    raw_text: str = ""
    visual_embedding_score: Optional[float] = None  # optional Model 2 signal (0..100)

    def full_text(self) -> str:
        parts = [
            self.title,
            self.category,
            self.subcategory or "",
            self.color or "",
            " ".join(self.secondary_colors),
            self.pattern or "",
            self.fabric or "",
            self.silhouette or "",
            self.neckline or "",
            self.length or "",
            " ".join(self.embellishments),
            self.formality or "",
            self.style or "",
            self.raw_text,
        ]
        return " ".join(p for p in parts if p).lower()


@dataclass
class PairwiseEdgeScore:
    piece_a_id: str
    piece_b_id: str
    pair_label: str
    color_score: float
    silhouette_score: float
    fabric_score: float
    style_formality_score: float
    cultural_score: float
    edge_score: float
    confidence: float
    conflicts: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "piece_a_id": self.piece_a_id,
            "piece_b_id": self.piece_b_id,
            "pair_label": self.pair_label,
            "color_score": round(self.color_score, 1),
            "silhouette_score": round(self.silhouette_score, 1),
            "fabric_score": round(self.fabric_score, 1),
            "style_formality_score": round(self.style_formality_score, 1),
            "cultural_score": round(self.cultural_score, 1),
            "edge_score": round(self.edge_score, 1),
            "confidence": round(self.confidence, 2),
            "conflicts": list(self.conflicts),
            "strengths": list(self.strengths),
        }


@dataclass
class CompleteOutfitEvaluation:
    """Comprehensive evaluation of a complete multi-piece outfit."""

    outfit_id: str
    piece_ids: List[str]
    overall_score: float
    outfit_compatibility_score: float     # Aesthetic & structural harmony across the full graph
    occasion_context_score: float         # Occasion, formality, time-of-day, season/weather
    personal_preference_score: float      # User preferences, profile fit, comfort, budget
    confidence_score: float               # 0..1 attribute completeness & certainty
    hard_constraints_passed: bool
    pairwise_edges: List[PairwiseEdgeScore]
    graph_interactions: Dict[str, Any]
    conflicts: List[str]
    strengths: List[str]
    accessory_impact: Optional[float]     # +ve if accessories lift the outfit, -ve if they drag it down
    explanation: str
    styling_tip: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "outfit_id": self.outfit_id,
            "piece_ids": list(self.piece_ids),
            "overall_score": round(self.overall_score, 2),
            "outfit_compatibility_score": round(self.outfit_compatibility_score, 2),
            "occasion_context_score": round(self.occasion_context_score, 2),
            "personal_preference_score": round(self.personal_preference_score, 2),
            "confidence_score": round(self.confidence_score, 2),
            "hard_constraints_passed": self.hard_constraints_passed,
            "pairwise_edges": [e.to_dict() for e in self.pairwise_edges],
            "graph_interactions": dict(self.graph_interactions),
            "conflicts": list(self.conflicts),
            "strengths": list(self.strengths),
            "accessory_impact": round(self.accessory_impact, 2) if self.accessory_impact is not None else None,
            "explanation": self.explanation,
            "styling_tip": self.styling_tip,
        }


# ---------------------------------------------------------------------------
# Attribute Inference Helpers (Honest, Deterministic, Uncertainty-Aware)
# ---------------------------------------------------------------------------

def extract_real_product_attributes(
    *,
    title: str,
    description: str = "",
    explicit_color: Optional[str] = None,
    category: str = "",
) -> Dict[str, Any]:
    """
    Extract honest, verifiable garment/accessory attributes directly from real
    retailer product titles and descriptions without fabricating missing fields.
    """
    text = f"{title or ''} {description or ''}".strip()
    low = text.lower()

    # 1. Primary + secondary colours (single-pass pre-compiled regex)
    detected_colors: List[str] = []
    seen_low: Set[str] = set()
    if explicit_color and explicit_color.strip():
        detected_colors.append(explicit_color.strip())
        seen_low.add(explicit_color.strip().lower())
    for m in _COLOR_REGEX.finditer(low):
        canonical = _COLOR_TOKEN_MAP.get(m.group(1))
        if canonical and canonical.lower() not in seen_low:
            detected_colors.append(canonical)
            seen_low.add(canonical.lower())
            if len(detected_colors) >= 3:
                break

    primary_color = detected_colors[0] if detected_colors else None
    secondary_colors = detected_colors[1:] if len(detected_colors) > 1 else []

    # 2. Explicit fabric mention (pre-compiled family regexes)
    fabric_val: Optional[str] = None
    for _, pat in _FABRIC_REGEX_BY_FAMILY:
        fm = pat.search(low)
        if fm:
            fabric_val = fm.group(1)
            break

    # 3. Silhouette / fit
    silhouette_val: Optional[str] = None
    for tok in _VOLUMINOUS_TOKENS:
        if tok in low:
            silhouette_val = tok
            break
    if silhouette_val is None:
        for tok in _FITTED_TOKENS:
            if tok in low:
                silhouette_val = tok
                break

    # 4. Pattern
    pattern_val: Optional[str] = None
    if any(k in low for k in ("solid", "plain", "minimalist", "minimal")):
        pattern_val = "Solid"
    elif any(k in low for k in ("handblock", "block print")):
        pattern_val = "Handblock Printed"
    elif any(k in low for k in ("floral", "paisley", "printed", "print")):
        pattern_val = "Printed"
    elif any(k in low for k in ("striped", "stripe")):
        pattern_val = "Striped"
    elif any(k in low for k in ("plaid", "checkered", "checked")):
        pattern_val = "Checked"
    elif any(k in low for k in ("brocade", "jacquard", "woven")):
        pattern_val = "Woven"
    elif any(k in low for k in ("embroidered", "embroidery", "zari", "gota", "sequin", "sequance")):
        pattern_val = "Embroidered"
    elif any(k in low for k in ("textured", "embossed", "pleated", "quilted")):
        pattern_val = "Textured"

    # 5. Embellishments (single-pass pre-compiled regex)
    embellishments = list(dict.fromkeys(m.group(1) for m in _EMBELLISHMENT_REGEX.finditer(low)))[:4]

    # 6. Cultural context (Indian ethnic vs Western vs universal)
    indian_strong = (
        "kurta", "kurti", "saree", "sari", "lehenga", "dupatta", "jutti", "juttis",
        "kolhapuri", "mojari", "mojri", "potli", "jhumka", "chandbali", "choli",
        "zari", "banarasi", "chanderi", "anarkali", "churidar", "palazzo", "sharara",
        "kundan", "polki", "gota", "ghungroo", "rajasthani", "punjabi", "ethnic",
        "oxidised", "oxidized", "handloom", "khadi",
    )
    western_strong = (
        "blazer", "sneaker", "retro sneaker", "mid top", "formal shirt", "office wear",
        "crossbody", "baguette", "turn-lock", "sling bag", "western", "patent leather",
        "double-breasted", "single breasted", "denim", "trench",
    )
    has_ind = any(tok in low for tok in indian_strong)
    has_west = any(tok in low for tok in western_strong)
    if has_ind and not has_west:
        cultural = "indian"
    elif has_west and not has_ind:
        cultural = "western"
    elif has_ind and has_west:
        cultural = "fusion"
    else:
        cultural = "universal"

    return {
        "color": primary_color,
        "secondary_colors": secondary_colors,
        "fabric": fabric_val,
        "fabric_uncertain": fabric_val is None,
        "silhouette": silhouette_val,
        "pattern": pattern_val,
        "embellishments": embellishments,
        "cultural_context": cultural,
    }


def infer_fabric_family(piece: OutfitPiece) -> Tuple[Optional[str], bool]:
    """Infer coarse fabric family from explicit fabric field or product text (pre-compiled)."""
    text = piece.full_text()
    fab_low = (piece.fabric or "").lower()
    for fam, pat in _FABRIC_REGEX_BY_FAMILY:
        if pat.search(text):
            explicit_match = bool(fab_low and pat.search(fab_low))
            return fam, (piece.fabric_uncertain and not explicit_match)
    return None, True


def infer_formality(piece: OutfitPiece) -> Tuple[str, bool]:
    """
    Infer formality level calibrated for real-world Indian & Western retail titles,
    handling multi-keyword SEO titles cleanly (e.g. 'Wedding, Festive & Casual Wear').
    """
    if piece.formality and piece.formality.lower() in FORMALITY_LADDER:
        return piece.formality.lower(), False
    text = piece.full_text()
    cat = (piece.category or "").lower()

    # 1. Athletic / Sports always unambiguous
    if any(k in text for k in ("running", "gym", "athletic", "sport shoe", "track pant", "flip flop", "flip-flop", "slides", "hoodie", "sweatpant")):
        return "athletic", False

    # 2. Boho / Oxidized silver jewellery is smart_casual / everyday ethnic (NOT bridal festive!)
    if cat == "jewellery" and any(k in text for k in ("oxidized", "oxidised", "boho")):
        return "smart_casual", False

    # 3. Distinctly Festive / Ceremonial Indian items (check BEFORE generic casual/cotton words!)
    if any(k in text for k in ("bridal", "wedding", "zari", "zardozi", "banarasi", "kundan", "polki", "lehenga", "sherwani", "potli", "chandbali", "gota patti", "gota", "sequin", "sequance", "brocade")):
        return "festive", False
    if any(k in text for k in ("saree blouse", "choli", "handloom silk", "silk blouse")) or (
        "blouse" in text and any(k in text for k in ("silk", "embroidered", "ethnic", "saree"))
    ):
        return "festive", False
    if any(k in text for k in ("jutti", "mojari", "mojri")) and any(k in text for k in ("embroidered", "festive", "party", "gold", "rajasthani", "punjabi", "fancy")):
        return "festive", False
    if "organza" in text and "dupatta" in text:
        return "festive", False
    if any(k in text for k in ("jhumka", "festive")) and not any(k in text for k in ("oxidized", "oxidised", "boho")):
        return "festive", False

    # 4. Formal Western & Evening pieces
    if any(k in text for k in ("tuxedo", "evening gown", "stiletto", "satin clutch", "silk saree", "glitter block heel", "luxury golden", "formal wear", "formal blazer")):
        return "formal", False

    # 5. Semi-formal & elevated smart wear (block heels, heeled sandals, blazers, tailored trousers, structured bags, palazzos, dupattas)
    if any(k in text for k in ("block heel", "heeled sandal", "kitten heel", "pump", "patent leather", "blazer", "formal shirt", "office wear", "suit trouser", "oxford", "structured", "turn-lock", "shoulder bag", "baguette", "clutch", "palazzo", "churidar", "sharara", "dupatta", "chanderi")):
        return "semi_formal", False

    # 6. Casual footwear & casual tops/denim
    if any(k in text for k in ("sneaker", "retro sneaker", "mid top", "lace-up", "denim", "jean", "t-shirt", "tee", "backpack", "flat sandal")):
        return "casual", False

    # 7. Smart casual defaults (kurtas, loafers, midi dresses, trousers, sling bags, regular shirts)
    if any(k in text for k in ("trouser", "loafer", "kurta", "kurti", "midi dress", "jutti", "kolhapuri", "sling bag", "crossbody", "handbag", "shirt", "jacket", "top")):
        return "smart_casual", True

    if any(k in text for k in ("casual", "cotton", "linen")):
        return "casual", True
    return "smart_casual", True


def infer_volume(piece: OutfitPiece) -> Optional[str]:
    text = piece.full_text()
    if any(tok in text for tok in _VOLUMINOUS_TOKENS):
        return "voluminous"
    if any(tok in text for tok in _FITTED_TOKENS):
        return "fitted"
    return None


def infer_indian_subrole(piece: OutfitPiece) -> Optional[str]:
    text = piece.full_text()
    if any(k in text for k in ("saree", "sari", "kanjeevaram", "banarasi saree")):
        return "saree"
    if any(k in text for k in ("lehenga", "ghagra", "chaniya")):
        return "lehenga"
    if any(k in text for k in ("sherwani", "bandhgala", "nehru jacket", "achkan")):
        return "sherwani"
    if any(k in text for k in ("anarkali", "kurta", "kurti", "salwar", "kameez")):
        return "kurta"
    if any(k in text for k in ("dupatta", "chunri", "chunni", "odhani")):
        return "dupatta"
    if any(k in text for k in ("blouse", "choli")):
        return "blouse"
    if any(k in text for k in ("jutti", "kolhapuri", "mojari", "mojri")):
        return "ethnic_footwear"
    if any(k in text for k in ("potli", "batua")):
        return "ethnic_bag"
    if any(k in text for k in ("jhumka", "chandbali", "kundan", "maang", "bangle", "polki", "oxidized", "oxidised")):
        return "ethnic_jewellery"
    return None


def infer_metal_tone(piece: OutfitPiece) -> Optional[str]:
    text = piece.full_text()
    has_gold = any(tok in text for tok in _GOLD_METAL_TOKENS)
    has_silver = any(tok in text for tok in _SILVER_METAL_TOKENS)
    if has_gold and not has_silver:
        return "gold"
    if has_silver and not has_gold:
        return "silver"
    return None


def is_loud_pattern(piece: OutfitPiece) -> bool:
    pat = (piece.pattern or "").lower()
    if pat in ("solid", "plain", "minimal"):
        return False
    text = piece.full_text()
    if any(tok in text for tok in _LOUD_PATTERN_TOKENS):
        # Border-only or subtle accents are NOT loud overall patterns
        if "border" in text and not any(k in text for k in ("heavy", "all-over", "all over", "floral", "paisley", "tie-dye", "camouflage", "leopard", "plaid", "checkered")):
            return False
        return True
    return False


def _resolve_piece_lab(piece: OutfitPiece) -> Optional[Tuple[float, float, float]]:
    if piece.color_hex and piece.color_hex.startswith("#") and len(piece.color_hex) in (4, 7):
        try:
            return rgb_to_cielab(*hex_to_rgb(piece.color_hex))
        except Exception:
            pass
    cname = piece.color or infer_color_from_text(piece.title)
    if cname:
        fam = normalize_color_family(cname)
        return _FAMILY_REF_LAB.get(fam)
    return None


def _hue_angle_diff(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


# ---------------------------------------------------------------------------
# Dimension Evaluators (Pairwise Relational Intelligence)
# ---------------------------------------------------------------------------

def evaluate_color_coordination(
    a: OutfitPiece,
    b: OutfitPiece,
    *,
    harmony_preference: str = "balanced",
) -> Tuple[float, float, List[str], List[str]]:
    """
    Evaluate colour coordination between two pieces using:
    - Curated colour harmony rules (monochrome, analogous, complementary, neutral_accent)
    - Hue-wheel triadic (100-140 deg) and complementary (155-180 deg) detection
    - Perceptual CIELAB / CIEDE2000 contrast & anti-washout check (avoids mistaking
      identical saturated colours for harmony!)
    - Warm/cool temperature harmony and accent-echo matching.
    Returns: (score_0_100, confidence_0_1, conflicts, strengths)
    """
    col_a = a.color or infer_color_from_text(a.title)
    col_b = b.color or infer_color_from_text(b.title)
    if not col_a or not col_b:
        return 66.0, 0.35, [], []

    fam_a = normalize_color_family(col_a)
    fam_b = normalize_color_family(col_b)
    lab_a = _resolve_piece_lab(a)
    lab_b = _resolve_piece_lab(b)
    de00 = delta_e_ciede2000(lab_a, lab_b) if (lab_a and lab_b) else None

    conflicts: List[str] = []
    strengths: List[str] = []
    score = 66.0

    # 1. Accent echo with secondary colors (high aesthetic coherence!)
    sec_a = {normalize_color_family(c) for c in a.secondary_colors}
    sec_b = {normalize_color_family(c) for c in b.secondary_colors}
    if fam_b in sec_a or fam_a in sec_b:
        score = 91.0
        strengths.append(f"Accent colour echo between {col_a} and {col_b}")

    # 2. Curated harmony lookup
    harm_names, rule = get_harmonious_colors(col_a, harmony_preference)
    harm_fams = {normalize_color_family(c) for c in harm_names}
    if col_b.lower() in [h.lower() for h in harm_names] or fam_b in harm_fams:
        score = max(score, 84.0)
        strengths.append(f"{col_b.title()} forms {rule.replace('_', ' ')} harmony with {col_a}")

    # 3. Neutral-chromatic balance vs chromatic-chromatic hue relationships
    is_metal_a = infer_metal_tone(a) is not None or any(m in col_a.lower() for m in ("gold", "silver", "bronze", "copper", "champagne"))
    is_metal_b = infer_metal_tone(b) is not None or any(m in col_b.lower() for m in ("gold", "silver", "bronze", "copper", "champagne"))

    if is_metal_a and is_metal_b:
        m_a, m_b = infer_metal_tone(a), infer_metal_tone(b)
        if m_a and m_b and m_a == m_b:
            score = max(score, 90.0)
            strengths.append(f"Coordinated {m_a} metallic accent tones")
        elif m_a and m_b and m_a != m_b:
            score = min(score, 55.0)
            conflicts.append(f"Mixed metallic tones ({m_a} vs {m_b}) between {a.category} and {b.category}")
    elif is_metal_a or is_metal_b:
        # Metallic acts as an elevated neutral accent
        score = max(score, 85.0)
    else:
        both_neutral = fam_a in NEUTRAL_FAMILIES and fam_b in NEUTRAL_FAMILIES
        one_neutral = (fam_a in NEUTRAL_FAMILIES) ^ (fam_b in NEUTRAL_FAMILIES)

        if one_neutral:
            score = max(score, 82.0)
            if de00 is not None and de00 >= 22.0:
                score = min(96.0, score + 6.0)
        elif both_neutral:
            if {fam_a, fam_b} == {"black", "navy"} and harmony_preference != "monochrome":
                score = 60.0
                conflicts.append("Near-dark black and navy pairing can look muddy without intentional texture contrast")
            elif de00 is not None and 12.0 <= de00 <= 75.0:
                score = max(score, 83.0)
                strengths.append(f"Refined neutral contrast ({col_a} + {col_b})")
        else:
            h_a = _FAMILY_HUE_DEG.get(fam_a)
            h_b = _FAMILY_HUE_DEG.get(fam_b)
            if h_a is not None and h_b is not None:
                dh = _hue_angle_diff(h_a, h_b)
                if fam_a == fam_b:
                    if harmony_preference == "monochrome":
                        if de00 is not None and 8.0 <= de00 <= 28.0:
                            score = max(score, 88.0)
                            strengths.append(f"Intentional tonal monochrome layering in {fam_a}")
                        else:
                            score = 72.0
                    else:
                        if de00 is not None and de00 < 10.0:
                            score = 54.0
                            conflicts.append(
                                f"Matchy-matchy saturated {fam_a} washout (colour similarity ≠ colour harmony)"
                            )
                elif 150.0 <= dh <= 180.0:
                    score = max(score, 87.0)
                    strengths.append(f"Complementary contrast ({col_a} + {col_b})")
                elif 100.0 <= dh <= 145.0:
                    score = max(score, 83.0)
                    strengths.append(f"Triadic colour balance ({col_a} + {col_b})")
                elif 20.0 <= dh <= 55.0:
                    score = max(score, 82.0)
                    strengths.append(f"Analogous colour flow ({col_a} + {col_b})")
                else:
                    text_ab = f"{a.full_text()} {b.full_text()}"
                    if "neon" in text_ab:
                        score = 42.0
                        conflicts.append(f"High-saturation neon clash between {col_a} and {col_b}")

    # 4. Warm vs cool temperature clash check for metallic/loud pairings
    if (fam_a in WARM_FAMILIES and fam_b in COOL_FAMILIES) or (fam_b in WARM_FAMILIES and fam_a in COOL_FAMILIES):
        # Note: complementary warm+cool (e.g., navy+tan, maroon+emerald, rust+teal) is GOOD when balanced;
        # only penalize if harsh neon or unharmonized bright clash
        if "neon" in a.full_text() or "neon" in b.full_text():
            score = min(score, 45.0)
            conflicts.append("Harsh warm-vs-cool neon temperature clash")

    conf = 0.90 if (a.color and b.color) else 0.72
    return max(20.0, min(98.0, score)), conf, conflicts, strengths


def evaluate_silhouette_compatibility(
    a: OutfitPiece,
    b: OutfitPiece,
) -> Tuple[float, float, List[str], List[str]]:
    """
    Evaluate silhouette, proportion, layering, and neckline-to-jewellery interactions.
    """
    cats = {a.category, b.category}
    vol_a = infer_volume(a)
    vol_b = infer_volume(b)
    conflicts: List[str] = []
    strengths: List[str] = []
    score = 74.0
    conf = 0.55

    # 1. Top / Ethnic / Outerwear <-> Bottom volume balance
    is_upper_lower = (
        bool(cats & {"tops", "outerwear", "ethnic"})
        and "bottoms" in cats
    )
    if is_upper_lower:
        if vol_a and vol_b:
            conf = 0.85
            if {vol_a, vol_b} == {"fitted", "voluminous"}:
                score = 90.0
                strengths.append("Balanced fitted-and-relaxed silhouette proportion")
            elif vol_a == "voluminous" and vol_b == "voluminous":
                # Exception: straight/fluid Indian kurta + palazzo works well; double oversized boxy Western clashes
                text_ab = f"{a.full_text()} {b.full_text()}"
                if ("kurta" in text_ab or "kurti" in text_ab) and "palazzo" in text_ab and "anarkali" not in text_ab:
                    score = 80.0
                    strengths.append("Fluid kurta-and-palazzo ethnic drape")
                elif "anarkali" in text_ab and ("palazzo" in text_ab or "sharara" in text_ab or "wide" in text_ab):
                    score = 50.0
                    conflicts.append("Heavy flared anarkali paired with wide voluminous bottoms overwhelms silhouette")
                else:
                    score = 52.0
                    conflicts.append("Double-voluminous top and bottom creates heavy, unbalanced silhouette")
            else:
                score = 80.0

    # 2. Neckline <-> Jewellery interaction
    if "jewellery" in cats and bool(cats & {"tops", "dresses", "ethnic", "outerwear"}):
        garment_p = b if a.category == "jewellery" else a
        jewel_p = a if a.category == "jewellery" else b
        g_txt = garment_p.full_text()
        j_txt = jewel_p.full_text()
        has_high_or_busy_neck = (
            any(tok in g_txt for tok in _HIGH_OR_BUSY_NECKLINE_TOKENS)
            or (bool(garment_p.embellishments) and any(k in g_txt for k in ("neck", "yoke", "embroidered")))
        )
        is_heavy_necklace = any(k in j_txt for k in ("necklace", "choker", "haar", "bib", "layered chain"))
        is_earring = any(k in j_txt for k in ("earring", "jhumka", "chandbali", "stud", "drop", "hoop"))

        if has_high_or_busy_neck:
            conf = 0.85
            if is_heavy_necklace:
                score = 44.0
                conflicts.append("Heavy necklace competes with high or embroidered neckline; prefer statement earrings")
            elif is_earring:
                score = 92.0
                strengths.append("Statement earrings frame the neckline without competing with bodice detailing")
        elif any(tok in g_txt for tok in _OPEN_NECKLINE_TOKENS) and is_heavy_necklace:
            conf = 0.80
            score = 88.0
            strengths.append("Necklace complements open neckline cleanly")

    # 3. Dress / Long Skirt / Ethnic <-> Footwear proportion
    if "footwear" in cats and bool(cats & {"dresses", "ethnic", "bottoms"}):
        shoe_p = a if a.category == "footwear" else b
        other_p = b if a.category == "footwear" else a
        s_txt = shoe_p.full_text()
        o_txt = other_p.full_text()
        if any(k in o_txt for k in ("gown", "lehenga", "saree", "maxi", "anarkali")):
            conf = 0.80
            if any(k in s_txt for k in ("chunky sneaker", "running shoe", "flip flop", "flip-flop", "hiking boot")):
                score = 35.0
                conflicts.append("Bulky/athletic footwear disrupts long formal or ethnic drape")
            elif any(k in s_txt for k in ("heel", "wedge", "jutti", "kolhapuri", "sandal", "mojari", "mule")):
                score = 88.0
                strengths.append("Footwear profile suits full-length drape cleanly")

    return max(20.0, min(98.0, score)), conf, conflicts, strengths


def evaluate_fabric_texture_compatibility(
    a: OutfitPiece,
    b: OutfitPiece,
    *,
    season_hint: Optional[str] = None,
) -> Tuple[float, float, List[str], List[str]]:
    """
    Evaluate fabric/texture harmony, seasonal suitability, and material conflicts,
    applying honest uncertainty dampening when fabric is visually inferred.
    """
    fab_a, unc_a = infer_fabric_family(a)
    fab_b, unc_b = infer_fabric_family(b)
    conflicts: List[str] = []
    strengths: List[str] = []

    if not fab_a or not fab_b:
        return 72.0, 0.40, conflicts, strengths

    pair = {fab_a, fab_b}
    score = 75.0
    conf = 0.62 if (unc_a or unc_b) else 0.85

    # Severe functional/visual fabric conflicts
    if "athletic_tech" in pair and bool(pair & {"rich_festive", "structured_tailored", "sheer_delicate"}):
        score = 36.0
        conflicts.append("Athletic/technical mesh conflicts with dressy or tailored fabrics")
    elif "knit_cozy" in pair and "sheer_delicate" in pair:
        # Heavy winter knit/fleece with delicate summer organza/net (unless intentional evening velvet/sheer)
        txt = f"{a.full_text()} {b.full_text()}"
        if "fleece" in txt or "chunky" in txt or "heavy wool" in txt:
            score = 46.0
            conflicts.append("Heavy winter knit/fleece clashes seasonally with delicate sheer fabric")
    elif "knit_cozy" in pair and "breathable_natural" in pair:
        txt = f"{a.full_text()} {b.full_text()}"
        if ("linen" in txt or "mulmul" in txt) and ("fleece" in txt or "heavy wool" in txt or "chunky" in txt):
            score = 45.0
            conflicts.append("Seasonal fabric clash: airy summer linen paired with heavy winter knit/wool")
    elif "denim" in pair and "rich_festive" in pair:
        txt = f"{a.full_text()} {b.full_text()}"
        if any(k in txt for k in ("bridal", "banarasi", "zardozi", "kanjeevaram", "saree", "lehenga")):
            score = 40.0
            conflicts.append("Casual denim conflicts with heavy bridal/ceremonial silk")
        else:
            score = 76.0  # Modern Indo-Western silk/denim fusion can work with lighter pieces
    # Elevated textural contrast bonuses
    elif pair == {"breathable_natural", "sheer_delicate"}:
        score = 90.0
        strengths.append("Airy sheer texture elevates matte cotton/chanderi base cleanly")
    elif pair == {"breathable_natural", "structured_tailored"}:
        score = 88.0
        strengths.append("Structured leather/tailored texture grounds natural cotton/linen")
    elif pair == {"rich_festive", "sheer_delicate"}:
        score = 92.0
        strengths.append("Delicate organza/chiffon softens rich festive silk or embroidery")
    elif pair == {"structured_tailored", "denim"}:
        score = 87.0
        strengths.append("Tailored structure elevates casual denim cleanly")

    # Seasonal hint check
    if season_hint:
        s_low = season_hint.lower()
        if any(k in s_low for k in ("summer", "hot", "warm", "humid")) and "knit_cozy" in pair:
            score = max(30.0, score - 18.0)
            conflicts.append("Heavy knit/winter material is uncomfortable for warm weather")
        elif any(k in s_low for k in ("winter", "cold")) and pair == {"sheer_delicate", "breathable_natural"}:
            score = max(45.0, score - 10.0)

    # Confidence-aware dampening toward 72.0 if fabric was only visually estimated
    if unc_a and unc_b:
        score = 0.70 * score + 0.30 * 72.0

    return max(20.0, min(98.0, score)), conf, conflicts, strengths


def evaluate_style_and_formality(
    a: OutfitPiece,
    b: OutfitPiece,
    *,
    desired_style: Optional[str] = None,
) -> Tuple[float, float, List[str], List[str]]:
    """
    Evaluate style consistency, formality alignment, and intentional Indo-Western fusion.
    """
    form_a, unc_a = infer_formality(a)
    form_b, unc_b = infer_formality(b)
    diff = abs(FORMALITY_LADDER[form_a] - FORMALITY_LADDER[form_b])

    conflicts: List[str] = []
    strengths: List[str] = []

    if diff <= 0.5:
        score = 90.0
        strengths.append(f"Coherent {form_a.replace('_', ' ')} formality level")
    elif diff <= 1.0:
        score = 82.0
    elif diff <= 2.0:
        score = 64.0
        conflicts.append(f"Noticeable formality gap ({form_a.replace('_', ' ')} vs {form_b.replace('_', ' ')})")
    else:
        score = 34.0
        conflicts.append(f"Severe formality clash ({form_a.replace('_', ' ')} vs {form_b.replace('_', ' ')})")

    # Intentional Indo-Western Fusion vs. Accidental Cultural Clash
    ctx_pair = {a.cultural_context, b.cultural_context}
    want_fusion = bool(desired_style and "fusion" in desired_style.lower())
    sub_a, sub_b = infer_indian_subrole(a), infer_indian_subrole(b)
    indian_ceremonial_acc = {"ethnic_bag", "ethnic_footwear", "ethnic_jewellery", "dupatta"}
    if ctx_pair == {"indian", "western"}:
        txt_ab = f"{a.full_text()} {b.full_text()}"
        is_good_fusion = (
            (
                "kurta" in (sub_a, sub_b)
                and bool({a.category, b.category} & {"bottoms", "outerwear", "footwear", "bags", "jewellery"})
            )
            or (
                want_fusion
                and not any(k in txt_ab for k in ("running", "gym", "flip flop", "track pant", "bridal"))
            )
        )
        if is_good_fusion:
            score = max(score, 85.0) if diff <= 1.5 else score
            strengths.append("Intentional Indo-Western fusion pairing")
        elif any(k in (sub_a, sub_b) for k in ("saree", "lehenga", "sherwani")) and (
            diff >= 2.0 or any(k in txt_ab for k in ("sneaker", "shirt", "crossbody", "sling bag", "backpack"))
        ):
            score = min(score, 36.0)
            conflicts.append("Western casual piece clashes with traditional Indian ceremonial silhouette")
        elif (sub_a in indian_ceremonial_acc or sub_b in indian_ceremonial_acc) and not want_fusion:
            # Traditional Indian potli / kundan / jutti / dupatta paired with Western office/evening wear
            other_p = b if sub_a in indian_ceremonial_acc else a
            if other_p.cultural_context == "western" and other_p.category in ("dresses", "outerwear", "tops", "bottoms"):
                score = min(score, 44.0)
                conflicts.append("Traditional Indian ethnic accessory clashes with Western silhouette")

    conf = 0.65 if (unc_a and unc_b) else 0.85
    return max(20.0, min(98.0, score)), conf, conflicts, strengths


def evaluate_indian_cultural_compatibility(
    a: OutfitPiece,
    b: OutfitPiece,
    *,
    desired_style: Optional[str] = None,
) -> Tuple[float, float, List[str], List[str]]:
    """
    Indian ethnic-specific pairing rules (saree, kurta, lehenga, sherwani, dupatta, jutti, potli).
    Avoids forcing Western rules onto Indian ethnic ensembles, and flags non-fusion Western+ethnic
    ceremonial mismatches cleanly.
    """
    sub_a = infer_indian_subrole(a)
    sub_b = infer_indian_subrole(b)
    if a.cultural_context != "indian" and b.cultural_context != "indian" and not (sub_a or sub_b):
        return 78.0, 0.60, [], []

    subs = {sub_a, sub_b}
    txt_ab = f"{a.full_text()} {b.full_text()}"
    want_fusion = bool(desired_style and "fusion" in desired_style.lower())
    conflicts: List[str] = []
    strengths: List[str] = []
    score = 78.0

    # Saree rules
    if "saree" in subs:
        if "dupatta" in subs:
            score = 22.0
            conflicts.append("A saree already has a pallu drape; adding a separate dupatta is culturally redundant")
        elif "blouse" in subs:
            score = 95.0
            strengths.append("Readymade saree blouse provides essential structural pairing")
        elif subs & {"ethnic_jewellery", "ethnic_bag", "ethnic_footwear"}:
            score = 92.0
            strengths.append("Traditional saree pairing preserves drape elegance")
        elif any(k in txt_ab for k in ("sneaker", "backpack", "flip flop", "sports shoe")):
            score = 28.0
            conflicts.append("Athletic footwear or backpack clashes with saree drape")
        elif not want_fusion and any(k in txt_ab for k in ("button-down", "formal shirt", "office wear", "sling bag", "crossbody")):
            score = 45.0
            conflicts.append("Casual Western piece detracts from traditional saree drape")

    # Kurta / Anarkali rules
    elif "kurta" in subs:
        if subs & {"dupatta", "ethnic_footwear", "ethnic_jewellery", "ethnic_bag"}:
            score = 92.0
            strengths.append("Cohesive Indian ethnic kurta ensemble")
        elif "outerwear" in {a.category, b.category}:
            if any(k in txt_ab for k in ("blazer", "nehru", "shrug", "jacket")):
                score = 86.0 if want_fusion else 80.0
                strengths.append("Structured layer creates a polished Indo-Western kurta silhouette")
        elif "bottoms" in {a.category, b.category}:
            if any(k in txt_ab for k in ("palazzo", "churidar", "salwar", "straight pant", "cigarette pant", "sharara", "dhoti")):
                score = 92.0
                strengths.append("Authentic ethnic bottom proportion for kurta")
            elif any(k in txt_ab for k in ("jean", "denim", "trouser")):
                score = 86.0 if want_fusion else 82.0
                strengths.append("Clean Indo-Western kurta-and-trouser/denim fusion")
            elif any(k in txt_ab for k in ("track", "gym short", "mini skirt")):
                score = 38.0
                conflicts.append("Incompatible bottom silhouette for kurta")

    # Lehenga rules
    elif "lehenga" in subs:
        if subs & {"blouse", "dupatta", "ethnic_jewellery", "ethnic_bag", "ethnic_footwear"}:
            score = 93.0
            strengths.append("Festive lehenga coordination")
        elif any(k in txt_ab for k in ("sneaker", "canvas tote", "backpack", "denim jacket")):
            score = 32.0
            conflicts.append("Casual everyday accessory undermines festive lehenga silhouette")

    # Sherwani / Nehru Jacket rules
    elif "sherwani" in subs:
        if any(k in txt_ab for k in ("mojari", "jutti", "churidar", "dhoti", "stole", "brooch", "kurta")):
            score = 92.0
            strengths.append("Classic menswear ethnic coordination")
        elif any(k in txt_ab for k in ("sneaker", "backpack", "flip flop", "shorts")):
            score = 30.0
            conflicts.append("Casual footwear/bag clashes with formal sherwani")

    # Non-Indian Western garment paired accidentally with Indian ceremonial accessory (e.g. Western satin dress + Wedding Potli)
    elif not want_fusion and (a.cultural_context == "western" or b.cultural_context == "western"):
        if subs & {"ethnic_bag", "ethnic_footwear", "ethnic_jewellery", "dupatta"}:
            score = 42.0
            conflicts.append("Ceremonial ethnic accessory clashes with non-fusion Western outfit")

    return max(20.0, min(98.0, score)), 0.88, conflicts, strengths


# ---------------------------------------------------------------------------
# Whole-Outfit Compatibility Graph Evaluation G = (V, E)
# ---------------------------------------------------------------------------

def evaluate_complete_outfit(
    *,
    outfit_id: str,
    pieces: Sequence[OutfitPiece],
    occasion: Optional[str] = None,
    desired_style: Optional[str] = None,
    harmony_preference: str = "balanced",
    season_hint: Optional[str] = None,
    time_of_day: Optional[str] = None,
    budget_max_inr: Optional[float] = None,
    comfort_constraints: Sequence[str] = (),
    excluded_colors: Sequence[str] = (),
    preferred_colors: Sequence[str] = (),
    profile: Optional[ExtendedPersonalProfile] = None,
    baseline_7dim_scores: Optional[Dict[str, float]] = None,
) -> CompleteOutfitEvaluation:
    """
    Evaluate a complete multi-piece outfit as a full compatibility graph G=(V, E),
    modeling pairwise edges PLUS non-linear whole-outfit interactions:
      1. Weakest-link bottleneck penalty (prevents 1 clashing piece from hiding behind high average)
      2. Pattern/embellishment overload guard across all pieces
      3. Hero-colour count & 60-30-10 proportion balance
      4. Metallic hardware continuity (gold/zari vs silver/oxidized)
      5. Accessory lift/drag diagnostic (measures whether accessories improve or weaken the core look)
    """
    if len(pieces) < 2:
        raise ValueError("Complete outfit evaluation requires at least 2 pieces.")

    # 0. Deterministic Hard Constraint Check (NEVER overridden by ML or soft bonuses)
    hard_ok = True
    hard_violations: List[str] = []
    total_price = 0.0
    priced_items = 0
    no_high_heels = any("no high heels" in c.lower() for c in comfort_constraints)
    excl_cols = {c.lower().strip() for c in excluded_colors if c}

    for p in pieces:
        txt = p.full_text()
        if p.in_stock is False:
            hard_ok = False
            hard_violations.append(f"Out of stock: {p.title}")
        if p.price is not None:
            total_price += float(p.price)
            priced_items += 1
        for ec in excl_cols:
            if re.search(rf"\b{re.escape(ec)}\b", txt):
                hard_ok = False
                hard_violations.append(f"Violates excluded colour '{ec}': {p.title}")
        if no_high_heels and p.category == "footwear":
            if any(k in txt for k in ("stiletto", "high heel", "pencil heel", "4 inch", "5 inch")):
                hard_ok = False
                hard_violations.append(f"Violates 'no high heels' constraint: {p.title}")

    if budget_max_inr is not None and priced_items > 0 and total_price > budget_max_inr:
        hard_ok = False
        hard_violations.append(f"Total outfit price ₹{int(total_price):,} exceeds ₹{int(budget_max_inr):,} budget")

    # 1. All-Pairs Edge Evaluation (base<->item AND item<->item!)
    edges: List[PairwiseEdgeScore] = []
    all_conflicts: List[str] = list(hard_violations)
    all_strengths: List[str] = []

    is_indian_outfit = any(
        p.cultural_context == "indian" or infer_indian_subrole(p) is not None
        for p in pieces
    )

    for pa, pb in itertools.combinations(pieces, 2):
        c_sc, c_cf, c_con, c_str = evaluate_color_coordination(pa, pb, harmony_preference=harmony_preference)
        s_sc, s_cf, s_con, s_str = evaluate_silhouette_compatibility(pa, pb)
        f_sc, f_cf, f_con, f_str = evaluate_fabric_texture_compatibility(pa, pb, season_hint=season_hint)
        st_sc, st_cf, st_con, st_str = evaluate_style_and_formality(pa, pb, desired_style=desired_style)
        cu_sc, cu_cf, cu_con, cu_str = evaluate_indian_cultural_compatibility(pa, pb, desired_style=desired_style)

        # Context-aware edge weights: Indian or cross-cultural outfits give explicit cultural weight
        if is_indian_outfit:
            edge_sc = 0.28 * c_sc + 0.16 * s_sc + 0.16 * f_sc + 0.22 * st_sc + 0.18 * cu_sc
        else:
            edge_sc = 0.32 * c_sc + 0.22 * s_sc + 0.20 * f_sc + 0.26 * st_sc

        # Direct edge penalty when a severe dimension-level conflict exists (e.g. neckline/metal/formality clash)
        e_conflicts = c_con + s_con + f_con + st_con + cu_con
        if e_conflicts:
            edge_sc = max(20.0, edge_sc - 8.0 * len(e_conflicts))

        # Optional Model 2 bounded visual compatibility signal (capped at 15% influence)
        vis_vals = [x for x in (pa.visual_embedding_score, pb.visual_embedding_score) if x is not None]
        if vis_vals:
            vis_avg = float(sum(vis_vals) / len(vis_vals))
            edge_sc = 0.85 * edge_sc + 0.15 * max(0.0, min(100.0, vis_avg))

        edge_conf = (c_cf + s_cf + f_cf + st_cf + cu_cf) / 5.0
        e_strengths = c_str + s_str + f_str + st_str + cu_str

        edges.append(
            PairwiseEdgeScore(
                piece_a_id=pa.piece_id,
                piece_b_id=pb.piece_id,
                pair_label=f"{pa.category}↔{pb.category}",
                color_score=c_sc,
                silhouette_score=s_sc,
                fabric_score=f_sc,
                style_formality_score=st_sc,
                cultural_score=cu_sc,
                edge_score=edge_sc,
                confidence=edge_conf,
                conflicts=e_conflicts,
                strengths=e_strengths,
            )
        )
        all_conflicts.extend(e_conflicts)
        all_strengths.extend(e_strengths)

    # 2. Non-Linear Whole-Outfit Graph Interactions (NOT a simple average!)
    edge_scores = [e.edge_score for e in edges]
    mean_edge = sum(edge_scores) / float(len(edge_scores))
    min_edge = min(edge_scores)

    # 2a. Weakest-link bottleneck penalty
    bottleneck_pen = 0.0
    if min_edge < 55.0:
        bottleneck_pen = (55.0 - min_edge) * 0.75
    elif min_edge < 65.0:
        bottleneck_pen = (65.0 - min_edge) * 0.35

    # 2b. Pattern overload check across ALL pieces + explicit 0..100 pattern coordination score
    loud_count = sum(1 for p in pieces if is_loud_pattern(p))
    pattern_adj = 0.0
    if loud_count == 0:
        pattern_coord_score = 84.0
    elif loud_count == 1:
        pattern_adj = +3.0
        pattern_coord_score = 92.0
        all_strengths.append("Single statement pattern/detail cleanly balanced by quiet companions")
    elif loud_count == 2:
        pattern_adj = -7.0
        pattern_coord_score = 62.0
        all_conflicts.append("Two competing busy patterns across outfit pieces may feel visually crowded")
    else:
        pattern_adj = -18.0
        pattern_coord_score = 35.0
        all_conflicts.append(f"Pattern overload: {loud_count} competing busy prints/embellishments across outfit")

    # 2c. Hero chromatic colour count (60-30-10 balance)
    chromatic_fams: Set[str] = set()
    neutral_count = 0
    for p in pieces:
        col = p.color or infer_color_from_text(p.title)
        if col:
            fam = normalize_color_family(col)
            if fam in NEUTRAL_FAMILIES:
                neutral_count += 1
            else:
                chromatic_fams.add(fam)

    color_balance_adj = 0.0
    if len(chromatic_fams) <= 2 and neutral_count >= 1:
        color_balance_adj = +3.5
        all_strengths.append("Balanced dominant-and-accent colour palette (grounded by neutral anchor)")
    elif len(chromatic_fams) >= 3:
        color_balance_adj = -10.0 - 4.0 * (len(chromatic_fams) - 3)
        all_conflicts.append(
            f"Too many competing chromatic hues ({', '.join(sorted(chromatic_fams))}); lacks clear 60-30-10 focal balance"
        )

    # 2d. Metallic hardware continuity (gold/zari vs silver/oxidized)
    metals = [m for m in (infer_metal_tone(p) for p in pieces) if m is not None]
    metal_adj = 0.0
    if len(metals) >= 2:
        unique_metals = set(metals)
        if len(unique_metals) == 1:
            metal_adj = +3.0
            all_strengths.append(f"Consistent {next(iter(unique_metals))} metallic accent continuity across pieces")
        else:
            metal_adj = -6.0
            all_conflicts.append("Mixed warm gold and cool silver hardware/accents across outfit pieces")

    # 2e. Accessory & footwear coordination check (measures whether footwear/bags/jewellery elevate or drag core garments)
    core_pieces = [p for p in pieces if p.category not in ("bags", "jewellery", "accessories")]
    acc_pieces = [p for p in pieces if p.category in ("bags", "jewellery", "accessories")]
    fw_acc_ids = {p.piece_id for p in pieces if p.category in ("footwear", "bags", "jewellery", "accessories", "dupatta")}
    fw_acc_edges = [e.edge_score for e in edges if e.piece_a_id in fw_acc_ids or e.piece_b_id in fw_acc_ids]
    footwear_accessory_score = round(
        max(20.0, min(98.0, (sum(fw_acc_edges) / len(fw_acc_edges)) + metal_adj)), 1
    ) if fw_acc_edges else round(mean_edge, 1)

    accessory_impact: Optional[float] = None
    if len(core_pieces) >= 2 and len(acc_pieces) >= 1:
        core_ids = {p.piece_id for p in core_pieces}
        core_edges = [e.edge_score for e in edges if e.piece_a_id in core_ids and e.piece_b_id in core_ids]
        acc_edges = [e.edge_score for e in edges if e.piece_a_id not in core_ids or e.piece_b_id not in core_ids]
        if core_edges and acc_edges:
            accessory_impact = (sum(acc_edges) / len(acc_edges)) - (sum(core_edges) / len(core_edges))
            if accessory_impact <= -12.0:
                all_conflicts.append("Selected accessory weakens overall outfit coherence")
            elif accessory_impact >= 4.0:
                all_strengths.append("Accessories elevate and unify the core garments")

    # 2f. Whole-outfit Indian structural drape guard (saree + redundant dupatta)
    indian_roles = {infer_indian_subrole(p) for p in pieces}
    structural_adj = 0.0
    if "saree" in indian_roles and "dupatta" in indian_roles:
        structural_adj = -12.0
        all_conflicts.append("A saree already has a pallu drape; adding a separate dupatta is culturally redundant")

    # Raw Outfit Compatibility Score (aesthetic & structural graph)
    raw_outfit_compat = (
        0.72 * mean_edge
        + 0.28 * min_edge
        - bottleneck_pen
        + pattern_adj
        + color_balance_adj
        + metal_adj
        + structural_adj
    )
    raw_outfit_compat = max(15.0, min(99.0, raw_outfit_compat))

    # 3. Separate Occasion & Context Suitability Score
    occ_score = 76.0
    occ_target_formality: Optional[float] = None
    if occasion:
        occ_low = occasion.lower()
        if any(k in occ_low for k in ("wedding", "bridal", "gala", "black tie", "reception")):
            occ_target_formality = 4.0
        elif any(k in occ_low for k in ("festive", "diwali", "cultural", "puja", "sangeet")):
            occ_target_formality = 3.5
        elif any(k in occ_low for k in ("office", "work", "interview", "formal", "corporate")):
            occ_target_formality = 3.5
        elif any(k in occ_low for k in ("party", "cocktail", "evening", "date")):
            occ_target_formality = 3.0
        elif any(k in occ_low for k in ("college", "brunch", "smart casual")):
            occ_target_formality = 2.0
        elif any(k in occ_low for k in ("casual", "weekend", "travel", "errand")):
            occ_target_formality = 1.0

        if occ_target_formality is not None:
            piece_forms = [FORMALITY_LADDER[infer_formality(p)[0]] for p in pieces]
            avg_dev = sum(abs(f - occ_target_formality) for f in piece_forms) / len(piece_forms)
            max_dev = max(abs(f - occ_target_formality) for f in piece_forms)
            occ_score = max(20.0, min(98.0, 94.0 - 14.0 * avg_dev - 8.0 * max(0.0, max_dev - 1.5)))
            if max_dev >= 2.5:
                all_conflicts.append(f"At least one piece is misaligned with {occasion} formality")
            elif avg_dev <= 0.7:
                all_strengths.append(f"Well-calibrated formality across pieces for {occasion}")

    if time_of_day:
        tod = time_of_day.lower()
        joined_txt = " ".join(p.full_text() for p in pieces)
        if "day" in tod and any(k in joined_txt for k in ("heavy sequin", "disco", "clubwear")):
            occ_score = max(25.0, occ_score - 12.0)
            all_conflicts.append("Heavy evening sequins feel overdressed for daytime context")
        elif "evening" in tod and any(k in joined_txt for k in ("metallic", "satin", "zari", "velvet", "clutch", "emerald", "navy", "maroon")):
            occ_score = min(98.0, occ_score + 4.0)

    # 4. Separate Personal Preference, Comfort & Budget Value Score
    pref_score = 74.0
    if preferred_colors:
        pref_set = {c.lower().strip() for c in preferred_colors if c}
        if any(any(pc in p.full_text() for pc in pref_set) for p in pieces):
            pref_score += 10.0
            all_strengths.append("Incorporates requested colour preference")
    if comfort_constraints:
        joined = " ".join(p.full_text() for p in pieces)
        if any(k in joined for k in ("flat", "jutti", "kolhapuri", "loafer", "sneaker", "cushioned", "cotton", "linen", "breathable")):
            pref_score += 8.0
    if budget_max_inr is not None and priced_items > 0:
        ratio = total_price / max(1.0, budget_max_inr)
        if ratio <= 0.85:
            pref_score += 10.0
        elif ratio <= 1.0:
            pref_score += 5.0
        else:
            pref_score = max(15.0, pref_score - 35.0)
    if profile and profile.has_any_profile:
        core_names = [
            (c.get("name") or "").lower()
            for c in profile.base.palette_core_colors
            if isinstance(c, dict) and c.get("name")
        ]
        if core_names and any(any(cn in p.full_text() for cn in core_names) for p in pieces):
            pref_score += 6.0
    pref_score = max(15.0, min(99.0, pref_score))

    # 5. Confidence-Aware Shrinkage when attributes are missing/uncertain
    attr_checks = 0
    attr_present = 0
    for p in pieces:
        for val in (p.color, p.fabric, p.silhouette, p.formality):
            attr_checks += 1
            if val:
                attr_present += 1
    completeness = attr_present / float(max(1, attr_checks))
    avg_edge_conf = sum(e.confidence for e in edges) / float(len(edges))
    confidence = round(0.5 * completeness + 0.5 * avg_edge_conf, 2)

    # Gentle shrinkage toward neutral (70) only when confidence is low (<0.55)
    if confidence < 0.55:
        alpha = max(0.55, confidence / 0.55)
        outfit_compat = alpha * raw_outfit_compat + (1.0 - alpha) * 70.0
    else:
        outfit_compat = raw_outfit_compat

    # Combine 3 separated pillars (Outfit Compatibility dominates — 55%!)
    overall = 0.55 * outfit_compat + 0.25 * occ_score + 0.20 * pref_score
    if not hard_ok:
        overall = min(overall, 25.0)

    dedup_conflicts = list(dict.fromkeys(all_conflicts))
    dedup_strengths = list(dict.fromkeys(all_strengths))

    # Concise user-facing explanation (zero internal chain-of-thought)
    if not hard_ok:
        explanation = f"Blocked by hard constraint: {hard_violations[0]}."
    elif dedup_conflicts and overall < 68.0:
        explanation = f"Key outfit conflict: {dedup_conflicts[0]}."
    elif dedup_strengths:
        explanation = ". ".join(s.rstrip(".") for s in dedup_strengths[:2]) + "."
    else:
        explanation = "Balanced multi-piece outfit combination."

    tip = (
        f"Resolve before wearing: {dedup_conflicts[0]}."
        if dedup_conflicts
        else (dedup_strengths[-1] + "." if dedup_strengths else "Keep accessories cohesive with the primary focal piece.")
    )

    return CompleteOutfitEvaluation(
        outfit_id=outfit_id,
        piece_ids=[p.piece_id for p in pieces],
        overall_score=round(overall, 2),
        outfit_compatibility_score=round(outfit_compat, 2),
        occasion_context_score=round(occ_score, 2),
        personal_preference_score=round(pref_score, 2),
        confidence_score=confidence,
        hard_constraints_passed=hard_ok,
        pairwise_edges=edges,
        graph_interactions={
            "mean_edge_score": round(mean_edge, 2),
            "min_edge_score": round(min_edge, 2),
            "bottleneck_penalty": round(bottleneck_pen, 2),
            "loud_pattern_count": loud_count,
            "pattern_adjustment": round(pattern_adj, 2),
            "pattern_coordination_score": round(pattern_coord_score, 1),
            "footwear_accessory_score": footwear_accessory_score,
            "chromatic_hue_families": sorted(chromatic_fams),
            "color_balance_adjustment": round(color_balance_adj, 2),
            "metals_detected": metals,
            "metal_continuity_adjustment": round(metal_adj, 2),
            "attribute_completeness": round(completeness, 2),
        },
        conflicts=dedup_conflicts,
        strengths=dedup_strengths,
        accessory_impact=round(accessory_impact, 2) if accessory_impact is not None else None,
        explanation=explanation,
        styling_tip=tip,
    )


# ---------------------------------------------------------------------------
# Diversity-Aware MMR Reranking (Prevents Repetitive Clone Lists)
# ---------------------------------------------------------------------------

def rerank_diverse_candidates(
    items: Sequence[Dict[str, Any]],
    *,
    score_key: str = "score",
    top_k: int = 6,
    lambda_relevance: float = 0.72,
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance (MMR) diversity reranker over already hard-constraint-filtered
    candidates. Penalizes repeating the exact same (color_family, retailer_id, subcategory/style)
    cluster so recommendations stay both high-scoring and stylistically diverse.
    """
    pool = [dict(it) for it in items]
    if len(pool) <= 1:
        return pool[:top_k]

    def _sig(it: Dict[str, Any]) -> Tuple[str, str, str, str]:
        return (
            normalize_color_family(str(it.get("color") or "")),
            str(it.get("retailer_id") or "").lower(),
            str(it.get("subcategory") or it.get("style") or "").lower(),
            str(it.get("brand") or "").lower(),
        )

    def _title_tokens(it: Dict[str, Any]) -> Set[str]:
        raw = str(it.get("title") or "").lower()
        return {tok for tok in re.findall(r"[a-z0-9]{3,}", raw) if tok not in {"women", "womens", "for", "with", "and", "the", "wear", "stylish"}}

    def _sim(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        sa, sb = _sig(a), _sig(b)
        meta_matches = sum(1 for x, y in zip(sa, sb) if x and x == y) / 4.0
        ta, tb = _title_tokens(a), _title_tokens(b)
        if ta and tb:
            jacc = len(ta & tb) / float(max(1, len(ta | tb)))
            return min(1.0, 0.55 * meta_matches + 0.45 * jacc)
        return meta_matches

    # Normalize relevance scores to [0, 1]
    scores = [float(it.get(score_key, 0.0)) for it in pool]
    s_min, s_max = min(scores), max(scores)
    span = max(1e-6, s_max - s_min)

    selected: List[Dict[str, Any]] = []
    remaining = list(range(len(pool)))

    while remaining and len(selected) < top_k:
        best_idx = remaining[0]
        best_mmr = -1e9
        for idx in remaining:
            rel = (scores[idx] - s_min) / span
            max_redundancy = max((_sim(pool[idx], s) for s in selected), default=0.0)
            mmr = lambda_relevance * rel - (1.0 - lambda_relevance) * max_redundancy
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        selected.append(pool[best_idx])
        remaining.remove(best_idx)

    return selected
