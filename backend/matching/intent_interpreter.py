"""
Phase 3 — Styling Intent Interpreter for Match My Outfit.

Converts natural-language styling requests into a validated `StylingSpecification`
using the central `AIModelManager` (Gemini primary -> Ollama fallback) combined with
deterministic guardrails for INR budgets, categories, negative constraints, conflict
resolution, and UI customisation overrides.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from backend.ai.base import AIRequest
from backend.ai.model_manager import AIModelManager, get_ai_manager
from backend.ai.ollama_service import _clean_and_parse_garment_json
from backend.matching.knowledge_base import retrieve_relevant_knowledge
from backend.matching.models import GarmentAnalysisResult, StylingSpecification
from backend.matching.prompts import (
    STYLING_INTENT_OUTPUT_SCHEMA,
    build_styling_intent_prompt,
)
from backend.shopping.retailers import (
    CANONICAL_RETAILER_IDS,
    QUERY_COLOR_WORDS,
    parse_shopping_query,
)

# Canonical target categories used across intent, retrieval, and compatibility
CANONICAL_MATCH_CATEGORIES = (
    "footwear",
    "dupatta",
    "scarf",
    "bottoms",
    "tops",
    "outerwear",
    "bags",
    "jewellery",
    "accessories",
    "dresses",
)

_CATEGORY_KEYWORDS: Dict[str, tuple[str, ...]] = {
    "footwear": ("shoe", "shoes", "footwear", "heel", "heels", "flat", "flats", "sandal", "sandals", "jutti", "juttis", "kolhapuri", "loafer", "loafers", "sneaker", "sneakers", "mule", "mules", "boot", "boots", "mojri", "mojari"),
    "dupatta": ("dupatta", "dupattas", "chunri", "chunni", "odhani"),
    "scarf": ("scarf", "scarves", "stole", "stoles", "shawl"),
    "bottoms": ("bottom", "bottoms", "trouser", "trousers", "pant", "pants", "jean", "jeans", "palazzo", "palazzos", "skirt", "skirts", "churidar", "salwar", "legging", "leggings", "sharara"),
    "tops": ("top", "tops", "shirt", "shirts", "blouse", "blouses", "kurta", "kurti", "tee", "t-shirt", "sweater", "camisole"),
    "outerwear": ("jacket", "blazer", "coat", "shrug", "cardigan", "cape", "outerwear"),
    "bags": ("bag", "bags", "clutch", "potli", "tote", "purse", "sling", "handbag"),
    "jewellery": ("jewellery", "jewelry", "earring", "earrings", "jhumka", "jhumkas", "necklace", "bangle", "bangles", "bracelet", "chandbali"),
    "accessories": ("accessory", "accessories", "belt", "sunglasses", "watch", "hairpin"),
    "dresses": ("dress", "dresses", "gown", "anarkali"),
}

_OCCASION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bcollege\s+cultural(?:\s+event)?\b", "College Cultural Event"),
    (r"\bcultural\s+event\b", "Cultural Event"),
    (r"\bwedding|sangeet|mehendi|haldi|reception\b", "Wedding / Festive"),
    (r"\bfestive|diwali|puja|eid|navratri|celebration\b", "Festive Celebration"),
    (r"\bcollege|campus|university\b", "College / Campus"),
    (r"\boffice|work|corporate|interview|meeting\b", "Work / Office"),
    (r"\bdate\s+night|dinner|cocktail|evening\b", "Evening / Cocktail"),
    (r"\bparty|club|birthday|night\s+out\b", "Party"),
    (r"\bcasual|weekend|brunch|everyday|daily\b", "Casual / Daytime"),
    (r"\bformal|gala|black\s+tie\b", "Formal"),
)

_STYLE_KEYWORDS: Dict[str, str] = {
    "elegant": "Elegant",
    "minimal": "Minimalist",
    "minimalist": "Minimalist",
    "chic": "Chic",
    "classic": "Classic",
    "traditional": "Traditional",
    "ethnic": "Traditional Ethnic",
    "boho": "Bohemian",
    "bohemian": "Bohemian",
    "modern": "Modern",
    "indo-western": "Indo-Western Fusion",
    "fusion": "Indo-Western Fusion",
    "streetwear": "Streetwear",
    "glam": "Glamorous",
    "festive": "Festive",
    "casual": "Casual",
}


def normalize_match_category(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    low = raw.strip().lower()
    if low in CANONICAL_MATCH_CATEGORIES:
        return low
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in kws):
            return cat
    return None


def infer_complete_outfit_categories(garment: Optional[GarmentAnalysisResult]) -> List[str]:
    """Infer complementary categories when user requests 'complete outfit' or generic styling."""
    if not garment:
        return ["footwear", "bags", "jewellery"]

    cat = garment.main_category.lower()
    sub = (garment.subcategory or garment.title or "").lower()
    is_indian = garment.cultural_context == "indian" or any(
        k in sub for k in ("kurta", "kurti", "anarkali", "lehenga", "saree")
    )

    if "saree" in sub or "sari" in sub:
        # Sarees already have a pallu drape — never recommend a redundant dupatta; pair with blouse, footwear, potli & jewellery
        return ["tops", "footwear", "bags", "jewellery"]
    if "lehenga" in sub or "ghagra" in sub:
        return ["footwear", "bags", "jewellery"]
    if is_indian and cat in ("ethnic", "tops", "dresses"):
        return ["bottoms", "dupatta", "footwear", "jewellery"]
    if cat == "dresses":
        return ["outerwear", "footwear", "bags"]
    if cat in ("tops", "outerwear"):
        return ["bottoms", "footwear", "bags"]
    if cat == "bottoms":
        return ["tops", "footwear", "bags"]
    if cat == "footwear":
        return ["bags", "accessories"]
    return ["footwear", "accessories"]


def _deterministic_extract_intent(
    user_request: str,
    garment: Optional[GarmentAnalysisResult],
) -> Dict[str, Any]:
    """Extract deterministic baseline intent signals so budgets, categories & exclusions never fail."""
    text = (user_request or "").strip()
    lower = text.lower()

    # 1. Budget via existing shopping query parser
    parsed_shop = parse_shopping_query(raw_query=text)
    budget_min = parsed_shop.get("extracted_min_price")
    budget_max = parsed_shop.get("extracted_max_price")
    budget_scope = (
        "total_outfit"
        if re.search(r"\b(everything|total|overall|all\s+together|whole\s+outfit)\b", lower)
        else "per_item"
    )

    # 2. Target categories
    categories: List[str] = []
    # Check avoided terms first so "avoid high heels" doesn't add footwear unless shoes were also requested
    cleaned_for_cats = re.sub(
        r"\b(?:avoid|no|without|not|skip|don'?t\s+want)\s+(?:high\s+)?[a-z\s]{2,25}?(?:[,.]|and\b|$)",
        " ",
        lower,
    )
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", cleaned_for_cats) for kw in kws):
            if cat not in categories:
                categories.append(cat)

    # If user mentions "complete outfit", "full look", "style this", infer complementary pieces
    is_complete = bool(
        re.search(r"\b(complete\s+outfit|full\s+outfit|full\s+look|build\s+a\s+look|style\s+this|match\s+this)\b", lower)
    )
    if is_complete and not categories:
        categories = infer_complete_outfit_categories(garment)

    # 3. Occasion
    occasion: Optional[str] = None
    for pat, label in _OCCASION_PATTERNS:
        if re.search(pat, lower):
            occasion = label
            break

    # 4. Style
    style: Optional[str] = None
    for kw, label in _STYLE_KEYWORDS.items():
        if re.search(rf"\b{re.escape(kw)}\b", lower):
            style = label
            break

    # 5. Color harmony preference
    harmony = "balanced"
    if re.search(r"\b(contrast|contrasting|pop\s+of\s+color|bold\s+contrast)\b", lower):
        harmony = "contrast"
    elif re.search(r"\b(monochrome|tonal|same\s+color|matching\s+shade)\b", lower):
        harmony = "monochrome"
    elif re.search(r"\b(complementary)\b", lower):
        harmony = "complementary"
    elif re.search(r"\b(analogous|warm\s+tones)\b", lower):
        harmony = "analogous"
    elif re.search(r"\b(neutral|subtle|understated|minimal)\b", lower):
        harmony = "neutral_accent"

    # 6. Comfort constraints & exclusions
    comfort_constraints: List[str] = []
    excluded_styles: List[str] = []
    excluded_colors: List[str] = []

    if re.search(r"\b(avoid|no|without|not)\s+(high\s+)?heels?\b", lower):
        comfort_constraints.append("no high heels")
        excluded_styles.append("high heels")
    if re.search(r"\b(flat|flats|comfortable|comfort|walking|all[\s-]day)\b", lower):
        comfort_constraints.append("all-day comfort")
    if re.search(r"\b(breathable|lightweight|summer[\s-]friendly|cotton)\b", lower):
        comfort_constraints.append("breathable lightweight")

    # Excluded colors: "avoid black", "no red", "not pink"
    for color_word in QUERY_COLOR_WORDS:
        if re.search(rf"\b(?:avoid|no|not|without|dislike)\s+{re.escape(color_word)}\b", lower):
            if color_word not in excluded_colors:
                excluded_colors.append(color_word)

    # Preferred colors (excluding any in excluded_colors)
    color_prefs: List[str] = []
    for color_word in QUERY_COLOR_WORDS:
        if color_word in excluded_colors:
            continue
        if re.search(rf"\b{re.escape(color_word)}\b", cleaned_for_cats):
            # Avoid picking the base garment's own color if user just repeated "for my beige kurta"
            if garment and color_word.lower() == garment.primary_color.lower():
                if not re.search(rf"\b{re.escape(color_word)}\s+(?:shoes|dupatta|scarf|bag|top|bottom|earrings)\b", lower):
                    continue
            if color_word not in color_prefs:
                color_prefs.append(color_word)

    # Explicit retailers
    retailers: List[str] = []
    retailer_mentions = {
        "amazon_in": ("amazon", "amazon india"),
        "westside": ("westside",),
        "meesho": ("meesho",),
        "max_fashion": ("max fashion", "maxfashion"),
        "savana": ("savana",),
    }
    for rid, aliases in retailer_mentions.items():
        if any(a in lower for a in aliases):
            retailers.append(rid)

    return {
        "required_categories": categories,
        "occasion": occasion,
        "style": style,
        "color_preferences": color_prefs,
        "color_harmony_preference": harmony,
        "budget_min_inr": budget_min,
        "budget_max_inr": budget_max,
        "budget_scope": budget_scope,
        "comfort_constraints": comfort_constraints,
        "excluded_colors": excluded_colors,
        "excluded_styles": excluded_styles,
        "preferred_retailers": retailers,
    }


def _reconcile_conflicts(spec: StylingSpecification) -> StylingSpecification:
    """Detect and cleanly resolve conflicting preferences with transparent notes."""
    conflicts: List[str] = list(spec.conflict_notes)

    # 1. Min budget > max budget
    if (
        spec.budget_min_inr is not None
        and spec.budget_max_inr is not None
        and spec.budget_min_inr > spec.budget_max_inr
    ):
        conflicts.append(
            f"Minimum budget (₹{int(spec.budget_min_inr)}) exceeded maximum (₹{int(spec.budget_max_inr)}); "
            "adjusted range automatically."
        )
        spec.budget_min_inr, spec.budget_max_inr = spec.budget_max_inr, spec.budget_min_inr

    # 2. Color both preferred and excluded -> explicit exclusion wins
    excl_lower = {c.lower() for c in spec.excluded_colors}
    kept_prefs = []
    for c in spec.color_preferences:
        if c.lower() in excl_lower:
            conflicts.append(
                f"Colour '{c}' was both requested and excluded; honouring your exclusion."
            )
        else:
            kept_prefs.append(c)
    spec.color_preferences = kept_prefs

    # 3. Minimalist + flashy/glitter conflict
    style_low = (spec.style or "").lower()
    if "minimal" in style_low and any("heavy" in s.lower() or "flashy" in s.lower() for s in spec.personalization_notes):
        conflicts.append("Balanced minimal preference with understated festive accents.")

    # 4. Comfort constraint vs high heels
    if any("no high heels" in c.lower() for c in spec.comfort_constraints):
        if "high heels" not in [s.lower() for s in spec.excluded_styles]:
            spec.excluded_styles.append("high heels")

    spec.conflict_notes = conflicts
    return spec


def apply_customizations(
    spec: StylingSpecification,
    customizations: Optional[Dict[str, Any]],
) -> StylingSpecification:
    """Apply explicit frontend customisation overrides without restarting garment analysis."""
    if not customizations or not isinstance(customizations, dict):
        return _reconcile_conflicts(spec)

    if customizations.get("required_categories"):
        norm_cats = [
            c
            for raw in customizations["required_categories"]
            if (c := normalize_match_category(str(raw))) is not None
        ]
        if norm_cats:
            spec.required_categories = list(dict.fromkeys(norm_cats))
            spec.needs_clarification = False
            spec.clarification_question = None

    if customizations.get("occasion") is not None and str(customizations["occasion"]).strip():
        spec.occasion = str(customizations["occasion"]).strip()

    if customizations.get("style") is not None and str(customizations["style"]).strip():
        spec.style = str(customizations["style"]).strip()

    if customizations.get("color_preferences") is not None:
        spec.color_preferences = [
            str(c).strip() for c in customizations["color_preferences"] if str(c).strip()
        ]

    if customizations.get("color_harmony_preference"):
        spec.color_harmony_preference = str(customizations["color_harmony_preference"]).strip().lower()

    if "budget_min_inr" in customizations:
        val = customizations["budget_min_inr"]
        spec.budget_min_inr = float(val) if val not in (None, "") else None

    if "budget_max_inr" in customizations:
        val = customizations["budget_max_inr"]
        spec.budget_max_inr = float(val) if val not in (None, "") else None

    if customizations.get("comfort_constraints") is not None:
        spec.comfort_constraints = [
            str(c).strip() for c in customizations["comfort_constraints"] if str(c).strip()
        ]

    if customizations.get("excluded_colors") is not None:
        spec.excluded_colors = [
            str(c).strip() for c in customizations["excluded_colors"] if str(c).strip()
        ]

    if customizations.get("excluded_styles") is not None:
        spec.excluded_styles = [
            str(c).strip() for c in customizations["excluded_styles"] if str(c).strip()
        ]

    if customizations.get("preferred_retailers") is not None:
        spec.preferred_retailers = [
            str(r).strip().lower()
            for r in customizations["preferred_retailers"]
            if str(r).strip().lower() in CANONICAL_RETAILER_IDS
        ]

    return _reconcile_conflicts(spec)


def interpret_styling_intent(
    *,
    user_request: str,
    garment: Optional[GarmentAnalysisResult] = None,
    customizations: Optional[Dict[str, Any]] = None,
    use_ai: bool = True,
    manager: Optional[AIModelManager] = None,
) -> StylingSpecification:
    """
    Parse natural-language styling intent into a validated `StylingSpecification`.
    Uses Gemini primary -> Ollama fallback via `AIModelManager`, merged with deterministic
    guardrails and explicit customisation overrides.
    """
    clean_req = (user_request or "").strip()
    det = _deterministic_extract_intent(clean_req, garment)

    # Handle completely empty request with no customizations
    if not clean_req and not (customizations and customizations.get("required_categories")):
        inferred = infer_complete_outfit_categories(garment) if garment else []
        if not garment:
            return StylingSpecification(
                raw_request="",
                required_categories=[],
                needs_clarification=True,
                clarification_question=(
                    "What would you like to match with your garment (for example: shoes, dupatta, bag, or a complete outfit) and for what occasion?"
                ),
                provider="deterministic",
            )
        spec = StylingSpecification(
            raw_request="",
            required_categories=inferred,
            occasion=(garment.suitable_occasions[0] if garment.suitable_occasions else "Smart Casual"),
            style=garment.style,
            color_harmony_preference="balanced",
            provider="deterministic",
        )
        return apply_customizations(spec, customizations)

    ai_parsed: Optional[Dict[str, Any]] = None
    ai_provider = "deterministic"
    ai_model = ""
    ai_fallback_used = False

    if use_ai and clean_req:
        mgr = manager or get_ai_manager()
        garment_summary = (
            {
                "title": garment.title,
                "main_category": garment.main_category,
                "subcategory": garment.subcategory,
                "primary_color": garment.primary_color,
                "style": garment.style,
                "formality": garment.formality,
                "cultural_context": garment.cultural_context,
                "embellishments": garment.embellishments,
            }
            if garment
            else {"note": "No garment analyzed yet"}
        )
        _, kb_snippet = retrieve_relevant_knowledge(
            garment_category=garment.main_category if garment else None,
            cultural_context=garment.cultural_context if garment else None,
            target_categories=det["required_categories"],
            occasion=det["occasion"],
            max_chunks=3,
        )
        sys_prompt, usr_prompt = build_styling_intent_prompt(
            user_request=clean_req,
            garment_summary=garment_summary,
            knowledge_snippet=kb_snippet,
        )
        resp = mgr.generate(
            AIRequest(
                feature="match_intent_interpretation",
                prompt=usr_prompt,
                system_instruction=sys_prompt,
                response_mime_type="application/json",
                response_schema=STYLING_INTENT_OUTPUT_SCHEMA,
                temperature=0.15,
                max_output_tokens=450,
            )
        )
        if resp.ok:
            ai_provider = resp.provider
            ai_model = resp.model
            ai_fallback_used = resp.fallback_used
            if isinstance(resp.parsed_json, dict):
                ai_parsed = resp.parsed_json
            else:
                cand, _ = _clean_and_parse_garment_json(resp.content)
                if isinstance(cand, dict):
                    ai_parsed = cand

    # Merge AI output + deterministic guardrails (deterministic ensures no missed budgets/exclusions)
    ai = ai_parsed or {}

    raw_cats = ai.get("required_categories") if isinstance(ai.get("required_categories"), list) else []
    merged_cats: List[str] = []
    for c in [*raw_cats, *det["required_categories"]]:
        norm = normalize_match_category(str(c))
        if norm and norm not in merged_cats:
            merged_cats.append(norm)

    if not merged_cats and garment:
        merged_cats = infer_complete_outfit_categories(garment)

    # Budgets: deterministic INR extraction is high precision; fall back to AI if deterministic found None
    budget_min = det["budget_min_inr"] if det["budget_min_inr"] is not None else ai.get("budget_min_inr")
    budget_max = det["budget_max_inr"] if det["budget_max_inr"] is not None else ai.get("budget_max_inr")
    try:
        budget_min = float(budget_min) if budget_min is not None else None
    except (TypeError, ValueError):
        budget_min = None
    try:
        budget_max = float(budget_max) if budget_max is not None else None
    except (TypeError, ValueError):
        budget_max = None

    budget_scope = ai.get("budget_scope") if ai.get("budget_scope") in ("per_item", "total_outfit") else det["budget_scope"]

    def _merge_str_lists(a: Any, b: List[str]) -> List[str]:
        out: List[str] = []
        for item in (*(a if isinstance(a, list) else []), *b):
            s = str(item or "").strip()
            if s and s.lower() not in {x.lower() for x in out}:
                out.append(s)
        return out

    retailers_merged = [
        r.lower()
        for r in _merge_str_lists(ai.get("preferred_retailers"), det["preferred_retailers"])
        if r.lower() in CANONICAL_RETAILER_IDS
    ]

    valid_harmonies = {"monochrome", "analogous", "complementary", "contrast", "neutral_accent", "balanced"}
    harmony = ai.get("color_harmony_preference")
    if harmony not in valid_harmonies:
        harmony = det["color_harmony_preference"]
    elif det["color_harmony_preference"] != "balanced" and harmony == "balanced":
        harmony = det["color_harmony_preference"]

    needs_clar = bool(ai.get("needs_clarification", False)) and not merged_cats
    clar_q = str(ai.get("clarification_question")).strip() if needs_clar and ai.get("clarification_question") else None

    spec = StylingSpecification(
        raw_request=clean_req,
        required_categories=merged_cats,
        occasion=str(ai.get("occasion")).strip() if ai.get("occasion") else det["occasion"],
        style=str(ai.get("style")).strip() if ai.get("style") else det["style"],
        color_preferences=_merge_str_lists(ai.get("color_preferences"), det["color_preferences"]),
        color_harmony_preference=harmony,
        budget_min_inr=budget_min,
        budget_max_inr=budget_max,
        budget_scope=budget_scope,
        comfort_constraints=_merge_str_lists(ai.get("comfort_constraints"), det["comfort_constraints"]),
        excluded_colors=_merge_str_lists(ai.get("excluded_colors"), det["excluded_colors"]),
        excluded_styles=_merge_str_lists(ai.get("excluded_styles"), det["excluded_styles"]),
        preferred_retailers=retailers_merged,
        personalization_notes=_merge_str_lists(ai.get("personalization_notes"), []),
        needs_clarification=needs_clar,
        clarification_question=clar_q,
        provider=ai_provider,
        model=ai_model,
        fallback_used=ai_fallback_used,
    )
    return apply_customizations(spec, customizations)
