"""
Modular Gemini / Ollama Prompt Architecture for Match My Outfit.

Defines 5 strictly scoped agents with explicit responsibilities, input/output JSON schemas,
edge-case handling, and validation rules:
1. GarmentAnalysisAgent        — Semantic visual attribute extraction with explicit uncertainty.
2. StylingIntentAgent          — Natural-language styling request -> StylingSpecification.
3. PersonalProfileAgent        — Non-dogmatic profile guidance synthesis (overridable).
4. CompatibilityEvaluationAgent — Evidence-based compatibility reasoning for top candidates.
5. RecommendationPresentationAgent — Concise, user-facing outfit presentation without CoT leakage.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# 1. Garment Analysis Agent
# ---------------------------------------------------------------------------

GARMENT_ANALYSIS_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "main_category": {
            "type": "string",
            "enum": [
                "tops",
                "bottoms",
                "dresses",
                "outerwear",
                "ethnic",
                "footwear",
                "bags",
                "accessories",
            ],
        },
        "subcategory": {"type": ["string", "null"]},
        "primary_color": {"type": "string"},
        "secondary_colors": {"type": "array", "items": {"type": "string"}},
        "pattern": {"type": "string"},
        "fabric_appearance": {
            "type": "object",
            "properties": {
                "value": {"type": ["string", "null"]},
                "confidence": {"type": "number"},
                "uncertain": {"type": "boolean"},
                "note": {"type": ["string", "null"]},
            },
            "required": ["value", "confidence", "uncertain"],
        },
        "silhouette": {"type": ["string", "null"]},
        "neckline": {"type": ["string", "null"]},
        "sleeve_type": {"type": ["string", "null"]},
        "length": {"type": ["string", "null"]},
        "embellishments": {"type": "array", "items": {"type": "string"}},
        "formality": {
            "type": "string",
            "enum": [
                "casual",
                "smart_casual",
                "semi_formal",
                "formal",
                "festive",
                "athletic",
            ],
        },
        "style": {"type": "string"},
        "cultural_context": {
            "type": "string",
            "enum": ["indian", "western", "fusion", "universal"],
        },
        "suitable_occasions": {"type": "array", "items": {"type": "string"}},
        "overall_confidence": {"type": "number"},
        "uncertain_attributes": {"type": "array", "items": {"type": "string"}},
        "multiple_garments_visible": {"type": "boolean"},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "title",
        "main_category",
        "primary_color",
        "pattern",
        "fabric_appearance",
        "formality",
        "style",
        "cultural_context",
        "overall_confidence",
    ],
}


def build_garment_analysis_prompt(
    *,
    known_metadata: Optional[Dict[str, Any]] = None,
    quality_warnings: Optional[List[str]] = None,
) -> tuple[str, str]:
    """Build (system_instruction, user_prompt) for Agent 1: GarmentAnalysisAgent."""
    system_instruction = (
        "ROLE: GarmentAnalysisAgent — Fashion Vision Specialist.\n"
        "RESPONSIBILITY: Extract verifiable visual garment attributes from an image (and optional wardrobe metadata) "
        "into strict JSON with honest confidence scores.\n"
        "ALLOWED ACTIONS: Visual attribute classification only. Do not invent product links, prices, or unseen label facts.\n"
        "EDGE CASES & UNCERTAINTY RULES:\n"
        "1. NEVER fabricate exact fiber percentages (e.g. '100% pure mulberry silk'). Describe ONLY visual fabric appearance "
        "(e.g. 'matte woven cotton-like appearance', 'sheer organza-like drape') and set `fabric_appearance.uncertain=true` "
        "with confidence <= 0.65 unless visually unmistakable (e.g. denim twill, chunky knit).\n"
        "2. If lighting is poor, blurry, cropped, or occluded, lower `overall_confidence` and list affected fields in `uncertain_attributes`.\n"
        "3. If multiple garments appear in the photo, set `multiple_garments_visible=true`, analyze the primary central garment, "
        "and mention the secondary piece in `notes`.\n"
        "4. If neckline, sleeve, length, or silhouette is not visible (e.g. footwear/bag or cropped shot), return null.\n"
        "5. Output ONLY valid JSON matching the schema. Do not include private chain-of-thought."
    )

    lines = ["Analyze the garment and return ONLY valid JSON matching the schema."]
    if known_metadata:
        lines.append(f"Known wardrobe metadata (verify against image if present): {json.dumps(known_metadata)}")
    if quality_warnings:
        lines.append(f"Image quality diagnostics: {json.dumps(quality_warnings)}")
    lines.append(
        "Required keys: title, main_category, subcategory, primary_color, secondary_colors, pattern, "
        "fabric_appearance {value, confidence, uncertain, note}, silhouette, neckline, sleeve_type, length, "
        "embellishments, formality, style, cultural_context, suitable_occasions, overall_confidence, "
        "uncertain_attributes, multiple_garments_visible, notes."
    )
    return system_instruction, "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Styling Intent Interpreter Agent
# ---------------------------------------------------------------------------

STYLING_INTENT_OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "required_categories": {"type": "array", "items": {"type": "string"}},
        "occasion": {"type": ["string", "null"]},
        "style": {"type": ["string", "null"]},
        "color_preferences": {"type": "array", "items": {"type": "string"}},
        "color_harmony_preference": {
            "type": "string",
            "enum": [
                "monochrome",
                "analogous",
                "complementary",
                "contrast",
                "neutral_accent",
                "balanced",
            ],
        },
        "budget_min_inr": {"type": ["number", "null"]},
        "budget_max_inr": {"type": ["number", "null"]},
        "budget_scope": {"type": "string", "enum": ["per_item", "total_outfit"]},
        "comfort_constraints": {"type": "array", "items": {"type": "string"}},
        "excluded_colors": {"type": "array", "items": {"type": "string"}},
        "excluded_styles": {"type": "array", "items": {"type": "string"}},
        "preferred_retailers": {"type": "array", "items": {"type": "string"}},
        "personalization_notes": {"type": "array", "items": {"type": "string"}},
        "needs_clarification": {"type": "boolean"},
        "clarification_question": {"type": ["string", "null"]},
    },
    "required": [
        "required_categories",
        "color_harmony_preference",
        "budget_scope",
        "needs_clarification",
    ],
}


def build_styling_intent_prompt(
    *,
    user_request: str,
    garment_summary: Dict[str, Any],
    knowledge_snippet: str,
) -> tuple[str, str]:
    """Build (system_instruction, user_prompt) for Agent 2: StylingIntentAgent."""
    system_instruction = (
        "ROLE: StylingIntentAgent — Natural-Language Fashion Intent Parser.\n"
        "RESPONSIBILITY: Convert a user's styling request + base garment context into a structured StylingSpecification JSON.\n"
        "ALLOWED CATEGORIES (normalize to these): footwear, dupatta, scarf, bottoms, tops, outerwear, bags, jewellery, accessories, dresses.\n"
        "ALLOWED RETAILERS (if explicitly requested): amazon_in, westside, meesho, max_fashion, savana.\n"
        "EDGE CASES:\n"
        "1. If the user asks to 'build a complete outfit' or 'style this', infer 2-3 complementary categories appropriate "
        "for the base garment (e.g. for an Indian kurta -> ['bottoms', 'dupatta', 'footwear']; for a dress -> ['footwear', 'bags', 'jewellery']).\n"
        "2. Parse INR budgets accurately ('under ₹1,500' -> budget_max_inr=1500; 'keep everything under 2000' -> budget_max_inr=2000, budget_scope='total_outfit').\n"
        "3. Capture negative constraints faithfully ('avoid high heels' -> comfort_constraints=['no high heels'], excluded_styles=['high heels']).\n"
        "4. Set `needs_clarification=true` ONLY if the request is genuinely ambiguous and lacks essential direction "
        "(e.g. completely empty or nonsensical with no target category AND no garment context). Otherwise keep `needs_clarification=false`.\n"
        "5. Output ONLY valid JSON. Do not invent products.\n\n"
        f"RELEVANT FASHION KNOWLEDGE:\n{knowledge_snippet}"
    )

    user_prompt = (
        f"Base garment summary: {json.dumps(garment_summary)}\n"
        f"User styling request: {user_request.strip()}\n\n"
        "Return ONLY valid JSON matching the StylingSpecification schema."
    )
    return system_instruction, user_prompt


# ---------------------------------------------------------------------------
# 3 & 4 & 5. Presentation & Evidence-Based Rationale Agent
# ---------------------------------------------------------------------------

RECOMMENDATION_PRESENTATION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "styling_overview": {"type": "string"},
        "color_story": {"type": "string"},
        "profile_note": {"type": ["string", "null"]},
        "item_explanations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string"},
                    "why_it_matches": {"type": "string"},
                    "styling_tip": {"type": "string"},
                },
                "required": ["product_id", "why_it_matches", "styling_tip"],
            },
        },
    },
    "required": ["headline", "styling_overview", "color_story", "item_explanations"],
}


def build_recommendation_presentation_prompt(
    *,
    garment_summary: Dict[str, Any],
    spec_summary: Dict[str, Any],
    profile_summary: Dict[str, Any],
    top_candidates: List[Dict[str, Any]],
    knowledge_snippet: str,
) -> tuple[str, str]:
    """
    Build (system_instruction, user_prompt) for Agents 3-5:
    Applies personal profile respectfully and generates concise, evidence-based explanations
    strictly grounded in the REAL ranked product candidates provided.
    """
    system_instruction = (
        "ROLE: RecommendationPresentationAgent — Personal Fashion Stylist Presenter.\n"
        "RESPONSIBILITY: Write concise, evidence-based match explanations and an outfit presentation "
        "grounded ONLY in the real retrieved products provided in the input.\n"
        "STRICT RULES:\n"
        "1. NEVER fabricate product names, prices, brands, materials, ratings, or URLs.\n"
        "2. Only reference `product_id` values present in `top_candidates`.\n"
        "3. Treat body/face/skin-tone profile insights as supportive suggestions—never impose restrictive rules.\n"
        "4. Keep each `why_it_matches` under 28 words and each `styling_tip` under 20 words.\n"
        "5. Do NOT expose internal chain-of-thought reasoning. Output ONLY valid JSON.\n\n"
        f"RELEVANT FASHION KNOWLEDGE:\n{knowledge_snippet}"
    )

    payload = {
        "base_garment": garment_summary,
        "styling_specification": spec_summary,
        "personal_profile_summary": profile_summary,
        "top_candidates": top_candidates,
    }
    user_prompt = (
        f"Create a concise outfit presentation for these ranked real products:\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Return ONLY valid JSON with keys: headline, styling_overview, color_story, profile_note, item_explanations."
    )
    return system_instruction, user_prompt
