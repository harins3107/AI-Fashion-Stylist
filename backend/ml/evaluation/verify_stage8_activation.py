"""
Stage 8 Controlled Activation Verification — Outfit Intelligence v2 Active by Default.

Verifies (without activating Model 1, Model 2, projection head, or Model 3):
1. Default flag state: `ML_OUTFIT_INTELLIGENCE_V2_ENABLED=true`, all other ML flags False.
2. Automatic fallback to `baseline_7dim_v1` on runtime exception AND instant env-var rollback.
3. Indian ethnic (kurta, saree, lehenga), Western (office formal, casual), and Indo-Western fusion.
4. Colour, silhouette, fabric, occasion, footwear, and accessory compatibility & conflict detection.
5. Hard constraint enforcement: budget, availability, required category, excluded colours, comfort.
6. Actual CPU, RAM, and latency measurements (avg, p50, p95, min, max) over repeated runs.

Outputs raw JSON telemetry to:
  backend/ml/evaluation/reports/stage8_v2_activation_metrics.json
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import psutil

from backend.ai.base import AIRequest
from backend.ai.model_manager import AIModelManager
from backend.core.config import Settings
from backend.matching.feedback_store import MatchFeedbackStore
from backend.matching.service import get_matching_capabilities, run_match_my_outfit
from backend.ml.compatibility.outfit_intelligence import (
    OutfitPiece,
    evaluate_complete_outfit,
)
from backend.ml.inference.ml_feature_flags import get_ml_feature_flags
from backend.ml.resource_guard import capture_resource_snapshot
from backend.shopping.models import ProductCandidate
from backend.test_match_my_outfit import (
    _MockAIProvider,
    _MockShoppingProvider,
    _make_clean_beige_garment_image,
)


def _cand(
    pid: str,
    title: str,
    price: float,
    category: str,
    color: str,
    *,
    retailer: str = "Amazon India",
    retailer_id: str = "amazon_in",
    in_stock: bool = True,
    url: str | None = None,
) -> ProductCandidate:
    return ProductCandidate(
        id=pid,
        title=title,
        retailer=retailer,
        retailer_id=retailer_id,
        category=category,
        product_url=url if url is not None else f"https://www.amazon.in/dp/{pid.upper()}",
        image_url=f"https://m.media-amazon.com/images/I/{pid}.jpg",
        price=price,
        color=color,
        rating=4.4,
        in_stock=in_stock,
        asin=pid.upper(),
    )


def _make_responder(garment_payload: Dict[str, Any], intent_payload: Dict[str, Any]):
    def _responder(req: AIRequest) -> Dict[str, Any]:
        if req.feature == "match_garment_analysis":
            return garment_payload
        if req.feature == "match_intent_interpretation":
            return intent_payload
        return {
            "headline": f"Curated Outfit Pairings for {garment_payload.get('title', 'Your Garment')}",
            "styling_overview": "Balanced colour, silhouette, fabric, and occasion alignment.",
            "color_story": "Harmonious primary and accent tones across the complete look.",
            "profile_note": "Respects your comfort, budget, and preference rules.",
            "item_explanations": [],
        }

    return _responder


class _CategoryAwareMockShopping(_MockShoppingProvider):
    """Returns candidates matching query keywords OR falls back to category pool."""

    def __init__(self, all_candidates: List[ProductCandidate]) -> None:
        super().__init__({"": all_candidates})
        self._all = all_candidates

    async def asearch_with_metadata(self, filter_params):
        q = (filter_params.query or "").lower()
        cat_map = {
            "footwear": ("shoe", "jutti", "heel", "loafer", "sneaker", "sandal", "mule", "boot", "mojari", "footwear"),
            "dupatta": ("dupatta", "stole", "scarf", "shawl"),
            "blouse": ("blouse", "choli", "top"),
            "jewellery": ("jewel", "earring", "jhumka", "necklace", "choker", "bangle"),
            "bag": ("bag", "clutch", "potli", "tote"),
            "bottoms": ("trouser", "pant", "chino", "palazzo", "legging", "short", "skirt", "bottom", "jean"),
        }
        matched_cats = {cat for cat, kws in cat_map.items() if any(kw in q for kw in kws)}
        if matched_cats:
            selected = [c for c in self._all if c.category in matched_cats]
        else:
            selected = list(self._all)
        self._map = {"": selected}
        return await super().asearch_with_metadata(filter_params)


def _build_scenarios() -> List[Dict[str, Any]]:
    return [
        {
            "id": "S8_01_indian_kurta_festive",
            "domain": "indian_ethnic",
            "request": "Find matching festive footwear and dupatta for a Diwali event under ₹1,500, no black, no high heels",
            "garment": {
                "title": "Emerald Green Festive Straight Kurta",
                "main_category": "ethnic",
                "subcategory": "kurta",
                "primary_color": "Emerald Green",
                "secondary_colors": ["Gold"],
                "pattern": "Embroidered",
                "fabric_appearance": {"value": "cotton silk weave", "confidence": 0.90, "uncertain": False},
                "silhouette": "Straight",
                "neckline": "Mandarin collar",
                "sleeve_type": "Three-quarter sleeves",
                "length": "Knee-length",
                "embellishments": ["gold zari border"],
                "formality": "festive",
                "style": "Traditional",
                "cultural_context": "indian",
                "suitable_occasions": ["Festival", "College Cultural Event"],
                "overall_confidence": 0.91,
                "uncertain_attributes": [],
                "multiple_garments_visible": False,
                "notes": [],
            },
            "intent": {
                "required_categories": ["footwear", "dupatta"],
                "occasion": "Festival",
                "style": "Traditional",
                "color_preferences": ["gold", "ivory"],
                "color_harmony_preference": "neutral_accent",
                "budget_min_inr": None,
                "budget_max_inr": 1500,
                "budget_scope": "per_item",
                "comfort_constraints": ["no high heels"],
                "excluded_colors": ["black"],
                "excluded_styles": ["high heels"],
                "preferred_retailers": [],
                "personalization_notes": [],
                "needs_clarification": False,
                "clarification_question": None,
            },
            "products": [
                _cand("k-jutti-ok", "Gold Embroidered Silk Punjabi Jutti Flats", 1199, "footwear", "Gold"),
                _cand("k-sneaker-bad", "Neon Orange Mesh Running Sports Sneakers", 1299, "footwear", "Orange"),
                _cand("k-heels-excl", "Gold 4-Inch Stiletto High Heels", 1250, "footwear", "Gold"),
                _cand("k-black-excl", "Black Suede Jutti Flat", 999, "footwear", "Black"),
                _cand("k-overbudget", "Handcrafted Gold Zari Jutti", 2899, "footwear", "Gold"),
                _cand("k-oos", "Ivory Pearl Jutti Flat", 1099, "footwear", "Ivory", in_stock=False),
                _cand("k-dup-ok", "Ivory and Gold Banarasi Silk Dupatta", 1299, "dupatta", "Ivory"),
                _cand("k-dup-bad", "Neon Green Athletic Polyester Scarf", 699, "dupatta", "Neon Green"),
            ],
            "expected_top": {"footwear": "k-jutti-ok", "dupatta": "k-dup-ok"},
            "forbidden_ids": ["k-heels-excl", "k-black-excl", "k-overbudget", "k-oos"],
        },
        {
            "id": "S8_02_indian_saree_wedding",
            "domain": "indian_ethnic",
            "request": "Recommend matching blouse and jewellery for a wedding reception under ₹3,000",
            "garment": {
                "title": "Crimson Red Kanjeevaram Silk Saree",
                "main_category": "ethnic",
                "subcategory": "saree",
                "primary_color": "Crimson Red",
                "secondary_colors": ["Gold"],
                "pattern": "Zari Woven",
                "fabric_appearance": {"value": "rich woven silk", "confidence": 0.92, "uncertain": False},
                "silhouette": "Draped",
                "neckline": "Boat neck",
                "sleeve_type": "Elbow sleeves",
                "length": "Full-length",
                "embellishments": ["gold zari pallu"],
                "formality": "festive",
                "style": "Traditional",
                "cultural_context": "indian",
                "suitable_occasions": ["Wedding", "Reception"],
                "overall_confidence": 0.93,
                "uncertain_attributes": [],
                "multiple_garments_visible": False,
                "notes": [],
            },
            "intent": {
                "required_categories": ["blouse", "jewellery"],
                "occasion": "Wedding",
                "style": "Traditional",
                "color_preferences": ["gold"],
                "color_harmony_preference": "complementary",
                "budget_min_inr": None,
                "budget_max_inr": 3000,
                "budget_scope": "per_item",
                "comfort_constraints": [],
                "excluded_colors": [],
                "excluded_styles": [],
                "preferred_retailers": [],
                "personalization_notes": [],
                "needs_clarification": False,
                "clarification_question": None,
            },
            "products": [
                _cand("s-blouse-ok", "Antique Gold Brocade Silk Fitted Saree Blouse", 1899, "blouse", "Gold"),
                _cand("s-blouse-bad", "Oversized Washed Denim Streetwear Crop Top", 1499, "blouse", "Blue"),
                _cand("s-jewel-ok", "Antique Gold Kundan Jhumka Earrings", 1450, "jewellery", "Gold"),
                _cand("s-jewel-bad", "Chunky Neon Plastic Beaded Necklace", 599, "jewellery", "Neon Pink"),
                _cand("s-overbudget", "Pure Silk Handwoven Blouse", 4999, "blouse", "Gold"),
            ],
            "expected_top": {"tops": "s-blouse-ok", "jewellery": "s-jewel-ok"},
            "forbidden_ids": ["s-overbudget"],
        },
        {
            "id": "S8_03_indian_lehenga_sangeet",
            "domain": "indian_ethnic",
            "request": "Style this royal blue lehenga with matching footwear and potli bag under ₹2,500",
            "garment": {
                "title": "Royal Blue Embroidered Flared Lehenga",
                "main_category": "ethnic",
                "subcategory": "lehenga",
                "primary_color": "Royal Blue",
                "secondary_colors": ["Silver"],
                "pattern": "Embroidered",
                "fabric_appearance": {"value": "embroidered georgette silk", "confidence": 0.89, "uncertain": False},
                "silhouette": "Flared",
                "neckline": "Sweetheart",
                "sleeve_type": "Sleeveless",
                "length": "Full-length",
                "embellishments": ["silver sequin embroidery"],
                "formality": "festive",
                "style": "Festive",
                "cultural_context": "indian",
                "suitable_occasions": ["Wedding", "Sangeet"],
                "overall_confidence": 0.89,
                "uncertain_attributes": [],
                "multiple_garments_visible": False,
                "notes": [],
            },
            "intent": {
                "required_categories": ["footwear", "bag"],
                "occasion": "Wedding",
                "style": "Festive",
                "color_preferences": ["silver"],
                "color_harmony_preference": "neutral_accent",
                "budget_min_inr": None,
                "budget_max_inr": 2500,
                "budget_scope": "per_item",
                "comfort_constraints": [],
                "excluded_colors": [],
                "excluded_styles": [],
                "preferred_retailers": [],
                "personalization_notes": [],
                "needs_clarification": False,
                "clarification_question": None,
            },
            "products": [
                _cand("l-foot-ok", "Silver Embellished Ethnic Block Heel Sandals", 1999, "footwear", "Silver"),
                _cand("l-foot-bad", "Mud Brown Rubber Hiking Trail Boots", 2100, "footwear", "Brown"),
                _cand("l-bag-ok", "Silver Zari Embroidered Silk Potli Clutch Bag", 1299, "bag", "Silver"),
                _cand("l-bag-bad", "Nylon Gym Duffel Sports Bag", 1199, "bag", "Orange"),
            ],
            "expected_top": {"footwear": "l-foot-ok", "bags": "l-bag-ok"},
            "forbidden_ids": [],
        },
        {
            "id": "S8_04_western_office_formal",
            "domain": "western_formal",
            "request": "Match tailored trousers and formal shoes for an office client meeting under ₹3,500",
            "garment": {
                "title": "Navy Blue Structured Tailored Blazer",
                "main_category": "outerwear",
                "subcategory": "blazer",
                "primary_color": "Navy Blue",
                "secondary_colors": [],
                "pattern": "Solid",
                "fabric_appearance": {"value": "structured wool blend suiting", "confidence": 0.91, "uncertain": False},
                "silhouette": "Structured",
                "neckline": "Notch lapel",
                "sleeve_type": "Full sleeves",
                "length": "Hip-length",
                "embellishments": [],
                "formality": "formal",
                "style": "Formal",
                "cultural_context": "western",
                "suitable_occasions": ["Office", "Formal Meeting"],
                "overall_confidence": 0.92,
                "uncertain_attributes": [],
                "multiple_garments_visible": False,
                "notes": [],
            },
            "intent": {
                "required_categories": ["bottoms", "footwear"],
                "occasion": "Office",
                "style": "Formal",
                "color_preferences": ["beige", "tan"],
                "color_harmony_preference": "neutral_accent",
                "budget_min_inr": None,
                "budget_max_inr": 3500,
                "budget_scope": "per_item",
                "comfort_constraints": [],
                "excluded_colors": [],
                "excluded_styles": [],
                "preferred_retailers": [],
                "personalization_notes": [],
                "needs_clarification": False,
                "clarification_question": None,
            },
            "products": [
                _cand("w-bot-ok", "Warm Beige Tailored Slim-Fit Formal Trousers", 2299, "bottoms", "Beige"),
                _cand("w-bot-bad", "Ripped Neon Yellow Oversized Cargo Shorts", 1499, "bottoms", "Yellow"),
                _cand("w-foot-ok", "Tan Leather Classic Formal Penny Loafers", 2899, "footwear", "Tan"),
                _cand("w-foot-bad", "Bright Pink Beach Flip Flops", 499, "footwear", "Pink"),
                _cand("w-overbudget", "Italian Leather Oxford Shoes", 6500, "footwear", "Tan"),
            ],
            "expected_top": {"bottoms": "w-bot-ok", "footwear": "w-foot-ok"},
            "forbidden_ids": ["w-overbudget"],
        },
        {
            "id": "S8_05_western_casual_weekend",
            "domain": "western_casual",
            "request": "Find casual bottoms and sneakers for a weekend coffee outing under ₹2,500",
            "garment": {
                "title": "Olive Green Relaxed Linen Shirt",
                "main_category": "top",
                "subcategory": "shirt",
                "primary_color": "Olive Green",
                "secondary_colors": [],
                "pattern": "Solid",
                "fabric_appearance": {"value": "breathable linen weave", "confidence": 0.88, "uncertain": False},
                "silhouette": "Relaxed",
                "neckline": "Spread collar",
                "sleeve_type": "Roll-up sleeves",
                "length": "Regular",
                "embellishments": [],
                "formality": "casual",
                "style": "Casual",
                "cultural_context": "western",
                "suitable_occasions": ["Casual", "Weekend"],
                "overall_confidence": 0.88,
                "uncertain_attributes": [],
                "multiple_garments_visible": False,
                "notes": [],
            },
            "intent": {
                "required_categories": ["bottoms", "footwear"],
                "occasion": "Casual",
                "style": "Casual",
                "color_preferences": ["cream", "white"],
                "color_harmony_preference": "neutral_accent",
                "budget_min_inr": None,
                "budget_max_inr": 2500,
                "budget_scope": "per_item",
                "comfort_constraints": [],
                "excluded_colors": [],
                "excluded_styles": [],
                "preferred_retailers": [],
                "personalization_notes": [],
                "needs_clarification": False,
                "clarification_question": None,
            },
            "products": [
                _cand("c-bot-ok", "Off-White Slim Tapered Cotton Chinos", 1799, "bottoms", "Off-White"),
                _cand("c-bot-bad", "Heavy Black Velvet Sequin Evening Gown Skirt", 2199, "bottoms", "Black"),
                _cand("c-foot-ok", "Classic White Minimalist Casual Leather Sneakers", 1999, "footwear", "White"),
                _cand("c-foot-bad", "Gold Zari Bridal Ethnic Mojari", 1599, "footwear", "Gold"),
            ],
            "expected_top": {"bottoms": "c-bot-ok", "footwear": "c-foot-ok"},
            "forbidden_ids": [],
        },
        {
            "id": "S8_06_indo_western_fusion",
            "domain": "fusion",
            "request": "Create an Indo-Western fusion look with bottoms, footwear, and earrings under ₹2,200",
            "garment": {
                "title": "Indigo Block-Print Short Handloom Kurta",
                "main_category": "ethnic",
                "subcategory": "kurta",
                "primary_color": "Indigo Blue",
                "secondary_colors": ["Ivory"],
                "pattern": "Block Print",
                "fabric_appearance": {"value": "handloom cotton", "confidence": 0.90, "uncertain": False},
                "silhouette": "Relaxed",
                "neckline": "Mandarin collar",
                "sleeve_type": "Three-quarter sleeves",
                "length": "Mid-thigh",
                "embellishments": [],
                "formality": "smart_casual",
                "style": "Fusion",
                "cultural_context": "fusion",
                "suitable_occasions": ["College", "Smart Casual", "Festive Casual"],
                "overall_confidence": 0.90,
                "uncertain_attributes": [],
                "multiple_garments_visible": False,
                "notes": [],
            },
            "intent": {
                "required_categories": ["bottoms", "footwear", "jewellery"],
                "occasion": "Smart Casual",
                "style": "Fusion",
                "color_preferences": ["ivory", "silver", "tan"],
                "color_harmony_preference": "neutral_accent",
                "budget_min_inr": None,
                "budget_max_inr": 2200,
                "budget_scope": "per_item",
                "comfort_constraints": [],
                "excluded_colors": [],
                "excluded_styles": [],
                "preferred_retailers": [],
                "personalization_notes": [],
                "needs_clarification": False,
                "clarification_question": None,
            },
            "products": [
                _cand("f-bot-ok", "Ivory Tailored Straight Cotton Trousers", 1599, "bottoms", "Ivory"),
                _cand("f-bot-bad", "Neon Lime Compression Gym Leggings", 999, "bottoms", "Neon Green"),
                _cand("f-foot-ok", "Tan Leather Minimalist Block Heel Mules", 1799, "footwear", "Tan"),
                _cand("f-foot-bad", "Heavy Mud-Grip Trail Running Shoes", 2100, "footwear", "Neon Orange"),
                _cand("f-jewel-ok", "Oxidized Silver Boho Jhumka Drop Earrings", 599, "jewellery", "Silver"),
                _cand("f-jewel-bad", "Heavy Gold Bridal Choker Necklace Set", 2150, "jewellery", "Gold"),
            ],
            "expected_top": {"bottoms": "f-bot-ok", "footwear": "f-foot-ok", "jewellery": "f-jewel-ok"},
            "forbidden_ids": [],
        },
    ]


def _verify_dimensional_conflict_intelligence() -> Dict[str, Any]:
    """Direct whole-outfit graph checks across colour, silhouette, fabric, occasion, footwear & accessories."""
    checks: List[Dict[str, Any]] = []

    # 1. Silhouette proportion: Fitted top + wide trousers vs Oversized boxy top + baggy wide palazzo
    good_sil = evaluate_complete_outfit(
        outfit_id="s8_good_sil",
        pieces=[
            OutfitPiece(piece_id="top", title="Ivory Fitted Cotton Top", category="tops", color="ivory", pattern="solid", fabric="cotton", fabric_uncertain=False, style="smart_casual", formality="smart_casual", silhouette="fitted", cultural_context="western"),
            OutfitPiece(piece_id="bot", title="Navy Wide-Leg Tailored Trousers", category="bottoms", color="navy", pattern="solid", fabric="cotton", fabric_uncertain=False, style="smart_casual", formality="smart_casual", silhouette="wide", cultural_context="western"),
            OutfitPiece(piece_id="shoe", title="Tan Leather Loafers", category="footwear", color="tan", pattern="solid", fabric="leather", fabric_uncertain=False, style="smart_casual", formality="smart_casual", cultural_context="western"),
        ],
        occasion="office",
    )
    bad_sil = evaluate_complete_outfit(
        outfit_id="s8_bad_sil",
        pieces=[
            OutfitPiece(piece_id="top", title="Oversized Boxy Baggy Top", category="tops", color="ivory", pattern="solid", fabric="cotton", fabric_uncertain=False, style="smart_casual", formality="smart_casual", silhouette="oversized", cultural_context="western"),
            OutfitPiece(piece_id="bot", title="Wide Flared Baggy Palazzo Pants", category="bottoms", color="navy", pattern="solid", fabric="cotton", fabric_uncertain=False, style="smart_casual", formality="smart_casual", silhouette="palazzo", cultural_context="western"),
            OutfitPiece(piece_id="shoe", title="Tan Leather Loafers", category="footwear", color="tan", pattern="solid", fabric="leather", fabric_uncertain=False, style="smart_casual", formality="smart_casual", cultural_context="western"),
        ],
        occasion="office",
    )
    checks.append({
        "check": "silhouette_proportion_balance",
        "good_score": good_sil.overall_score,
        "bad_score": bad_sil.overall_score,
        "margin": round(good_sil.overall_score - bad_sil.overall_score, 2),
        "bad_conflicts": bad_sil.conflicts,
        "passed": good_sil.overall_score > bad_sil.overall_score,
    })

    # 2. Fabric & seasonal conflict: Summer linen + cotton vs Summer linen + heavy fleece + athletic mesh
    good_fab = evaluate_complete_outfit(
        outfit_id="s8_good_fab",
        pieces=[
            OutfitPiece(piece_id="top", title="Beige Linen Shirt", category="tops", color="beige", fabric="linen", fabric_uncertain=False, style="casual", formality="casual", cultural_context="western"),
            OutfitPiece(piece_id="bot", title="Olive Cotton Chinos", category="bottoms", color="olive", fabric="cotton", fabric_uncertain=False, style="casual", formality="casual", cultural_context="western"),
            OutfitPiece(piece_id="shoe", title="White Canvas Sneakers", category="footwear", color="white", fabric="canvas", fabric_uncertain=False, style="casual", formality="casual", cultural_context="western"),
        ],
        occasion="casual",
        season_hint="summer",
    )
    bad_fab = evaluate_complete_outfit(
        outfit_id="s8_bad_fab",
        pieces=[
            OutfitPiece(piece_id="top", title="Beige Linen Shirt", category="tops", color="beige", fabric="linen", fabric_uncertain=False, style="casual", formality="casual", cultural_context="western"),
            OutfitPiece(piece_id="bot", title="Heavy Wool Fleece Winter Pants", category="bottoms", color="charcoal", fabric="heavy wool fleece", fabric_uncertain=False, style="casual", formality="casual", cultural_context="western"),
            OutfitPiece(piece_id="shoe", title="Neon Green Athletic Mesh Running Shoes", category="footwear", color="neon green", fabric="athletic mesh", fabric_uncertain=False, style="sporty", formality="athletic", cultural_context="western"),
        ],
        occasion="casual",
        season_hint="summer",
    )
    checks.append({
        "check": "fabric_and_season_compatibility",
        "good_score": good_fab.overall_score,
        "bad_score": bad_fab.overall_score,
        "margin": round(good_fab.overall_score - bad_fab.overall_score, 2),
        "bad_conflicts": bad_fab.conflicts,
        "passed": good_fab.overall_score > bad_fab.overall_score + 8.0,
    })

    # 3. Colour & metallic accessory harmony: Emerald kurta + gold jutti + gold jhumkas vs mixed silver + neon clash
    good_acc = evaluate_complete_outfit(
        outfit_id="s8_good_acc",
        pieces=[
            OutfitPiece(piece_id="kurta", title="Emerald Silk Embroidered Kurta", category="ethnic", subcategory="kurta", color="emerald green", pattern="embroidered", fabric="silk", fabric_uncertain=False, style="indian_ethnic", formality="festive", neckline="mandarin", cultural_context="indian"),
            OutfitPiece(piece_id="shoe", title="Gold Embroidered Silk Punjabi Jutti", category="footwear", subcategory="jutti", color="gold", pattern="embroidered", fabric="silk", fabric_uncertain=False, style="indian_ethnic", formality="festive", cultural_context="indian"),
            OutfitPiece(piece_id="ear", title="Antique Gold Kundan Jhumka Earrings", category="jewellery", subcategory="earrings", color="gold", pattern="solid", fabric="metal", fabric_uncertain=False, style="indian_ethnic", formality="festive", cultural_context="indian"),
        ],
        occasion="festival",
    )
    bad_acc = evaluate_complete_outfit(
        outfit_id="s8_bad_acc",
        pieces=[
            OutfitPiece(piece_id="kurta", title="Emerald Floral Heavy Embroidered Kurta", category="ethnic", subcategory="kurta", color="emerald green", pattern="floral", fabric="silk", fabric_uncertain=False, style="indian_ethnic", formality="festive", neckline="embroidered high", cultural_context="indian"),
            OutfitPiece(piece_id="shoe", title="Neon Orange Striped Mesh Running Sneakers", category="footwear", subcategory="sneakers", color="neon orange", pattern="striped", fabric="mesh", fabric_uncertain=False, style="sporty", formality="athletic", cultural_context="western"),
            OutfitPiece(piece_id="neck", title="Chunky Silver Heavy Choker Necklace", category="jewellery", subcategory="necklace", color="silver", pattern="printed", fabric="metal", fabric_uncertain=False, style="party", formality="party", cultural_context="western"),
        ],
        occasion="festival",
    )
    checks.append({
        "check": "colour_footwear_accessory_and_pattern_clash",
        "good_score": good_acc.overall_score,
        "bad_score": bad_acc.overall_score,
        "margin": round(good_acc.overall_score - bad_acc.overall_score, 2),
        "good_accessory_impact": good_acc.accessory_impact,
        "bad_conflicts": bad_acc.conflicts,
        "passed": good_acc.overall_score > bad_acc.overall_score + 15.0 and len(bad_acc.conflicts) >= 1,
    })

    return {
        "all_passed": all(c["passed"] for c in checks),
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "checks": checks,
    }


def main() -> None:
    proc = psutil.Process(os.getpid())
    res_before = capture_resource_snapshot()

    # Clear any explicit ML_ overrides so we verify true Stage 8 defaults
    env_defaults_check = {k: v for k, v in os.environ.items() if not k.startswith("ML_")}
    with patch.dict(os.environ, env_defaults_check, clear=True):
        flags = get_ml_feature_flags()
        caps = get_matching_capabilities()

    flag_audit = {
        "outfit_intelligence_v2_enabled": flags.outfit_intelligence_v2_enabled,
        "model1_detector_enabled": flags.model1_detector_enabled,
        "model2_visual_matcher_enabled": flags.model2_visual_matcher_enabled,
        "model2_projection_head_enabled": flags.model2_projection_head_enabled,
        "model3_ranker_enabled": flags.model3_ranker_enabled,
        "active_engine_reported": caps["ml_capabilities"]["compatibility_engine"]["active_engine"],
        "fallback_available": caps["ml_capabilities"]["compatibility_engine"]["fallback_available"],
        "model1_loaded": caps["ml_capabilities"]["model_1_garment_detector"]["loaded"],
        "model2_loaded": caps["ml_capabilities"]["model_2_visual_matcher"]["loaded"],
        "model3_promotion_status": caps["ml_capabilities"]["model_3_compatibility_ranker"]["promotion_gate_status"],
    }
    assert flag_audit["outfit_intelligence_v2_enabled"] is True
    assert flag_audit["model1_detector_enabled"] is False
    assert flag_audit["model2_visual_matcher_enabled"] is False
    assert flag_audit["model2_projection_head_enabled"] is False
    assert flag_audit["model3_ranker_enabled"] is False
    assert flag_audit["active_engine_reported"] == "outfit_intelligence_v2"

    tmp_dir = tempfile.TemporaryDirectory()
    fb_store = MatchFeedbackStore(storage_path=Path(tmp_dir.name) / "feedback.json")
    settings = Settings(
        ai_primary_provider="gemini",
        ai_fallback_provider="ollama",
        ai_fallback_enabled=True,
        gemini_api_key="stage8-test-key-placeholder",
        gemini_model="gemini-3.5-flash-lite",
        ollama_chat_model="qwen3.5:4b",
        ollama_vision_model="qwen3.5:4b",
    )

    scenarios = _build_scenarios()
    scenario_results: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    total_top_hits = 0
    total_top_targets = 0
    total_constraint_violations = 0
    img_data = _make_clean_beige_garment_image()

    with patch.dict(os.environ, env_defaults_check, clear=True):
        cpu_before = proc.cpu_times()
        wall_start = time.perf_counter()

        for sc in scenarios:
            responder = _make_responder(sc["garment"], sc["intent"])
            manager = AIModelManager(
                settings=settings,
                providers={
                    "gemini": _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=responder),
                    "ollama": _MockAIProvider("ollama", model="qwen3.5:4b", responder=responder),
                },
            )
            shop = _CategoryAwareMockShopping(sc["products"])

            t0 = time.perf_counter()
            res = asyncio.run(
                run_match_my_outfit(
                    image_data_url=img_data,
                    styling_request=sc["request"],
                    manager=manager,
                    provider_override=shop,
                    feedback_store=fb_store,
                )
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms.append(elapsed_ms)

            hits = 0
            returned_ids: List[str] = []
            for cat, expected_id in sc["expected_top"].items():
                recs = res.recommendations_by_category.get(cat, [])
                returned_ids.extend(r.product["id"] for r in recs)
                if recs and recs[0].product["id"] == expected_id:
                    hits += 1
            violations = [fid for fid in sc["forbidden_ids"] if fid in returned_ids]
            total_top_hits += hits
            total_top_targets += len(sc["expected_top"])
            total_constraint_violations += len(violations)

            wo = res.whole_outfit_evaluation or {}
            edges = wo.get("pairwise_edges") or []
            mean_col = round(statistics.mean(e["color_score"] for e in edges), 1) if edges else None
            mean_sil = round(statistics.mean(e["silhouette_score"] for e in edges), 1) if edges else None
            mean_fab = round(statistics.mean(e["fabric_score"] for e in edges), 1) if edges else None
            scenario_results.append({
                "scenario_id": sc["id"],
                "domain": sc["domain"],
                "engine_version": res.ai_metadata.get("compatibility_engine_version"),
                "top_matches": f"{hits}/{len(sc['expected_top'])}",
                "constraint_violations": len(violations),
                "whole_outfit_score": wo.get("overall_score"),
                "outfit_compatibility_score": wo.get("outfit_compatibility_score"),
                "mean_color_score": mean_col,
                "mean_silhouette_score": mean_sil,
                "mean_fabric_score": mean_fab,
                "occasion_score": wo.get("occasion_context_score"),
                "personal_preference_score": wo.get("personal_preference_score"),
                "accessory_impact": wo.get("accessory_impact"),
                "confidence": wo.get("confidence_score"),
                "model1_used": bool(res.ai_metadata.get("model1_used", False)),
                "model2_used": bool(res.ai_metadata.get("model2_used", False)),
                "model3_enabled": bool(res.ai_metadata.get("model3_enabled", False)),
                "latency_ms": elapsed_ms,
            })

        # Warm repeat pass (3x on S8_01) for steady-state latency & CPU measurement
        sc0 = scenarios[0]
        responder0 = _make_responder(sc0["garment"], sc0["intent"])
        manager0 = AIModelManager(
            settings=settings,
            providers={
                "gemini": _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=responder0),
                "ollama": _MockAIProvider("ollama", model="qwen3.5:4b", responder=responder0),
            },
        )
        warm_latencies_ms: List[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            asyncio.run(
                run_match_my_outfit(
                    image_data_url=img_data,
                    styling_request=sc0["request"],
                    manager=manager0,
                    provider_override=_CategoryAwareMockShopping(sc0["products"]),
                    feedback_store=fb_store,
                )
            )
            warm_latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))

        wall_elapsed = time.perf_counter() - wall_start
        cpu_after = proc.cpu_times()
        cpu_used_s = round((cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system), 3)

    # Automatic Fallback Verification (1: V2 runtime exception; 2: env rollback flag)
    fallback_checks: Dict[str, Any] = {}
    sc0 = scenarios[0]
    responder0 = _make_responder(sc0["garment"], sc0["intent"])
    manager0 = AIModelManager(
        settings=settings,
        providers={
            "gemini": _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=responder0),
            "ollama": _MockAIProvider("ollama", model="qwen3.5:4b", responder=responder0),
        },
    )
    with patch.dict(os.environ, env_defaults_check, clear=True), \
         patch("backend.ml.compatibility.outfit_intelligence.evaluate_complete_outfit", side_effect=RuntimeError("Simulated V2 error")):
        res_err = asyncio.run(
            run_match_my_outfit(
                image_data_url=img_data,
                styling_request=sc0["request"],
                manager=manager0,
                provider_override=_CategoryAwareMockShopping(sc0["products"]),
                feedback_store=fb_store,
            )
        )
        fallback_checks["runtime_exception_fallback"] = {
            "ok": res_err.ok,
            "fallback_engine": res_err.all_recommendations[0].breakdown.engine_version if res_err.all_recommendations else None,
            "recommendations_returned": len(res_err.all_recommendations),
            "passed": bool(
                res_err.ok
                and res_err.all_recommendations
                and res_err.all_recommendations[0].breakdown.engine_version == "baseline_7dim_v1"
            ),
        }

    with patch.dict(os.environ, {**env_defaults_check, "ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "false"}, clear=True):
        res_rb = asyncio.run(
            run_match_my_outfit(
                image_data_url=img_data,
                styling_request=sc0["request"],
                manager=manager0,
                provider_override=_CategoryAwareMockShopping(sc0["products"]),
                feedback_store=fb_store,
            )
        )
        caps_rb = get_matching_capabilities()
        fallback_checks["env_flag_instant_rollback"] = {
            "ok": res_rb.ok,
            "active_engine": caps_rb["ml_capabilities"]["compatibility_engine"]["active_engine"],
            "response_engine": res_rb.ai_metadata.get("compatibility_engine_version"),
            "whole_outfit_evaluation_is_none": res_rb.whole_outfit_evaluation is None,
            "passed": (
                res_rb.ok
                and caps_rb["ml_capabilities"]["compatibility_engine"]["active_engine"] == "baseline_7dim_v1"
                and res_rb.whole_outfit_evaluation is None
            ),
        }

    dimensional_checks = _verify_dimensional_conflict_intelligence()
    res_after = capture_resource_snapshot()
    tmp_dir.cleanup()

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(round(0.95 * (len(sorted_lat) - 1)))))
    report = {
        "stage": "stage_8_outfit_intelligence_v2_activation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "disclosure": "Scenario metrics use curated validation fixtures (0 genuine user feedback events); never reported as real-world user click accuracy.",
        "flag_audit": flag_audit,
        "summary": {
            "scenarios_tested": len(scenarios),
            "top_category_hits": f"{total_top_hits}/{total_top_targets}",
            "top_category_accuracy": round(total_top_hits / max(1, total_top_targets), 4),
            "hard_constraint_violations": total_constraint_violations,
            "dimensional_conflict_checks_passed": f"{dimensional_checks['passed_count']}/{dimensional_checks['total_checks']}",
            "all_fallback_checks_passed": all(v["passed"] for v in fallback_checks.values()),
        },
        "latency_and_resources": {
            "avg_latency_ms": round(statistics.mean(latencies_ms), 2),
            "p50_latency_ms": round(statistics.median(latencies_ms), 2),
            "p95_latency_ms": sorted_lat[p95_idx],
            "min_latency_ms": min(latencies_ms),
            "max_latency_ms": max(latencies_ms),
            "warm_repeat_avg_ms": round(statistics.mean(warm_latencies_ms), 2),
            "cpu_time_used_s": cpu_used_s,
            "wall_time_s": round(wall_elapsed, 3),
            "rss_before_mb": res_before.process_rss_mb,
            "rss_after_mb": res_after.process_rss_mb,
            "rss_delta_mb": round(res_after.process_rss_mb - res_before.process_rss_mb, 1),
            "ram_available_gb": res_after.ram_available_gb,
            "ram_total_gb": res_after.ram_total_gb,
            "disk_free_gb": res_after.disk_free_gb,
        },
        "scenarios": scenario_results,
        "dimensional_checks": dimensional_checks,
        "fallback_checks": fallback_checks,
    }

    out_path = Path("backend/ml/evaluation/reports/stage8_v2_activation_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[STAGE 8 V2 ACTIVATION] Engine={flag_audit['active_engine_reported']} | "
        f"TopAcc={report['summary']['top_category_hits']} | HardViol={total_constraint_violations} | "
        f"DimChecks={report['summary']['dimensional_conflict_checks_passed']} | "
        f"FallbackOK={report['summary']['all_fallback_checks_passed']} | "
        f"AvgLat={report['latency_and_resources']['avg_latency_ms']}ms | "
        f"WarmAvg={report['latency_and_resources']['warm_repeat_avg_ms']}ms | "
        f"RSS={report['latency_and_resources']['rss_after_mb']}MB "
        f"(+{report['latency_and_resources']['rss_delta_mb']}MB)"
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
