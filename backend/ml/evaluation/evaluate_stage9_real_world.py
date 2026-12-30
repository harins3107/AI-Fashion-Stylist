"""
Stage 9 — Real-World Fashion Intelligence & Complete Outfit Evaluation Harness.

Evaluates Outfit Intelligence v2 and the Match My Outfit pipeline exclusively on
GENUINE live shopping products persisted in
`backend/ml/evaluation/reports/stage9_real_products_snapshot.json`.

Never invents products, URLs, images, prices, or availability.
Supports running in `--phase pre` (before Stage 9 improvements) and `--phase post`
(after Stage 9 improvements) so before-vs-after comparisons run on the EXACT same
real-product catalog.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psutil

from backend.matching.compatibility_engine import (
    garment_to_outfit_piece,
    passes_hard_constraints,
    product_to_outfit_piece,
    rank_matching_candidates,
)
from backend.matching.models import (
    GarmentAnalysisResult,
    StylingSpecification,
    UncertainField,
)
from backend.matching.profile_context import ExtendedPersonalProfile
from backend.matching.service import _evaluate_best_complete_outfit_v2
from backend.ml.compatibility.outfit_intelligence import (
    evaluate_complete_outfit,
    infer_fabric_family,
    infer_formality,
    infer_indian_subrole,
    infer_metal_tone,
    infer_volume,
    is_loud_pattern,
)
from backend.shopping.models import ProductCandidate
from backend.shopping.retailers import infer_color_from_text

SNAPSHOT_PATH = Path("backend/ml/evaluation/reports/stage9_real_products_snapshot.json")
REPORTS_DIR = Path("backend/ml/evaluation/reports")


def _dict_to_candidate(d: Dict[str, Any]) -> ProductCandidate:
    return ProductCandidate(
        id=str(d.get("id") or ""),
        title=str(d.get("title") or ""),
        retailer=str(d.get("retailer") or ""),
        retailer_id=str(d.get("retailer_id") or ""),
        category=d.get("category"),
        product_url=str(d.get("product_url") or ""),
        image_url=d.get("image_url") or "",
        price=d.get("price"),
        original_price=d.get("original_price"),
        currency=str(d.get("currency") or "INR"),
        color=d.get("color"),
        color_hex=d.get("color_hex"),
        brand=d.get("brand"),
        description=d.get("description"),
        in_stock=d.get("in_stock", True),
        availability=d.get("availability"),
        rating=d.get("rating"),
        reviews=d.get("reviews"),
        asin=d.get("asin"),
        has_variations=d.get("has_variations"),
        url_type=str(d.get("url_type") or "unknown"),
        source_provider=str(d.get("source_provider") or "snapshot"),
        raw_attributes=dict(d.get("raw_attributes") or {}),
    )


def load_real_product_pools() -> Tuple[Dict[str, List[ProductCandidate]], Dict[str, Any]]:
    raw = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    pools: Dict[str, List[ProductCandidate]] = {}
    for key, qdata in raw.get("queries", {}).items():
        pools[key] = [_dict_to_candidate(p) for p in qdata.get("products", [])]
    return pools, raw


def inspect_catalog_attribute_coverage(pools: Dict[str, List[ProductCandidate]]) -> Dict[str, Any]:
    """Audit how well our real-world attribute extractors read messy retailer titles."""
    total = 0
    with_price = 0
    with_color_raw = 0
    with_color_inferred = 0
    with_fabric = 0
    with_volume = 0
    with_metal = 0
    with_indian_role = 0
    loud_patterns = 0
    formality_dist: Dict[str, int] = {}
    per_query_summary: Dict[str, Any] = {}

    query_to_cat = {
        "bottoms_tailored_trousers": "bottoms",
        "footwear_white_sneakers": "footwear",
        "outerwear_blazer": "outerwear",
        "footwear_block_heels": "footwear",
        "tops_saree_blouse": "tops",
        "jewellery_kundan_jhumka": "jewellery",
        "bottoms_ivory_palazzo": "bottoms",
        "dupatta_gold_silk": "dupatta",
        "footwear_ethnic_jutti": "footwear",
        "bags_potli_clutch": "bags",
        "jewellery_oxidized_silver": "jewellery",
        "bags_structured_sling": "bags",
        "tops_ivory_shirt": "tops",
    }

    spec_neutral = StylingSpecification(raw_request="inspect")

    for qkey, items in pools.items():
        tcat = query_to_cat.get(qkey, "accessories")
        q_passed = 0
        q_rejected: Dict[str, int] = {}
        q_rejected_samples: List[str] = []
        q_fab = 0
        q_col = 0
        q_vol = 0
        for prod in items:
            total += 1
            if prod.price is not None:
                with_price += 1
            if prod.color:
                with_color_raw += 1
            piece = product_to_outfit_piece(prod, target_category=tcat)
            inferred_col = piece.color or prod.color or infer_color_from_text(prod.title or "")
            if inferred_col:
                with_color_inferred += 1
                q_col += 1
            fab, _ = infer_fabric_family(piece)
            vol = infer_volume(piece)
            met = infer_metal_tone(piece)
            irole = infer_indian_subrole(piece)
            form, _ = infer_formality(piece)
            if fab:
                with_fabric += 1
                q_fab += 1
            if vol:
                with_volume += 1
                q_vol += 1
            if met:
                with_metal += 1
            if irole:
                with_indian_role += 1
            if is_loud_pattern(piece):
                loud_patterns += 1
            formality_dist[form] = formality_dist.get(form, 0) + 1

            ok, reason = passes_hard_constraints(
                prod,
                target_category=tcat,
                spec=spec_neutral,
                per_item_budget_max=None,
            )
            if ok:
                q_passed += 1
            else:
                rk = reason or "unknown"
                q_rejected[rk] = q_rejected.get(rk, 0) + 1
                if len(q_rejected_samples) < 3:
                    q_rejected_samples.append(f"[{rk}] {prod.title[:75]}")

        per_query_summary[qkey] = {
            "target_category": tcat,
            "count": len(items),
            "passed_category_check": q_passed,
            "rejected": q_rejected,
            "rejected_samples": q_rejected_samples,
            "color_detected": q_col,
            "fabric_detected": q_fab,
            "volume_detected": q_vol,
            "sample_titles": [p.title[:80] for p in items[:3]],
        }

    return {
        "total_products": total,
        "with_price_pct": round(100.0 * with_price / max(1, total), 1),
        "with_raw_color_pct": round(100.0 * with_color_raw / max(1, total), 1),
        "with_inferred_color_pct": round(100.0 * with_color_inferred / max(1, total), 1),
        "with_fabric_pct": round(100.0 * with_fabric / max(1, total), 1),
        "with_volume_pct": round(100.0 * with_volume / max(1, total), 1),
        "with_metal_pct": round(100.0 * with_metal / max(1, total), 1),
        "with_indian_role_pct": round(100.0 * with_indian_role / max(1, total), 1),
        "loud_pattern_count": loud_patterns,
        "formality_distribution": formality_dist,
        "per_query": per_query_summary,
    }


def _build_scenarios(pools: Dict[str, List[ProductCandidate]]) -> List[Dict[str, Any]]:
    """Build 8 realistic real-product scenarios across all Stage 9 families and domains."""
    return [
        {
            "id": "S9_01_tops_bottoms_western_office",
            "family": "Tops & Bottoms (Western Office / Smart Casual)",
            "domain": "western",
            "garment": GarmentAnalysisResult(
                garment_id="g-navy-poplin-shirt",
                source_type="upload",
                title="Navy Tailored Cotton Poplin Button-Down Shirt",
                main_category="tops",
                subcategory="shirt",
                primary_color="Navy",
                primary_color_hex="#1E2D4F",
                secondary_colors=["White"],
                pattern="Solid",
                fabric_appearance=UncertainField(value="cotton poplin", confidence=0.82, uncertain=False),
                silhouette="tailored fitted",
                neckline="collar",
                sleeve_type="full sleeve",
                length="hip",
                embellishments=[],
                formality="semi_formal",
                style="Classic",
                cultural_context="western",
                suitable_occasions=["Work / Office", "Smart Casual"],
                overall_confidence=0.88,
            ),
            "spec": StylingSpecification(
                raw_request="Style this navy shirt for office with beige trousers, comfortable footwear and a structured bag under Rs. 3000",
                required_categories=["bottoms", "footwear", "bags"],
                occasion="Work / Office",
                style="Classic",
                color_harmony_preference="neutral_accent",
                budget_max_inr=3000.0,
                budget_scope="per_item",
            ),
            "pools_by_cat": {
                "bottoms": pools["bottoms_tailored_trousers"],
                "footwear": pools["footwear_block_heels"] + pools["footwear_white_sneakers"],
                "bags": pools["bags_structured_sling"] + pools["bags_potli_clutch"],
            },
            "expected_preferences": {
                # In office setting, structured sling bag should outrank festive potli clutch!
                "bags_prefer_pool": "bags_structured_sling",
                "bags_avoid_pool": "bags_potli_clutch",
            },
        },
        {
            "id": "S9_02_dress_outerwear_western_evening",
            "family": "Dresses & Outerwear (Western Formal / Evening)",
            "domain": "western",
            "garment": GarmentAnalysisResult(
                garment_id="g-emerald-midi-dress",
                source_type="upload",
                title="Emerald Green Satin Midi Wrap Dress",
                main_category="dresses",
                subcategory="midi dress",
                primary_color="Emerald Green",
                primary_color_hex="#1E5D45",
                secondary_colors=[],
                pattern="Solid",
                fabric_appearance=UncertainField(value="satin", confidence=0.8, uncertain=False),
                silhouette="fitted waist flowy skirt",
                neckline="v-neck",
                sleeve_type="sleeveless",
                length="midi",
                embellishments=[],
                formality="formal",
                style="Elegant",
                cultural_context="western",
                suitable_occasions=["Evening / Cocktail", "Formal"],
                overall_confidence=0.86,
            ),
            "spec": StylingSpecification(
                raw_request="Match a structured blazer, heels and evening bag for this emerald midi dress for an evening dinner",
                required_categories=["outerwear", "footwear", "bags"],
                occasion="Evening / Cocktail",
                style="Elegant",
                color_harmony_preference="neutral_accent",
                budget_max_inr=3500.0,
                budget_scope="per_item",
            ),
            "pools_by_cat": {
                "outerwear": pools["outerwear_blazer"],
                "footwear": pools["footwear_block_heels"] + pools["footwear_white_sneakers"],
                "bags": pools["bags_structured_sling"] + pools["bags_potli_clutch"],
            },
            "expected_preferences": {
                # For an evening satin midi dress, block heels should outrank casual white sneakers!
                "footwear_prefer_pool": "footwear_block_heels",
                "footwear_avoid_pool": "footwear_white_sneakers",
            },
        },
        {
            "id": "S9_03_saree_blouse_accessories_wedding",
            "family": "Sarees, Blouses & Accessories (Indian Wedding / Festive)",
            "domain": "indian",
            "garment": GarmentAnalysisResult(
                garment_id="g-maroon-banarasi-saree",
                source_type="upload",
                title="Deep Maroon Banarasi Silk Saree with Gold Zari Border",
                main_category="ethnic",
                subcategory="saree",
                primary_color="Maroon",
                primary_color_hex="#6E1E2B",
                secondary_colors=["Gold"],
                pattern="Woven Zari Border",
                fabric_appearance=UncertainField(value="banarasi silk", confidence=0.85, uncertain=False),
                silhouette="draped saree",
                neckline="open",
                length="full length",
                embellishments=["gold zari border"],
                formality="festive",
                style="Traditional Ethnic",
                cultural_context="indian",
                suitable_occasions=["Wedding / Festive"],
                overall_confidence=0.90,
            ),
            "spec": StylingSpecification(
                raw_request="Complete wedding outfit for my maroon gold zari Banarasi saree: readymade blouse, footwear, potli bag and earrings",
                required_categories=["tops", "footwear", "bags", "jewellery"],
                occasion="Wedding / Festive",
                style="Traditional Ethnic",
                color_preferences=["gold"],
                color_harmony_preference="balanced",
                budget_max_inr=2500.0,
                budget_scope="per_item",
            ),
            "pools_by_cat": {
                "tops": pools["tops_saree_blouse"] + pools["tops_ivory_shirt"],
                "footwear": pools["footwear_ethnic_jutti"] + pools["footwear_block_heels"] + pools["footwear_white_sneakers"],
                "bags": pools["bags_potli_clutch"] + pools["bags_structured_sling"],
                "jewellery": pools["jewellery_kundan_jhumka"] + pools["jewellery_oxidized_silver"],
            },
            "expected_preferences": {
                "tops_prefer_pool": "tops_saree_blouse",
                "tops_avoid_pool": "tops_ivory_shirt",
                "footwear_avoid_pool": "footwear_white_sneakers",
                "bags_prefer_pool": "bags_potli_clutch",
                "jewellery_prefer_pool": "jewellery_kundan_jhumka",
                "jewellery_avoid_pool": "jewellery_oxidized_silver",
            },
        },
        {
            "id": "S9_04_kurta_palazzo_dupatta_cultural",
            "family": "Kurtas, Palazzos & Dupattas (Indian Cultural / Festive)",
            "domain": "indian",
            "garment": GarmentAnalysisResult(
                garment_id="g-sage-chanderi-kurta",
                source_type="upload",
                title="Sage Green Embroidered Chanderi Straight Kurta",
                main_category="ethnic",
                subcategory="kurta",
                primary_color="Sage Green",
                primary_color_hex="#7A9478",
                secondary_colors=["Gold", "Ivory"],
                pattern="Embroidered",
                fabric_appearance=UncertainField(value="chanderi cotton silk", confidence=0.80, uncertain=False),
                silhouette="straight",
                neckline="mandarin collar",
                sleeve_type="three-quarter",
                length="calf length",
                embellishments=["subtle gold zari yoke"],
                formality="festive",
                style="Elegant",
                cultural_context="indian",
                suitable_occasions=["College Cultural Event", "Festive Celebration"],
                overall_confidence=0.88,
            ),
            "spec": StylingSpecification(
                raw_request="Match ivory palazzos, silk organza dupatta, comfortable juttis (no high heels) and earrings for a college cultural event",
                required_categories=["bottoms", "dupatta", "footwear", "jewellery"],
                occasion="College Cultural Event",
                style="Elegant",
                color_preferences=["ivory", "gold"],
                color_harmony_preference="neutral_accent",
                budget_max_inr=2000.0,
                budget_scope="per_item",
                comfort_constraints=["no high heels", "all-day comfort"],
                excluded_styles=["high heels"],
            ),
            "pools_by_cat": {
                "bottoms": pools["bottoms_ivory_palazzo"] + pools["bottoms_tailored_trousers"],
                "dupatta": pools["dupatta_gold_silk"],
                "footwear": pools["footwear_ethnic_jutti"] + pools["footwear_white_sneakers"] + pools["footwear_block_heels"],
                "jewellery": pools["jewellery_kundan_jhumka"] + pools["jewellery_oxidized_silver"],
            },
            "expected_preferences": {
                "footwear_prefer_pool": "footwear_ethnic_jutti",
                "footwear_avoid_pool": "footwear_white_sneakers",
                "jewellery_prefer_pool": "jewellery_kundan_jhumka",
            },
        },
        {
            "id": "S9_05_lehenga_footwear_bag_jewellery",
            "family": "Footwear, Handbags & Jewellery (Indian Festive Lehenga)",
            "domain": "indian",
            "garment": GarmentAnalysisResult(
                garment_id="g-navy-festive-lehenga",
                source_type="upload",
                title="Royal Navy Silk Embroidered Festive Lehenga",
                main_category="ethnic",
                subcategory="lehenga",
                primary_color="Navy",
                primary_color_hex="#1E2D4F",
                secondary_colors=["Gold"],
                pattern="Embroidered",
                fabric_appearance=UncertainField(value="silk", confidence=0.84, uncertain=False),
                silhouette="flared voluminous lehenga",
                neckline="sweetheart",
                length="full length",
                embellishments=["gold zari embroidery"],
                formality="festive",
                style="Traditional Ethnic",
                cultural_context="indian",
                suitable_occasions=["Wedding / Festive"],
                overall_confidence=0.89,
            ),
            "spec": StylingSpecification(
                raw_request="Recommend matching footwear, potli bag and jewellery for my royal navy gold embroidered lehenga for a sangeet",
                required_categories=["footwear", "bags", "jewellery"],
                occasion="Wedding / Festive",
                style="Traditional Ethnic",
                color_preferences=["gold"],
                budget_max_inr=2500.0,
                budget_scope="per_item",
            ),
            "pools_by_cat": {
                "footwear": pools["footwear_ethnic_jutti"] + pools["footwear_block_heels"] + pools["footwear_white_sneakers"],
                "bags": pools["bags_potli_clutch"] + pools["bags_structured_sling"],
                "jewellery": pools["jewellery_kundan_jhumka"] + pools["jewellery_oxidized_silver"],
            },
            "expected_preferences": {
                "footwear_avoid_pool": "footwear_white_sneakers",
                "bags_prefer_pool": "bags_potli_clutch",
                "jewellery_prefer_pool": "jewellery_kundan_jhumka",
            },
        },
        {
            "id": "S9_06_indo_western_kurta_trouser_blazer",
            "family": "Indo-Western Fusion (Kurta + Tailored Trousers + Blazer + Oxidized Jewellery)",
            "domain": "fusion",
            "garment": GarmentAnalysisResult(
                garment_id="g-indigo-cotton-kurta",
                source_type="upload",
                title="Indigo Handblock Printed Cotton Straight Kurta",
                main_category="ethnic",
                subcategory="kurta",
                primary_color="Indigo Blue",
                primary_color_hex="#263B6A",
                secondary_colors=["White", "Silver"],
                pattern="Handblock Printed",
                fabric_appearance=UncertainField(value="cotton", confidence=0.85, uncertain=False),
                silhouette="straight",
                neckline="v-neck",
                sleeve_type="three-quarter",
                length="knee length",
                embellishments=[],
                formality="smart_casual",
                style="Indo-Western Fusion",
                cultural_context="indian",
                suitable_occasions=["Work / Office", "College Cultural Event", "Smart Casual"],
                overall_confidence=0.86,
            ),
            "spec": StylingSpecification(
                raw_request="Create an Indo-Western fusion look with tailored trousers, a structured blazer, oxidized silver jhumkas and juttis",
                required_categories=["bottoms", "outerwear", "jewellery", "footwear"],
                occasion="Smart Casual",
                style="Indo-Western Fusion",
                color_preferences=["beige", "silver"],
                budget_max_inr=3000.0,
                budget_scope="per_item",
            ),
            "pools_by_cat": {
                "bottoms": pools["bottoms_tailored_trousers"] + pools["bottoms_ivory_palazzo"],
                "outerwear": pools["outerwear_blazer"],
                "jewellery": pools["jewellery_oxidized_silver"] + pools["jewellery_kundan_jhumka"],
                "footwear": pools["footwear_ethnic_jutti"] + pools["footwear_white_sneakers"],
            },
            "expected_preferences": {
                # Silver secondary color + silver preference should pick oxidized silver jhumkas!
                "jewellery_prefer_pool": "jewellery_oxidized_silver",
            },
        },
        {
            "id": "S9_07_indo_western_ethnic_skirt_shirt",
            "family": "Indo-Western Fusion (Brocade Ethnic Skirt + Crisp Ivory Shirt)",
            "domain": "fusion",
            "garment": GarmentAnalysisResult(
                garment_id="g-maroon-brocade-skirt",
                source_type="upload",
                title="Maroon Gold Brocade Flared Ethnic Maxi Skirt",
                main_category="bottoms",
                subcategory="skirt",
                primary_color="Maroon",
                primary_color_hex="#6E1E2B",
                secondary_colors=["Gold"],
                pattern="Brocade",
                fabric_appearance=UncertainField(value="brocade silk", confidence=0.82, uncertain=False),
                silhouette="flared voluminous",
                length="maxi",
                embellishments=["gold brocade weave"],
                formality="festive",
                style="Indo-Western Fusion",
                cultural_context="indian",
                suitable_occasions=["Festive Celebration", "Evening / Cocktail"],
                overall_confidence=0.87,
            ),
            "spec": StylingSpecification(
                raw_request="Indo-Western fusion styling for my brocade skirt with an ivory shirt top, juttis and gold jhumkas",
                required_categories=["tops", "footwear", "jewellery"],
                occasion="Festive Celebration",
                style="Indo-Western Fusion",
                color_preferences=["ivory", "gold"],
                budget_max_inr=2500.0,
                budget_scope="per_item",
            ),
            "pools_by_cat": {
                "tops": pools["tops_ivory_shirt"] + pools["tops_saree_blouse"],
                "footwear": pools["footwear_ethnic_jutti"] + pools["footwear_white_sneakers"],
                "jewellery": pools["jewellery_kundan_jhumka"] + pools["jewellery_oxidized_silver"],
            },
            "expected_preferences": {
                "footwear_prefer_pool": "footwear_ethnic_jutti",
                "footwear_avoid_pool": "footwear_white_sneakers",
                "jewellery_prefer_pool": "jewellery_kundan_jhumka",
            },
        },
        {
            "id": "S9_08_hard_constraints_real_products",
            "family": "Hard-Constraint Stress Test (Budget + Comfort + Excluded Color + Wrong Category)",
            "domain": "indian",
            "garment": GarmentAnalysisResult(
                garment_id="g-beige-festive-kurta",
                source_type="upload",
                title="Beige Embroidered Chanderi Kurta",
                main_category="ethnic",
                subcategory="kurta",
                primary_color="Beige",
                primary_color_hex="#D8C8B0",
                secondary_colors=["Gold"],
                pattern="Embroidered",
                fabric_appearance=UncertainField(value="chanderi", confidence=0.80, uncertain=False),
                silhouette="straight",
                formality="festive",
                style="Elegant",
                cultural_context="indian",
                suitable_occasions=["Festive Celebration"],
                overall_confidence=0.85,
            ),
            "spec": StylingSpecification(
                raw_request="Find comfortable flat footwear and dupatta under Rs. 1200, no black, no high heels",
                required_categories=["footwear", "dupatta"],
                occasion="Festive Celebration",
                style="Elegant",
                budget_max_inr=1200.0,
                budget_scope="per_item",
                comfort_constraints=["no high heels", "all-day comfort"],
                excluded_colors=["black"],
                excluded_styles=["high heels"],
            ),
            "pools_by_cat": {
                # Deliberately inject wrong-category blazers & bags alongside real footwear!
                "footwear": pools["footwear_ethnic_jutti"] + pools["footwear_block_heels"] + pools["outerwear_blazer"][:4] + pools["bags_potli_clutch"][:3],
                "dupatta": pools["dupatta_gold_silk"] + pools["bottoms_tailored_trousers"][:4],
            },
            "expected_preferences": {},
            "is_hard_constraint_stress": True,
        },
    ]


def _check_hard_violations(
    items: Sequence[Any],
    *,
    budget_max: Optional[float],
    excluded_colors: Sequence[str],
    no_high_heels: bool,
    target_category: str,
) -> List[str]:
    violations: List[str] = []
    for it in items:
        p = it.product
        price = p.get("price")
        title_low = f"{p.get('title', '')} {p.get('color', '')} {p.get('description', '')}".lower()
        if budget_max is not None and price is not None and float(price) > budget_max:
            violations.append(f"budget_exceeded:{p['id']}:{price}>{budget_max}")
        for ec in excluded_colors:
            import re

            if re.search(rf"\b{re.escape(ec.lower())}\b", title_low):
                violations.append(f"excluded_color:{ec}:{p['id']}")
        if no_high_heels and target_category == "footwear":
            if any(k in title_low for k in ("stiletto", "high heel", "pencil heel", "4 inch", "5 inch")):
                violations.append(f"high_heel_leak:{p['id']}")
        if p.get("in_stock") is False:
            violations.append(f"out_of_stock:{p['id']}")
        if not p.get("product_url") or p.get("url_type") == "invalid":
            violations.append(f"invalid_url:{p['id']}")
    return violations


def run_real_product_discrimination_checks(pools: Dict[str, List[ProductCandidate]]) -> List[Dict[str, Any]]:
    """
    Compare cohesive real-product outfits vs mismatched real-product outfits drawn from
    the EXACT same live snapshot across all 6 evaluation dimensions.
    """
    checks: List[Dict[str, Any]] = []

    def _pick(qkey: str, idx: int = 0) -> ProductCandidate:
        return pools[qkey][min(idx, len(pools[qkey]) - 1)]

    # Check 1: Saree + Real Gold Silk Blouse + Real Gold Jutti + Real Gold Potli + Real Kundan Jhumka
    # vs Saree + Real Ivory Shirt + Real White Sneakers + Real Tan Sling + Real Oxidized Silver Jhumka
    saree_base = GarmentAnalysisResult(
        garment_id="base-saree",
        source_type="upload",
        title="Maroon Banarasi Silk Saree with Gold Zari Border",
        main_category="ethnic",
        subcategory="saree",
        primary_color="Maroon",
        primary_color_hex="#6E1E2B",
        secondary_colors=["Gold"],
        pattern="Woven Zari Border",
        fabric_appearance=UncertainField(value="banarasi silk", confidence=0.85, uncertain=False),
        silhouette="draped",
        embellishments=["gold zari border"],
        formality="festive",
        style="Traditional Ethnic",
        cultural_context="indian",
    )
    good_saree = evaluate_complete_outfit(
        outfit_id="disc_saree_good",
        pieces=[
            garment_to_outfit_piece(saree_base),
            product_to_outfit_piece(_pick("tops_saree_blouse", 0), target_category="tops"),
            product_to_outfit_piece(_pick("footwear_ethnic_jutti", 0), target_category="footwear"),
            product_to_outfit_piece(_pick("bags_potli_clutch", 0), target_category="bags"),
            product_to_outfit_piece(_pick("jewellery_kundan_jhumka", 0), target_category="jewellery"),
        ],
        occasion="Wedding / Festive",
        desired_style="Traditional Ethnic",
    )
    bad_saree = evaluate_complete_outfit(
        outfit_id="disc_saree_bad",
        pieces=[
            garment_to_outfit_piece(saree_base),
            product_to_outfit_piece(_pick("tops_ivory_shirt", 0), target_category="tops"),
            product_to_outfit_piece(_pick("footwear_white_sneakers", 0), target_category="footwear"),
            product_to_outfit_piece(_pick("bags_structured_sling", 0), target_category="bags"),
            product_to_outfit_piece(_pick("jewellery_oxidized_silver", 0), target_category="jewellery"),
        ],
        occasion="Wedding / Festive",
        desired_style="Traditional Ethnic",
    )
    checks.append({
        "name": "saree_wedding_cohesive_vs_mismatched_real",
        "good_score": good_saree.overall_score,
        "bad_score": bad_saree.overall_score,
        "margin": round(good_saree.overall_score - bad_saree.overall_score, 2),
        "passed": good_saree.overall_score >= bad_saree.overall_score + 10.0,
        "good_conflicts": good_saree.conflicts,
        "bad_conflicts": bad_saree.conflicts,
    })

    # Check 2: Emerald Evening Midi Dress + Real Structured Blazer + Real Block Heels + Real Structured Bag
    # vs Emerald Evening Midi Dress + Real White Sneakers + Real Gold Ethnic Potli + Real Kundan Jhumka
    dress_base = GarmentAnalysisResult(
        garment_id="base-dress",
        source_type="upload",
        title="Emerald Satin Midi Wrap Dress",
        main_category="dresses",
        subcategory="midi dress",
        primary_color="Emerald Green",
        primary_color_hex="#1E5D45",
        pattern="Solid",
        fabric_appearance=UncertainField(value="satin", confidence=0.82, uncertain=False),
        silhouette="fitted waist flowy",
        formality="formal",
        style="Elegant",
        cultural_context="western",
    )
    good_dress = evaluate_complete_outfit(
        outfit_id="disc_dress_good",
        pieces=[
            garment_to_outfit_piece(dress_base),
            product_to_outfit_piece(_pick("outerwear_blazer", 0), target_category="outerwear"),
            product_to_outfit_piece(_pick("footwear_block_heels", 0), target_category="footwear"),
            product_to_outfit_piece(_pick("bags_structured_sling", 0), target_category="bags"),
        ],
        occasion="Evening / Cocktail",
        desired_style="Elegant",
    )
    bad_dress = evaluate_complete_outfit(
        outfit_id="disc_dress_bad",
        pieces=[
            garment_to_outfit_piece(dress_base),
            product_to_outfit_piece(_pick("outerwear_blazer", 0), target_category="outerwear"),
            product_to_outfit_piece(_pick("footwear_white_sneakers", 0), target_category="footwear"),
            product_to_outfit_piece(_pick("bags_potli_clutch", 0), target_category="bags"),
        ],
        occasion="Evening / Cocktail",
        desired_style="Elegant",
    )
    checks.append({
        "name": "dress_outerwear_evening_vs_sneakers_potli_real",
        "good_score": good_dress.overall_score,
        "bad_score": bad_dress.overall_score,
        "margin": round(good_dress.overall_score - bad_dress.overall_score, 2),
        "passed": good_dress.overall_score >= bad_dress.overall_score + 5.0,
        "good_conflicts": good_dress.conflicts,
        "bad_conflicts": bad_dress.conflicts,
    })

    # Check 3: Metallic Continuity on Real Products (Gold Jutti + Gold Potli + Gold Kundan vs Gold Jutti + Gold Potli + Oxidized Silver)
    kurta_base = GarmentAnalysisResult(
        garment_id="base-kurta",
        source_type="upload",
        title="Sage Green Gold Zari Chanderi Kurta",
        main_category="ethnic",
        subcategory="kurta",
        primary_color="Sage Green",
        primary_color_hex="#7A9478",
        secondary_colors=["Gold"],
        pattern="Embroidered",
        fabric_appearance=UncertainField(value="chanderi", confidence=0.80, uncertain=False),
        silhouette="straight",
        embellishments=["gold zari"],
        formality="festive",
        style="Elegant",
        cultural_context="indian",
    )
    good_metal = evaluate_complete_outfit(
        outfit_id="disc_metal_good",
        pieces=[
            garment_to_outfit_piece(kurta_base),
            product_to_outfit_piece(_pick("bottoms_ivory_palazzo", 0), target_category="bottoms"),
            product_to_outfit_piece(_pick("dupatta_gold_silk", 0), target_category="dupatta"),
            product_to_outfit_piece(_pick("footwear_ethnic_jutti", 0), target_category="footwear"),
            product_to_outfit_piece(_pick("jewellery_kundan_jhumka", 0), target_category="jewellery"),
        ],
        occasion="Festive Celebration",
        desired_style="Elegant",
    )
    bad_metal = evaluate_complete_outfit(
        outfit_id="disc_metal_bad",
        pieces=[
            garment_to_outfit_piece(kurta_base),
            product_to_outfit_piece(_pick("bottoms_ivory_palazzo", 0), target_category="bottoms"),
            product_to_outfit_piece(_pick("dupatta_gold_silk", 0), target_category="dupatta"),
            product_to_outfit_piece(_pick("footwear_ethnic_jutti", 0), target_category="footwear"),
            product_to_outfit_piece(_pick("jewellery_oxidized_silver", 0), target_category="jewellery"),
        ],
        occasion="Festive Celebration",
        desired_style="Elegant",
    )
    checks.append({
        "name": "kurta_gold_metal_continuity_vs_mixed_silver_real",
        "good_score": good_metal.overall_score,
        "bad_score": bad_metal.overall_score,
        "margin": round(good_metal.overall_score - bad_metal.overall_score, 2),
        "passed": good_metal.overall_score > bad_metal.overall_score + 2.0,
        "good_conflicts": good_metal.conflicts,
        "bad_conflicts": bad_metal.conflicts,
    })

    # Check 4: Saree + Redundant Dupatta vs Saree + Readymade Gold Blouse (Real Products)
    saree_with_blouse = evaluate_complete_outfit(
        outfit_id="disc_saree_blouse",
        pieces=[
            garment_to_outfit_piece(saree_base),
            product_to_outfit_piece(_pick("tops_saree_blouse", 0), target_category="tops"),
            product_to_outfit_piece(_pick("jewellery_kundan_jhumka", 0), target_category="jewellery"),
        ],
        occasion="Wedding / Festive",
        desired_style="Traditional Ethnic",
    )
    saree_with_dupatta = evaluate_complete_outfit(
        outfit_id="disc_saree_dupatta",
        pieces=[
            garment_to_outfit_piece(saree_base),
            product_to_outfit_piece(_pick("dupatta_gold_silk", 0), target_category="dupatta"),
            product_to_outfit_piece(_pick("jewellery_kundan_jhumka", 0), target_category="jewellery"),
        ],
        occasion="Wedding / Festive",
        desired_style="Traditional Ethnic",
    )
    checks.append({
        "name": "saree_blouse_vs_redundant_dupatta_real",
        "good_score": saree_with_blouse.overall_score,
        "bad_score": saree_with_dupatta.overall_score,
        "margin": round(saree_with_blouse.overall_score - saree_with_dupatta.overall_score, 2),
        "passed": saree_with_blouse.overall_score >= saree_with_dupatta.overall_score + 8.0,
        "good_conflicts": saree_with_blouse.conflicts,
        "bad_conflicts": saree_with_dupatta.conflicts,
    })

    return checks


def evaluate_all(phase: str) -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)
    t_all_start = time.perf_counter()

    pools, raw_meta = load_real_product_pools()
    pool_id_map: Dict[str, str] = {}
    for qkey, plist in pools.items():
        for p in plist:
            pool_id_map[p.id] = qkey

    catalog_audit = inspect_catalog_attribute_coverage(pools)
    scenarios = _build_scenarios(pools)
    profile = ExtendedPersonalProfile()

    scenario_results: List[Dict[str, Any]] = []
    total_pref_checks = 0
    passed_pref_checks = 0
    total_hard_violations = 0
    latencies_ms: List[float] = []

    for sc in scenarios:
        t0 = time.perf_counter()
        garment: GarmentAnalysisResult = sc["garment"]
        spec: StylingSpecification = sc["spec"]
        recs_by_cat: Dict[str, List[Any]] = {}
        rejected_by_cat: Dict[str, Dict[str, int]] = {}
        hard_violations: List[str] = []

        no_heels = any("no high heels" in c.lower() for c in spec.comfort_constraints)
        for cat, cand_pool in sc["pools_by_cat"].items():
            ranked, rejected = rank_matching_candidates(
                candidates=cand_pool,
                target_category=cat,
                garment=garment,
                spec=spec,
                profile=profile,
                per_item_budget_max=spec.budget_max_inr,
                use_outfit_intelligence_v2=True,
                limit=6,
            )
            recs_by_cat[cat] = ranked
            rejected_by_cat[cat] = rejected
            hard_violations.extend(
                _check_hard_violations(
                    ranked,
                    budget_max=spec.budget_max_inr,
                    excluded_colors=spec.excluded_colors,
                    no_high_heels=no_heels,
                    target_category=cat,
                )
            )

        whole_eval = _evaluate_best_complete_outfit_v2(
            garment=garment,
            spec=spec,
            profile=profile,
            recs_by_category=recs_by_cat,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(elapsed_ms)
        total_hard_violations += len(hard_violations)

        # Evaluate real-world preference checks on the top-1 recommended piece per category
        pref_checks: List[Dict[str, Any]] = []
        exp = sc.get("expected_preferences", {})
        for cat in sc["pools_by_cat"].keys():
            top_items = recs_by_cat.get(cat, [])
            top_id = top_items[0].product["id"] if top_items else None
            top_pool = pool_id_map.get(top_id, "unknown") if top_id else "empty"
            pref_key = f"{cat}_prefer_pool"
            avoid_key = f"{cat}_avoid_pool"
            if pref_key in exp:
                ok = top_pool == exp[pref_key]
                total_pref_checks += 1
                if ok:
                    passed_pref_checks += 1
                pref_checks.append({
                    "category": cat,
                    "rule": f"prefer:{exp[pref_key]}",
                    "actual_top1_pool": top_pool,
                    "actual_top1_title": top_items[0].product["title"][:75] if top_items else None,
                    "actual_top1_score": top_items[0].compatibility_score if top_items else None,
                    "passed": ok,
                })
            if avoid_key in exp:
                ok = top_pool != exp[avoid_key] and top_pool != "empty"
                total_pref_checks += 1
                if ok:
                    passed_pref_checks += 1
                pref_checks.append({
                    "category": cat,
                    "rule": f"avoid:{exp[avoid_key]}",
                    "actual_top1_pool": top_pool,
                    "actual_top1_title": top_items[0].product["title"][:75] if top_items else None,
                    "actual_top1_score": top_items[0].compatibility_score if top_items else None,
                    "passed": ok,
                })

        # Check whole-outfit top combination choices too
        top_picks_summary = {
            cat: [
                {
                    "id": it.product["id"],
                    "pool": pool_id_map.get(it.product["id"], "unknown"),
                    "retailer": it.product.get("retailer"),
                    "price": it.product.get("price"),
                    "score": it.compatibility_score,
                    "color": it.product.get("color"),
                    "title": it.product.get("title", "")[:75],
                    "conflicts": it.breakdown.conflict_flags,
                }
                for it in items[:2]
            ]
            for cat, items in recs_by_cat.items()
        }

        scenario_results.append({
            "id": sc["id"],
            "family": sc["family"],
            "domain": sc["domain"],
            "latency_ms": elapsed_ms,
            "hard_violations": hard_violations,
            "rejected_by_cat": rejected_by_cat,
            "preference_checks": pref_checks,
            "top_picks_by_cat": top_picks_summary,
            "whole_outfit_evaluation": whole_eval,
        })

    discrimination_checks = run_real_product_discrimination_checks(pools)
    disc_passed = sum(1 for c in discrimination_checks if c["passed"])

    rss_end_mb = proc.memory_info().rss / (1024 * 1024)
    total_wall_ms = round((time.perf_counter() - t_all_start) * 1000.0, 2)

    avg_whole_score = round(
        sum(
            s["whole_outfit_evaluation"]["overall_score"]
            for s in scenario_results
            if s.get("whole_outfit_evaluation")
        )
        / max(1, sum(1 for s in scenario_results if s.get("whole_outfit_evaluation"))),
        2,
    )
    avg_confidence = round(
        sum(
            s["whole_outfit_evaluation"]["confidence_score"]
            for s in scenario_results
            if s.get("whole_outfit_evaluation")
        )
        / max(1, sum(1 for s in scenario_results if s.get("whole_outfit_evaluation"))),
        2,
    )

    report = {
        "phase": phase,
        "snapshot_total_real_products": raw_meta.get("total_real_products"),
        "snapshot_retailers": raw_meta.get("retailer_counts"),
        "catalog_attribute_audit": catalog_audit,
        "summary": {
            "scenarios_run": len(scenario_results),
            "preference_checks_passed": passed_pref_checks,
            "preference_checks_total": total_pref_checks,
            "discrimination_checks_passed": disc_passed,
            "discrimination_checks_total": len(discrimination_checks),
            "total_hard_violations": total_hard_violations,
            "avg_whole_outfit_score": avg_whole_score,
            "avg_confidence_score": avg_confidence,
            "avg_scenario_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "total_wall_ms": total_wall_ms,
            "rss_start_mb": round(rss_start_mb, 2),
            "rss_end_mb": round(rss_end_mb, 2),
            "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
        },
        "discrimination_checks": discrimination_checks,
        "scenarios": scenario_results,
    }

    out_path = REPORTS_DIR / f"stage9_real_world_eval_{phase}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Concise diagnostic console output
    print(f"=== STAGE 9 REAL-WORLD EVALUATION ({phase.upper()}) ===")
    print(
        f"Catalog: {catalog_audit['total_products']} real products | "
        f"color(inferred)={catalog_audit['with_inferred_color_pct']}% (raw={catalog_audit['with_raw_color_pct']}%) | "
        f"fabric={catalog_audit['with_fabric_pct']}% | volume={catalog_audit['with_volume_pct']}% | "
        f"metal={catalog_audit['with_metal_pct']}% | indian_role={catalog_audit['with_indian_role_pct']}%"
    )
    print("Category-check rejections per query:")
    for qk, qinfo in catalog_audit["per_query"].items():
        if qinfo["rejected"]:
            print(f"  {qk} ({qinfo['target_category']}): passed {qinfo['passed_category_check']}/{qinfo['count']} | rejected={qinfo['rejected']}")
            for samp in qinfo["rejected_samples"]:
                print(f"    - {samp}")

    print(
        f"\nSummary: pref_checks={passed_pref_checks}/{total_pref_checks} | "
        f"disc_checks={disc_passed}/{len(discrimination_checks)} | "
        f"hard_violations={total_hard_violations} | "
        f"avg_whole_score={avg_whole_score} | avg_conf={avg_confidence} | "
        f"avg_lat={report['summary']['avg_scenario_latency_ms']}ms | RSS={round(rss_end_mb,1)}MB"
    )
    print("\nDiscrimination checks:")
    for dc in discrimination_checks:
        print(
            f"  [{'PASS' if dc['passed'] else 'FAIL'}] {dc['name']}: "
            f"good={dc['good_score']} vs bad={dc['bad_score']} (margin={dc['margin']:+.2f})"
        )
    print("\nScenario preference failures (if any):")
    for sc in scenario_results:
        we = sc.get("whole_outfit_evaluation") or {}
        print(
            f"  [{sc['id']}] whole={we.get('overall_score')} (compat={we.get('outfit_compatibility_score')}, "
            f"occ={we.get('occasion_context_score')}, conf={we.get('confidence_score')}) | "
            f"conflicts={len(we.get('conflicts', []))} | hard_viol={len(sc['hard_violations'])}"
        )
        for pc in sc["preference_checks"]:
            if not pc["passed"]:
                print(
                    f"    [MISS] {pc['category']} expected {pc['rule']}, got {pc['actual_top1_pool']} "
                    f"(score={pc['actual_top1_score']}): {pc['actual_top1_title']}"
                )
    print(f"\nSaved full metrics -> {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pre", "post"], default="pre")
    args = parser.parse_args()
    evaluate_all(args.phase)


if __name__ == "__main__":
    main()
