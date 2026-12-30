"""
Stage 9 — Real-World Fashion Intelligence, Complete Outfit Options & Structured Feedback Tests.

Uses ONLY genuine real-product snapshots (`stage9_real_products_snapshot.json`) and temporary
isolated feedback stores (never writes test records into production `feedback.json`).
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.ai.base import AIProvider, AIProviderError, AIRequest, AIResponse
from backend.ai.model_manager import AIModelManager
from backend.app import create_app
from backend.core.config import Settings
from backend.matching.compatibility_engine import (
    garment_to_outfit_piece,
    product_to_outfit_piece,
    rank_matching_candidates,
)
from backend.matching.feedback_store import MatchFeedbackStore, VALID_FEEDBACK_TYPES
from backend.matching.intent_interpreter import infer_complete_outfit_categories
from backend.matching.models import GarmentAnalysisResult, StylingSpecification, UncertainField
from backend.matching.profile_context import ExtendedPersonalProfile
from backend.matching.retriever import build_category_search_query
from backend.matching.service import run_match_my_outfit
from backend.ml.compatibility.outfit_intelligence import (
    evaluate_complete_outfit,
    extract_real_product_attributes,
    infer_formality,
)
from backend.ml.inference.ml_feature_flags import get_ml_feature_flags
from backend.shopping.models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from backend.shopping.providers.base import BaseProductSearchProvider

SNAPSHOT_PATH = Path("backend/ml/evaluation/reports/stage9_real_products_snapshot.json")


def _load_real_snapshot_pools() -> Dict[str, List[ProductCandidate]]:
    raw = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    pools: Dict[str, List[ProductCandidate]] = {}
    for key, qdata in raw.get("queries", {}).items():
        pools[key] = [
            ProductCandidate(
                id=str(p["id"]),
                title=str(p["title"]),
                retailer=str(p["retailer"]),
                retailer_id=str(p["retailer_id"]),
                category=p.get("category"),
                product_url=str(p["product_url"]),
                image_url=p.get("image_url") or "",
                price=p.get("price"),
                color=p.get("color"),
                color_hex=p.get("color_hex"),
                brand=p.get("brand"),
                description=p.get("description"),
                in_stock=p.get("in_stock", True),
                rating=p.get("rating"),
                url_type=str(p.get("url_type") or "unknown"),
                source_provider=str(p.get("source_provider") or "snapshot"),
            )
            for p in qdata.get("products", [])
        ]
    return pools


class _SnapshotProvider(BaseProductSearchProvider):
    provider_id = "stage9_real_snapshot"
    provider_name = "Stage 9 Real Shopping Snapshot"
    is_live = False

    def __init__(self, cat_pools: Dict[str, List[ProductCandidate]]) -> None:
        self._cat_pools = cat_pools

    def is_configured(self) -> bool:
        return True

    def search_products(self, filters: ShoppingFilter) -> List[ProductCandidate]:
        return list(self._cat_pools.get(filters.category, []))

    def search(self, filters: ShoppingFilter) -> List[ProductCandidate]:
        return self.search_products(filters)

    async def asearch_with_metadata(self, filters: ShoppingFilter) -> ProviderSearchResult:
        q = (filters.query or "").lower()
        # Match by category or dupatta keyword
        if "dupatta" in q and "dupatta" in self._cat_pools:
            cands = list(self._cat_pools["dupatta"])
        else:
            cands = list(self._cat_pools.get(filters.category, []))
        return ProviderSearchResult(
            candidates=cands,
            retailer_statuses=[
                RetailerSearchStatus(
                    retailer_id="amazon_in",
                    retailer_name="Amazon India",
                    status="success",
                    product_count=len(cands),
                )
            ],
            provider_id=self.provider_id,
            provider_name=self.provider_name,
        )


class _StubAIProvider(AIProvider):
    def __init__(self, name: str = "gemini") -> None:
        self.provider_name = name

    def is_configured(self) -> bool:
        return True

    def supports_images(self) -> bool:
        return True

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        return override or "stub-model"

    def check_status(self) -> Dict[str, object]:
        return {"provider": self.provider_name, "ready": True, "model": "stub-model"}

    def generate(self, request: AIRequest) -> AIResponse:
        return AIResponse(
            ok=True,
            provider=self.provider_name,
            model="stub-model",
            content="{}",
            parsed_json={},
            fallback_used=False,
            latency_ms=5,
        )


class TestStage9RealWorldFashionIntelligence(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert SNAPSHOT_PATH.exists(), f"Missing real product snapshot at {SNAPSHOT_PATH}"
        cls.pools = _load_real_snapshot_pools()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.fb_store = MatchFeedbackStore(storage_path=Path(self._tmp.name) / "feedback.json")
        self.settings = Settings(
            gemini_api_key="test-key",
            gemini_model="gemini-3.5-flash-lite",
            ollama_model="qwen3.5:4b",
        )
        self.manager = AIModelManager(
            settings=self.settings,
            providers={"gemini": _StubAIProvider("gemini"), "ollama": _StubAIProvider("ollama")},
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_stage8_feature_flags_strictly_preserved(self) -> None:
        flags = get_ml_feature_flags()
        self.assertTrue(flags.outfit_intelligence_v2_enabled)
        self.assertFalse(flags.model1_detector_enabled)
        self.assertFalse(flags.model2_visual_matcher_enabled)
        self.assertFalse(flags.model2_projection_head_enabled)
        self.assertFalse(flags.model3_ranker_enabled)

    def test_02_real_product_attribute_extraction_and_formality_calibration(self) -> None:
        # Check real titles from snapshot (no synthetic titles)
        blouse = self.pools["tops_saree_blouse"][0]
        blouse_piece = product_to_outfit_piece(blouse, target_category="tops")
        blouse_form, _ = infer_formality(blouse_piece)
        self.assertEqual(blouse_form, "festive")
        self.assertIsNotNone(blouse_piece.fabric)

        ox_jhumka = self.pools["jewellery_oxidized_silver"][0]
        ox_piece = product_to_outfit_piece(ox_jhumka, target_category="jewellery")
        ox_form, _ = infer_formality(ox_piece)
        self.assertEqual(ox_form, "smart_casual")
        self.assertEqual(ox_piece.color, "Silver")

        # Real Meesho spelling 'Orgenza' + 'Sequance' handled honestly
        attrs = extract_real_product_attributes(
            title="Dyed Orgenza Dupatta With Sequance Lace",
            category="dupatta",
        )
        self.assertEqual(attrs["fabric"], "orgenza")
        self.assertEqual(attrs["cultural_context"], "indian")

    def test_03_saree_complete_outfit_categories_and_blouse_query_no_redundant_dupatta(self) -> None:
        saree = GarmentAnalysisResult(
            garment_id="g-saree-1",
            source_type="upload",
            title="Maroon Banarasi Silk Saree with Gold Zari Border",
            main_category="ethnic",
            subcategory="saree",
            primary_color="Maroon",
            secondary_colors=["Gold"],
            formality="festive",
            style="Traditional Ethnic",
            cultural_context="indian",
        )
        cats = infer_complete_outfit_categories(saree)
        self.assertNotIn("dupatta", cats)
        self.assertIn("tops", cats)
        self.assertIn("jewellery", cats)

        spec = StylingSpecification(
            raw_request="Complete saree look",
            required_categories=cats,
            occasion="Wedding / Festive",
            style="Traditional Ethnic",
        )
        q_blouse = build_category_search_query(target_category="tops", garment=saree, spec=spec)
        self.assertIn("saree blouse", q_blouse.lower())

    def test_04_western_dress_outerwear_rejects_indian_potli_in_favor_of_structured_bag(self) -> None:
        dress = GarmentAnalysisResult(
            garment_id="g-dress-1",
            source_type="upload",
            title="Emerald Green Satin Midi Wrap Dress",
            main_category="dresses",
            subcategory="midi dress",
            primary_color="Emerald Green",
            primary_color_hex="#1E5D45",
            pattern="Solid",
            fabric_appearance=UncertainField(value="satin", confidence=0.85, uncertain=False),
            silhouette="fitted waist flowy",
            formality="formal",
            style="Elegant",
            cultural_context="western",
        )
        spec = StylingSpecification(
            raw_request="Match blazer, heels and bag for evening dinner",
            required_categories=["outerwear", "footwear", "bags"],
            occasion="Evening / Cocktail",
            style="Elegant",
            budget_max_inr=3500.0,
        )
        bag_pool = self.pools["bags_structured_sling"] + self.pools["bags_potli_clutch"]
        ranked_bags, _ = rank_matching_candidates(
            candidates=bag_pool,
            target_category="bags",
            garment=dress,
            spec=spec,
            profile=ExtendedPersonalProfile(),
            per_item_budget_max=3500.0,
            use_outfit_intelligence_v2=True,
            limit=5,
        )
        self.assertGreater(len(ranked_bags), 0)
        top_bag_title = ranked_bags[0].product["title"].lower()
        self.assertNotIn("potli", top_bag_title)

    def test_05_real_product_e2e_returns_multiple_curated_outfits_and_preserves_feedback_snapshots(self) -> None:
        saree_dict = GarmentAnalysisResult(
            garment_id="g-saree-e2e",
            source_type="upload",
            title="Deep Maroon Banarasi Silk Saree with Gold Zari Border",
            main_category="ethnic",
            subcategory="saree",
            primary_color="Maroon",
            primary_color_hex="#6E1E2B",
            secondary_colors=["Gold"],
            pattern="Woven Zari Border",
            fabric_appearance=UncertainField(value="banarasi silk", confidence=0.85, uncertain=False),
            embellishments=["gold zari border"],
            formality="festive",
            style="Traditional Ethnic",
            cultural_context="indian",
        ).to_dict()

        provider = _SnapshotProvider(
            {
                "tops": self.pools["tops_saree_blouse"],
                "footwear": self.pools["footwear_ethnic_jutti"],
                "bags": self.pools["bags_potli_clutch"],
                "jewellery": self.pools["jewellery_kundan_jhumka"],
            }
        )

        res = asyncio.run(
            run_match_my_outfit(
                garment_analysis_override=saree_dict,
                styling_request="Complete wedding outfit for my maroon Banarasi saree under Rs 2500",
                customizations={
                    "required_categories": ["tops", "footwear", "bags", "jewellery"],
                    "occasion": "Wedding / Festive",
                    "style": "Traditional Ethnic",
                    "budget_max_inr": 2500,
                },
                use_ai_presentation=False,
                manager=self.manager,
                provider_override=provider,
                feedback_store=self.fb_store,
            )
        )
        self.assertTrue(res.ok)
        self.assertIsNotNone(res.whole_outfit_evaluation)
        self.assertGreaterEqual(len(res.recommended_outfits), 2)
        first_outfit = res.recommended_outfits[0]
        self.assertIn("pattern_coordination_score", first_outfit)
        self.assertIn("footwear_accessory_score", first_outfit)
        self.assertIn("outfit_id", first_outfit)

        # Now test ALL Stage 9 structured feedback endpoints via FastAPI TestClient
        app = create_app(settings=self.settings, ai_manager=self.manager)
        first_item = res.all_recommendations[0]
        second_item = res.all_recommendations[1]

        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                # 1. Choose preferred outfit (auto-enriches outfit_snapshot from session cache!)
                r_pref = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": res.session_id,
                        "product_id": first_item.product["id"],
                        "product_title": first_outfit["label"],
                        "target_category": "complete_outfit",
                        "feedback_type": "choose_preferred_outfit",
                        "outfit_id": first_outfit["outfit_id"],
                        "selected_product_ids": [p["product_id"] for p in first_outfit["recommended_combination"]],
                        "compatibility_score": int(round(first_outfit["overall_score"])),
                        "metadata": {"compared_outfit_ids": [o["outfit_id"] for o in res.recommended_outfits]},
                    },
                )
                self.assertEqual(r_pref.status_code, 200)
                pref_rec = r_pref.json()["feedback"]
                self.assertEqual(pref_rec["feedback_type"], "choose_preferred_outfit")
                self.assertIsNotNone(pref_rec.get("outfit_snapshot"))
                self.assertEqual(pref_rec["outfit_snapshot"]["outfit_id"], first_outfit["outfit_id"])

                # 2. Save outfit
                r_save = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": res.session_id,
                        "product_id": first_item.product["id"],
                        "product_title": first_outfit["label"],
                        "target_category": "complete_outfit",
                        "feedback_type": "save_outfit",
                        "outfit_id": first_outfit["outfit_id"],
                        "selected_product_ids": [p["product_id"] for p in first_outfit["recommended_combination"]],
                    },
                )
                self.assertEqual(r_save.status_code, 200)
                self.assertIsNotNone(r_save.json()["feedback"].get("outfit_snapshot"))

                # 3. Reject recommendation with optional reason -> excludes from session
                r_rej = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": res.session_id,
                        "product_id": second_item.product["id"],
                        "product_title": second_item.product["title"],
                        "target_category": second_item.target_category,
                        "feedback_type": "reject_recommendation",
                        "rejection_reason": "Wrong colour for daytime",
                    },
                )
                self.assertEqual(r_rej.status_code, 200)
                rej_rec = r_rej.json()["feedback"]
                self.assertEqual(rej_rec["reason_note"], "Wrong colour for daytime")
                self.assertIsNotNone(rej_rec.get("feature_snapshot"))

                # 4. Request alternatives
                r_alt = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": res.session_id,
                        "product_id": first_item.product["id"],
                        "product_title": first_item.product["title"],
                        "target_category": first_item.target_category,
                        "feedback_type": "request_alternatives",
                        "outfit_id": first_outfit["outfit_id"],
                    },
                )
                self.assertEqual(r_alt.status_code, 200)

                # Verify exclusions & summary
                exclusions = self.fb_store.get_session_exclusions(res.session_id)
                self.assertIn(second_item.product["id"], exclusions)

                r_list = client.get(f"/api/match/feedback?session_id={res.session_id}")
                summary = r_list.json()["summary"]
                self.assertEqual(summary["total_feedback"], 4)
                self.assertEqual(summary["by_type"]["choose_preferred_outfit"], 1)
                self.assertEqual(summary["by_type"]["save_outfit"], 1)
                self.assertEqual(summary["by_type"]["reject_recommendation"], 1)
                self.assertEqual(summary["by_type"]["request_alternatives"], 1)
                self.assertGreaterEqual(summary["with_outfit_snapshot"], 3)
                self.assertFalse(summary["meets_ltr_minimum_threshold"])

        # Verify all expected Stage 9 feedback types exist in VALID_FEEDBACK_TYPES
        for expected_ft in (
            "like",
            "dislike",
            "save_outfit",
            "choose_preferred_outfit",
            "request_alternatives",
            "reject_recommendation",
        ):
            self.assertIn(expected_ft, VALID_FEEDBACK_TYPES)

    def test_06_fallback_to_baseline_7dim_v1_preserved(self) -> None:
        with patch.dict(os.environ, {"ML_OUTFIT_INTELLIGENCE_V2_ENABLED": "false"}):
            flags = get_ml_feature_flags()
            self.assertFalse(flags.outfit_intelligence_v2_enabled)
            kurta = GarmentAnalysisResult(
                garment_id="g-kurta-fb",
                source_type="upload",
                title="Sage Green Chanderi Kurta",
                main_category="ethnic",
                subcategory="kurta",
                primary_color="Sage Green",
                cultural_context="indian",
            )
            spec = StylingSpecification(
                raw_request="Match juttis under 2000",
                required_categories=["footwear"],
                budget_max_inr=2000.0,
            )
            ranked, _ = rank_matching_candidates(
                candidates=self.pools["footwear_ethnic_jutti"],
                target_category="footwear",
                garment=kurta,
                spec=spec,
                profile=ExtendedPersonalProfile(),
                per_item_budget_max=2000.0,
                limit=4,
            )
            self.assertGreater(len(ranked), 0)
            self.assertEqual(ranked[0].breakdown.engine_version, "baseline_7dim_v1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
