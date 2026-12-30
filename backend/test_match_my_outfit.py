"""
Phase 9 — Comprehensive Test Suite for Match My Outfit.

All external AI & shopping provider calls are mocked so automated runs
NEVER consume real API credits.

Covers all 18 Match My Outfit scenarios:
 1. Uploaded garment analysis (beige embroidered kurta example)
 2. Digital Wardrobe garment selection (metadata & image)
 3. Multiple garment images (`additional_images`)
 4. Poor lighting & blurry image quality diagnostics + confidence dampening
 5. Multiple garments in one image detection
 6. Missing garment attributes handled safely
 7. Uncertain fabric predictions & fabricated fiber percentage stripping
 8. Conflicting user preferences resolution (`min > max`, color preferred+excluded, comfort exclusions)
 9. Missing personal profile analysis (no redundant photo requests, weight redistribution)
10. Strict budget hard-constraint filtering
11. Strict product category hard-constraint filtering
12. No available matching products (honest empty response, never fabricates products)
13. Shopping provider failure isolation
14. Gemini failure -> automatic Ollama fallback inside Match My Outfit
15. Invalid product URL filtering
16. Duplicate product merging via existing deduplication engine
17. Live user customisation & alternatives without re-uploading/re-analyzing the garment
18. Structured user feedback storage & session exclusion
"""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.ai.base import (
    AIErrorCategory,
    AIProvider,
    AIProviderError,
    AIRequest,
    AIResponse,
)
from backend.ai.model_manager import AIModelManager
from backend.app import create_app
from backend.core.config import Settings
from backend.matching.feedback_store import MatchFeedbackStore
from backend.matching.garment_analyzer import analyze_garment_for_matching
from backend.matching.intent_interpreter import interpret_styling_intent
from backend.matching.service import run_match_my_outfit
from backend.shopping.models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from backend.shopping.providers.base import BaseProductSearchProvider


def _encode_bgr_data_url(img_bgr: np.ndarray, ext: str = ".jpg") -> str:
    ok, buf = cv2.imencode(ext, img_bgr)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _make_clean_beige_garment_image() -> str:
    img = np.full((300, 260, 3), 248, dtype=np.uint8)
    # Beige kurta rectangle with subtle embroidery texture
    cv2.rectangle(img, (60, 30), (200, 270), (176, 200, 216), -1)  # BGR beige
    for y in range(60, 240, 20):
        cv2.line(img, (95, y), (165, y), (110, 155, 190), 2)
    return _encode_bgr_data_url(img)


def _make_dark_blurry_image() -> str:
    img = np.full((240, 240, 3), 24, dtype=np.uint8)
    cv2.rectangle(img, (50, 40), (190, 200), (35, 38, 42), -1)
    img = cv2.GaussianBlur(img, (21, 21), 8.0)
    return _encode_bgr_data_url(img)


def _make_multi_garment_image() -> str:
    img = np.full((300, 360, 3), 250, dtype=np.uint8)
    # Two distinct garment blobs separated clearly
    cv2.rectangle(img, (20, 40), (150, 250), (40, 60, 140), -1)
    cv2.rectangle(img, (200, 40), (340, 250), (130, 80, 40), -1)
    return _encode_bgr_data_url(img)


class _MockAIProvider(AIProvider):
    def __init__(
        self,
        name: str,
        *,
        model: str,
        responder: Any,
        configured: bool = True,
    ) -> None:
        self.provider_name = name
        self._model = model
        self._responder = responder
        self._configured = configured
        self.calls: List[AIRequest] = []

    def is_configured(self) -> bool:
        return self._configured

    def supports_images(self) -> bool:
        return True

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        return override or self._model

    def generate(self, request: AIRequest) -> AIResponse:
        self.calls.append(request)
        out = self._responder(request)
        if isinstance(out, Exception):
            raise out
        content = json.dumps(out) if isinstance(out, (dict, list)) else str(out)
        parsed = out if isinstance(out, (dict, list)) else None
        return AIResponse(
            ok=True,
            content=content,
            parsed_json=parsed,
            provider=self.provider_name,
            model=self._model,
            fallback_used=False,
            latency_ms=15,
        )

    def check_status(self) -> Dict[str, Any]:
        return {"provider": self.provider_name, "ready": self._configured, "model": self._model}


class _MockShoppingProvider(BaseProductSearchProvider):
    provider_id = "mock_hybrid"
    provider_name = "Mock Hybrid Shopping"
    is_live = True

    def __init__(self, candidates_by_keyword: Dict[str, List[ProductCandidate]], fail: bool = False) -> None:
        self._map = candidates_by_keyword
        self._fail = fail
        self.queries: List[ShoppingFilter] = []

    @property
    def is_configured(self) -> bool:
        return True

    def search_products(self, filter_params: ShoppingFilter) -> List[ProductCandidate]:
        return asyncio.run(self.asearch_with_metadata(filter_params)).candidates

    async def asearch_with_metadata(self, filter_params: ShoppingFilter) -> ProviderSearchResult:
        self.queries.append(filter_params)
        if self._fail:
            return ProviderSearchResult(
                candidates=[],
                retailer_statuses=[
                    RetailerSearchStatus(
                        retailer_id="amazon_in",
                        retailer_name="Amazon India",
                        status="error",
                        error="Upstream shopping timeout",
                        error_category="timeout",
                    )
                ],
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error="All shopping providers timed out",
                error_category="timeout",
            )

        q = (filter_params.query or "").lower()
        selected: List[ProductCandidate] = []
        for kw, items in self._map.items():
            if kw in q:
                selected.extend(items)
        return ProviderSearchResult(
            candidates=selected,
            retailer_statuses=[
                RetailerSearchStatus(
                    retailer_id="amazon_in",
                    retailer_name="Amazon India",
                    status="success" if selected else "empty",
                    product_count=len(selected),
                    query_mode="amazon_direct",
                )
            ],
            provider_id=self.provider_id,
            provider_name=self.provider_name,
        )


def _sample_kurta_ai_responder(req: AIRequest) -> Dict[str, Any]:
    if req.feature == "match_garment_analysis":
        return {
            "title": "Beige Embroidered Straight Kurta",
            "main_category": "ethnic",
            "subcategory": "kurta",
            "primary_color": "Beige",
            "secondary_colors": ["Gold"],
            "pattern": "Embroidered",
            "fabric_appearance": {
                "value": "100% pure cotton chanderi weave",  # deliberately includes % to verify sanitization!
                "confidence": 0.92,
                "uncertain": False,
            },
            "silhouette": "Straight",
            "neckline": "Mandarin notch neck",
            "sleeve_type": "Three-quarter sleeves",
            "length": "Calf-length",
            "embellishments": ["gold thread embroidery"],
            "formality": "festive",
            "style": "Elegant",
            "cultural_context": "indian",
            "suitable_occasions": ["College Cultural Event", "Festive Celebration"],
            "overall_confidence": 0.89,
            "uncertain_attributes": [],
            "multiple_garments_visible": False,
            "notes": [],
        }
    if req.feature == "match_intent_interpretation":
        return {
            "required_categories": ["footwear", "dupatta"],
            "occasion": "College Cultural Event",
            "style": "Elegant",
            "color_preferences": ["gold", "maroon"],
            "color_harmony_preference": "neutral_accent",
            "budget_min_inr": None,
            "budget_max_inr": 1500,
            "budget_scope": "per_item",
            "comfort_constraints": ["no high heels", "all-day comfort"],
            "excluded_colors": ["black"],
            "excluded_styles": ["high heels"],
            "preferred_retailers": [],
            "personalization_notes": [],
            "needs_clarification": False,
            "clarification_question": None,
        }
    return {
        "headline": "Elegant Festive Pairings for Your Beige Embroidered Kurta",
        "styling_overview": "Curated comfortable gold juttis and a refined organza dupatta under ₹1,500.",
        "color_story": "Beige paired with antique gold and maroon delivers balanced festive warmth.",
        "profile_note": "Complements your warm palette while keeping footwear comfortable all day.",
        "item_explanations": [],
    }


def _sample_products() -> Dict[str, List[ProductCandidate]]:
    return {
        "jutti": [
            # Ideal match (within budget, comfortable flat, gold, direct URL)
            ProductCandidate(
                id="prod-jutti-1",
                title="Antique Gold Embroidered Ethnic Jutti Flats for Women",
                retailer="Amazon India",
                retailer_id="amazon_in",
                category="footwear",
                product_url="https://www.amazon.in/dp/B0TESTJUTT1",
                image_url="https://m.media-amazon.com/images/I/jutti1.jpg",
                price=899.0,
                color="Gold",
                rating=4.5,
                in_stock=True,
                asin="B0TESTJUTT1",
            ),
            # Exact ASIN duplicate from second provider (must be deduplicated!)
            ProductCandidate(
                id="prod-jutti-1-dup",
                title="Antique Gold Embroidered Ethnic Jutti Flats",
                retailer="Amazon India",
                retailer_id="amazon_in",
                category="footwear",
                product_url="https://www.amazon.in/dp/B0TESTJUTT1?ref=dup",
                image_url="https://m.media-amazon.com/images/I/jutti1.jpg",
                price=899.0,
                color="Gold",
                in_stock=True,
                asin="B0TESTJUTT1",
                source_provider="serpapi_google_shopping",
            ),
            # Over budget (> 1500) -> MUST be rejected by hard budget constraint!
            ProductCandidate(
                id="prod-jutti-expensive",
                title="Designer Gold Bridal Jutti Flats",
                retailer="Westside",
                retailer_id="westside",
                category="footwear",
                product_url="https://www.westside.com/products/bridal-jutti",
                image_url="https://cdn.westside.com/jutti_exp.jpg",
                price=2499.0,
                color="Gold",
                in_stock=True,
            ),
            # Violates "no high heels" comfort constraint -> MUST be rejected!
            ProductCandidate(
                id="prod-stiletto",
                title="Gold Stiletto High Heel Party Sandals",
                retailer="Savana",
                retailer_id="savana",
                category="footwear",
                product_url="https://www.savana.com/product/stiletto-123",
                image_url="https://cdn.savana.com/heel.jpg",
                price=1199.0,
                color="Gold",
                in_stock=True,
            ),
            # Violates excluded color "black" -> MUST be rejected!
            ProductCandidate(
                id="prod-black-jutti",
                title="Black Embroidered Flat Juttis",
                retailer="Meesho",
                retailer_id="meesho",
                category="footwear",
                product_url="https://www.meesho.com/black-jutti/p/12345",
                image_url="https://images.meesho.com/black.jpg",
                price=599.0,
                color="Black",
                in_stock=True,
            ),
            # Invalid product URL -> MUST be rejected!
            ProductCandidate(
                id="prod-bad-url",
                title="Gold Festive Kolhapuri Flats",
                retailer="Meesho",
                retailer_id="meesho",
                category="footwear",
                product_url="not-a-valid-url",
                image_url="",
                price=699.0,
                color="Gold",
                in_stock=True,
            ),
            # Wrong category noise (a shirt in footwear results) -> MUST be rejected!
            ProductCandidate(
                id="prod-wrong-cat",
                title="Gold Solid Cotton Casual Shirt",
                retailer="Max Fashion",
                retailer_id="max_fashion",
                category="tops",
                product_url="https://www.maxfashion.in/in/en/p/shirt-99",
                image_url="https://cdn.maxfashion.in/shirt.jpg",
                price=799.0,
                color="Gold",
                in_stock=True,
            ),
            # Second valid footwear alternative
            ProductCandidate(
                id="prod-jutti-2",
                title="Champagne Beige Kolhapuri Flat Sandals",
                retailer="Westside",
                retailer_id="westside",
                category="footwear",
                product_url="https://www.westside.com/products/champagne-kolhapuri",
                image_url="https://cdn.westside.com/kolha.jpg",
                price=1099.0,
                color="Beige",
                rating=4.2,
                in_stock=True,
            ),
        ],
        "dupatta": [
            ProductCandidate(
                id="prod-dupatta-1",
                title="Maroon & Gold Zari Border Organza Dupatta",
                retailer="Westside",
                retailer_id="westside",
                category="accessories",
                product_url="https://www.westside.com/products/maroon-organza-dupatta",
                image_url="https://cdn.westside.com/dup1.jpg",
                price=799.0,
                color="Maroon",
                rating=4.4,
                in_stock=True,
            ),
            ProductCandidate(
                id="prod-dupatta-2",
                title="Ivory Gold Scallop Border Chanderi Dupatta",
                retailer="Amazon India",
                retailer_id="amazon_in",
                category="accessories",
                product_url="https://www.amazon.in/dp/B0TESTDUP02",
                image_url="https://m.media-amazon.com/images/I/dup2.jpg",
                price=949.0,
                color="Ivory",
                rating=4.3,
                in_stock=True,
                asin="B0TESTDUP02",
            ),
        ],
    }


class TestMatchMyOutfitEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.fb_store = MatchFeedbackStore(storage_path=Path(self.tmp_dir.name) / "feedback.json")
        self.settings = Settings(
            ai_primary_provider="gemini",
            ai_fallback_provider="ollama",
            ai_fallback_enabled=True,
            gemini_api_key="test-fake-key-1234567890",
            gemini_model="gemini-3.5-flash-lite",
            ollama_chat_model="qwen3.5:4b",
            ollama_vision_model="qwen3.5:4b",
        )
        self.gemini = _MockAIProvider("gemini", model="gemini-3.5-flash-lite", responder=_sample_kurta_ai_responder)
        self.ollama = _MockAIProvider("ollama", model="qwen3.5:4b", responder=_sample_kurta_ai_responder)
        self.manager = AIModelManager(
            settings=self.settings,
            providers={"gemini": self.gemini, "ollama": self.ollama},
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_01_uploaded_garment_analysis_and_uncertain_fabric_sanitization(self):
        ok, analysis, err, _ = analyze_garment_for_matching(
            image_data_url=_make_clean_beige_garment_image(),
            manager=self.manager,
        )
        self.assertTrue(ok, err)
        assert analysis is not None
        self.assertEqual(analysis.main_category, "ethnic")
        self.assertEqual(analysis.subcategory, "kurta")
        self.assertEqual(analysis.primary_color, "Beige")
        self.assertEqual(analysis.cultural_context, "indian")
        # Fabric % MUST be stripped and uncertainty enforced honestly!
        self.assertNotIn("100%", analysis.fabric_appearance.value or "")
        self.assertTrue(analysis.fabric_appearance.uncertain)
        self.assertLessEqual(analysis.fabric_appearance.confidence, 0.72)
        self.assertIn("fabric_appearance", analysis.uncertain_attributes)

    def test_02_wardrobe_selection_and_multiple_images(self):
        # Metadata-only Digital Wardrobe selection (no image upload required)
        ok_w, res_w, err_w, _ = analyze_garment_for_matching(
            wardrobe_item_id="w-kurta-1",
            wardrobe_item={
                "id": "w-kurta-1",
                "name": "Ivory Chikankari Kurta",
                "category": "Tops",
                "color": "Ivory",
                "occasions": ["College Cultural Event"],
            },
            manager=self.manager,
        )
        self.assertTrue(ok_w, err_w)
        assert res_w is not None
        self.assertEqual(res_w.source_type, "wardrobe")
        self.assertEqual(res_w.cultural_context, "indian")

        # Multiple garment images (`additional_images`)
        ok_m, res_m, err_m, _ = analyze_garment_for_matching(
            image_data_url=_make_clean_beige_garment_image(),
            additional_images=[_make_clean_beige_garment_image()],
            manager=self.manager,
        )
        self.assertTrue(ok_m, err_m)
        assert res_m is not None
        self.assertTrue(any("additional view" in n.lower() for n in res_m.notes))

    def test_03_poor_lighting_blurry_and_multiple_garments_detection(self):
        ok_dark, res_dark, _, _ = analyze_garment_for_matching(
            image_data_url=_make_dark_blurry_image(),
            manager=self.manager,
        )
        self.assertTrue(ok_dark)
        assert res_dark is not None and res_dark.quality is not None
        self.assertTrue(res_dark.quality.is_blurry)
        self.assertEqual(res_dark.quality.lighting_quality, "low_light")
        self.assertLessEqual(res_dark.overall_confidence, 0.6)
        self.assertIn("primary_color", res_dark.uncertain_attributes)

        ok_multi, res_multi, _, _ = analyze_garment_for_matching(
            image_data_url=_make_multi_garment_image(),
            manager=self.manager,
        )
        self.assertTrue(ok_multi)
        assert res_multi is not None and res_multi.quality is not None
        self.assertTrue(res_multi.quality.multiple_garments_detected)
        self.assertGreaterEqual(res_multi.quality.estimated_garment_regions, 2)

    def test_04_missing_garment_attributes_handled_safely(self):
        sparse_ai = _MockAIProvider(
            "gemini",
            model="gemini-3.5-flash-lite",
            responder=lambda _: {
                "title": "Minimal Top",
                "main_category": "tops",
                "primary_color": "White",
                "pattern": "Solid",
                "fabric_appearance": {"value": None, "confidence": 0.0, "uncertain": True},
                "formality": "casual",
                "style": "Minimalist",
                "cultural_context": "western",
                "overall_confidence": 0.65,
            },
        )
        mgr = AIModelManager(settings=self.settings, providers={"gemini": sparse_ai, "ollama": self.ollama})
        ok, res, _, _ = analyze_garment_for_matching(
            image_data_url=_make_clean_beige_garment_image(),
            manager=mgr,
        )
        self.assertTrue(ok)
        assert res is not None
        self.assertIsNone(res.neckline)
        self.assertIsNone(res.sleeve_type)
        self.assertIsNone(res.fabric_appearance.value)
        self.assertTrue(res.fabric_appearance.uncertain)

    def test_05_conflicting_user_preferences_resolved_cleanly(self):
        spec = interpret_styling_intent(
            user_request="Find shoes under ₹1,500, avoid high heels and avoid black",
            customizations={
                "budget_min_inr": 2000,
                "budget_max_inr": 1000,
                "color_preferences": ["black", "gold"],
                "excluded_colors": ["black"],
            },
            use_ai=False,
        )
        self.assertEqual(spec.budget_min_inr, 1000.0)
        self.assertEqual(spec.budget_max_inr, 2000.0)
        self.assertNotIn("black", [c.lower() for c in spec.color_preferences])
        self.assertIn("gold", [c.lower() for c in spec.color_preferences])
        self.assertGreaterEqual(len(spec.conflict_notes), 2)

    def test_06_full_pipeline_hard_constraints_dedupe_and_customization_without_restart(self):
        shop = _MockShoppingProvider(_sample_products())
        res = asyncio.run(
            run_match_my_outfit(
                image_data_url=_make_clean_beige_garment_image(),
                styling_request=(
                    "Find matching shoes and a dupatta for a college cultural event. "
                    "I prefer elegant styling and a budget under ₹1,500."
                ),
                raw_user_context=None,  # Missing profile analysis!
                manager=self.manager,
                provider_override=shop,
                feedback_store=self.fb_store,
            )
        )
        self.assertTrue(res.ok)
        self.assertFalse(res.profile_summary["profile_available"])
        self.assertFalse(res.profile_summary["additional_photos_required"])

        footwear_ids = [item.product["id"] for item in res.recommendations_by_category["footwear"]]
        dupatta_ids = [item.product["id"] for item in res.recommendations_by_category["dupatta"]]

        # Verify deduplication, budget, comfort, excluded color, invalid URL & category hard constraints
        self.assertIn("prod-jutti-1", footwear_ids)
        self.assertNotIn("prod-jutti-1-dup", footwear_ids)      # ASIN deduplicated!
        self.assertNotIn("prod-jutti-expensive", footwear_ids)   # Over ₹1,500 rejected!
        self.assertNotIn("prod-stiletto", footwear_ids)          # High heel rejected!
        self.assertNotIn("prod-black-jutti", footwear_ids)       # Excluded black rejected!
        self.assertNotIn("prod-bad-url", footwear_ids)           # Invalid URL rejected!
        self.assertNotIn("prod-wrong-cat", footwear_ids)         # Wrong category rejected!
        self.assertEqual(len(dupatta_ids), 2)

        # Now customise preferences using session_id WITHOUT re-uploading or re-running garment vision!
        vision_calls_before = sum(1 for c in self.gemini.calls if c.feature == "match_garment_analysis")
        res2 = asyncio.run(
            run_match_my_outfit(
                session_id=res.session_id,
                styling_request="Keep matching shoes only under ₹950",
                customizations={"required_categories": ["footwear"], "budget_max_inr": 950},
                manager=self.manager,
                provider_override=shop,
                feedback_store=self.fb_store,
            )
        )
        vision_calls_after = sum(1 for c in self.gemini.calls if c.feature == "match_garment_analysis")
        self.assertEqual(vision_calls_before, vision_calls_after)
        self.assertTrue(res2.ok)
        self.assertEqual(list(res2.recommendations_by_category.keys()), ["footwear"])
        for item in res2.all_recommendations:
            self.assertLessEqual(item.product["price"], 950.0)

    def test_07_no_matching_products_and_shopping_provider_failure_never_fabricates(self):
        empty_shop = _MockShoppingProvider({})
        res_empty = asyncio.run(
            run_match_my_outfit(
                image_data_url=_make_clean_beige_garment_image(),
                styling_request="Find matching shoes under ₹1,500",
                manager=self.manager,
                provider_override=empty_shop,
                feedback_store=self.fb_store,
            )
        )
        self.assertTrue(res_empty.ok)
        self.assertEqual(len(res_empty.all_recommendations), 0)

        failing_shop = _MockShoppingProvider({}, fail=True)
        res_fail = asyncio.run(
            run_match_my_outfit(
                image_data_url=_make_clean_beige_garment_image(),
                styling_request="Find matching shoes under ₹1,500",
                manager=self.manager,
                provider_override=failing_shop,
                feedback_store=self.fb_store,
            )
        )
        self.assertTrue(res_fail.ok)
        self.assertEqual(len(res_fail.all_recommendations), 0)
        self.assertTrue(len(res_fail.ai_metadata["retrieval_errors"]) > 0)

    def test_08_gemini_timeout_activates_ollama_fallback_in_matching(self):
        timeout_gemini = _MockAIProvider(
            "gemini",
            model="gemini-3.5-flash-lite",
            responder=lambda _: AIProviderError(
                "Gemini timed out",
                provider="gemini",
                category=AIErrorCategory.TIMEOUT,
                error_code="GEMINI_TIMEOUT",
                status_code=504,
                retryable=False,
            ),
        )
        mgr = AIModelManager(
            settings=self.settings,
            providers={"gemini": timeout_gemini, "ollama": self.ollama},
        )
        shop = _MockShoppingProvider(_sample_products())
        res = asyncio.run(
            run_match_my_outfit(
                image_data_url=_make_clean_beige_garment_image(),
                styling_request="Find matching shoes and a dupatta under ₹1,500",
                manager=mgr,
                provider_override=shop,
                feedback_store=self.fb_store,
            )
        )
        self.assertTrue(res.ok)
        assert res.garment_analysis is not None
        self.assertEqual(res.garment_analysis.provider, "ollama")
        self.assertTrue(res.garment_analysis.fallback_used)
        self.assertGreater(len(res.all_recommendations), 0)

    def test_09_feedback_storage_and_session_exclusion_via_fastapi(self):
        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                r_like = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": "sess-fb-1",
                        "product_id": "prod-jutti-1",
                        "product_title": "Antique Gold Jutti",
                        "target_category": "footwear",
                        "retailer_id": "amazon_in",
                        "feedback_type": "like",
                        "compatibility_score": 92,
                    },
                )
                self.assertEqual(r_like.status_code, 200)
                self.assertTrue(r_like.json()["ok"])

                r_dislike = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": "sess-fb-1",
                        "product_id": "prod-jutti-2",
                        "product_title": "Champagne Kolhapuri",
                        "target_category": "footwear",
                        "retailer_id": "westside",
                        "feedback_type": "fit_comfort_mismatch",
                        "reason_note": "Too narrow",
                    },
                )
                self.assertEqual(r_dislike.status_code, 200)

                r_list = client.get("/api/match/feedback?session_id=sess-fb-1")
                self.assertEqual(r_list.status_code, 200)
                body = r_list.json()
                self.assertEqual(len(body["feedback"]), 2)
                self.assertEqual(body["summary"]["by_type"]["like"], 1)
                self.assertEqual(body["summary"]["by_type"]["fit_comfort_mismatch"], 1)

        # Verify negative feedback automatically excludes prod-jutti-2 on subsequent match in same session
        exclusions = self.fb_store.get_session_exclusions("sess-fb-1")
        self.assertIn("prod-jutti-2", exclusions)
        self.assertNotIn("prod-jutti-1", exclusions)

    def test_10_feedback_feature_snapshot_backward_compatibility_and_auto_enrichment(self):
        # 1. Pre-seed a legacy record (no feature_snapshot key) to ensure full backward compatibility
        legacy_path = self.fb_store.storage_path
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.write_text(
            json.dumps(
                [
                    {
                        "feedback_id": "fb-legacy001",
                        "session_id": "sess-legacy",
                        "user_id": "guest",
                        "product_id": "prod-old-1",
                        "product_title": "Legacy Item",
                        "target_category": "footwear",
                        "retailer_id": "amazon_in",
                        "feedback_type": "like",
                        "compatibility_score": 85,
                        "created_at": "2026-01-01T00:00:00+00:00",
                    }
                ]
            ),
            encoding="utf-8",
        )
        listed_legacy = self.fb_store.list_feedback(session_id="sess-legacy")
        self.assertEqual(len(listed_legacy), 1)
        self.assertEqual(listed_legacy[0]["product_id"], "prod-old-1")

        # 2. Run Match My Outfit so session feature snapshots are populated automatically
        shop = _MockShoppingProvider(_sample_products())
        match_res = asyncio.run(
            run_match_my_outfit(
                image_data_url=_make_clean_beige_garment_image(),
                styling_request="Find matching shoes and a dupatta under ₹1,500",
                manager=self.manager,
                provider_override=shop,
                feedback_store=self.fb_store,
            )
        )
        self.assertTrue(match_res.ok)
        top_item = match_res.recommendations_by_category["footwear"][0]

        app = create_app(settings=self.settings, ai_manager=self.manager)
        with TestClient(app) as client:
            with patch("backend.api.matching.get_feedback_store", return_value=self.fb_store):
                # 2a. Legacy-style POST (omits feature_snapshot) -> auto-enriched from session cache
                r_auto = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": match_res.session_id,
                        "product_id": top_item.product["id"],
                        "product_title": top_item.product["title"],
                        "target_category": "footwear",
                        "retailer_id": top_item.product.get("retailer_id"),
                        "feedback_type": "like",
                        "compatibility_score": top_item.compatibility_score,
                    },
                )
                self.assertEqual(r_auto.status_code, 200)
                snap_auto = r_auto.json()["feedback"]["feature_snapshot"]
                self.assertIsNotNone(snap_auto)
                self.assertFalse(snap_auto["is_synthetic"])
                for dim in (
                    "color_harmony",
                    "style_compatibility",
                    "occasion_compatibility",
                    "visual_compatibility",
                    "personal_profile_fit",
                    "user_preferences",
                    "budget_availability",
                ):
                    self.assertIsNotNone(snap_auto[dim])
                self.assertEqual(snap_auto["ranking_model_version"], "outfit_intelligence_v2")

                # 2b. Explicit client-supplied feature_snapshot
                r_explicit = client.post(
                    "/api/match/feedback",
                    json={
                        "session_id": "sess-explicit",
                        "product_id": "prod-exp-1",
                        "product_title": "Explicit Snapshot Item",
                        "target_category": "dupatta",
                        "feedback_type": "color_style_unsuitable",
                        "feature_snapshot": {
                            "color_harmony": 61.5,
                            "style_compatibility": 72.0,
                            "occasion_compatibility": 80.0,
                            "visual_compatibility": 68.0,
                            "personal_profile_fit": 70.0,
                            "user_preferences": 65.0,
                            "budget_availability": 88.0,
                            "rank_position": 2,
                        },
                    },
                )
                self.assertEqual(r_explicit.status_code, 200)
                snap_exp = r_explicit.json()["feedback"]["feature_snapshot"]
                self.assertEqual(snap_exp["color_harmony"], 61.5)
                self.assertEqual(snap_exp["rank_position"], 2)

                # 2c. Summary reports trainable count & keeps LTR promotion gate False (<300)
                r_list = client.get("/api/match/feedback")
                summary = r_list.json()["summary"]
                self.assertEqual(summary["total_feedback"], 3)
                self.assertEqual(summary["trainable_with_feature_snapshot"], 2)
                self.assertFalse(summary["meets_ltr_minimum_threshold"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
