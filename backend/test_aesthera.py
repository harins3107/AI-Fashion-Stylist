"""
Automated Test Suite for AESTHÉRA Visual Fashion Intelligence Module.

Verifies:
1. Trained Kaggle adapter checkpoint (`backend/models/aesthera_fashion_adapter.pt`) exists,
   loads cleanly, and beats zero-shot baseline on held-out metrics (especially Indian wear).
2. SegFormer-B2 + CIELAB colour clustering + Marqo-FashionSigLIP + Kaggle adapter end-to-end
   segmentation on a real full-body test image.
3. Budget-aware 3-route outfit builder (`closest`, `smart_budget`, `your_version`, and `null`
   when over budget).
4. AI Stylist explanation engine (`explain_analyzed_look` and `explain_recreated_outfits`)
   with mocked AIModelManager (zero real API credits consumed).
5. FastAPI endpoints (`/api/aesthera/status`, `/api/aesthera/analyze`, `/api/aesthera/recommend`).
"""

from __future__ import annotations

import base64
import json
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.aesthera.explainer import explain_analyzed_look, explain_recreated_outfits
from backend.aesthera.search import (
    _build_search_queries,
    _map_to_shopping_category,
    _search_candidates_for_piece,
    build_outfit_route,
    qualitative_match_label,
    run_aesthera_recommendation,
)
from backend.aesthera.vision import (
    ADAPTER_CKPT_PATH,
    compute_lab_distance,
    extract_dominant_colour_lab,
    extract_thumbnail_garment_colour,
    get_aesthera_vision_engine,
)
from backend.ai.base import AIProvider, AIRequest, AIResponse
from backend.ai.model_manager import AIModelManager
from backend.app import create_app
from backend.core.config import Settings
from backend.shopping.models import ProductCandidate, ProviderSearchResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STANDING_IMG = PROJECT_ROOT / "backend" / "test_images" / "body" / "standing_sample.jpg"


class _MockExplainerProvider(AIProvider):
    provider_name = "gemini"

    def is_configured(self) -> bool:
        return True

    def get_model_name(self, *args, **kwargs) -> str:
        return "mock-gemini-3.8-flash"

    def supports_images(self) -> bool:
        return True

    def check_status(self):
        return {"reachable": True, "ready": True, "model": "mock-gemini-3.8-flash"}

    def generate(self, request: AIRequest) -> AIResponse:
        if request.feature == "aesthera_look_explanation":
            payload = {
                "headline": "Relaxed Everyday Streetwear Look",
                "summary": "This look pairs clean casual separates with balanced neutral tones and comfortable proportions.",
                "aesthetic_notes": [
                    "Clean relaxed silhouette",
                    "Balanced contrast between upper and lower garments",
                    "Versatile everyday footwear anchor",
                ],
            }
        else:
            payload = {
                "overall_summary": "AESTHÉRA recreated your inspiration with live Indian retailer pieces visually matched via FashionSigLIP.",
                "route_explanations": {
                    "closest": "Closest Match selects the highest visually aligned pieces across every detected garment slot.",
                    "smart_budget": "Smart Budget trims cost on secondary items while preserving the core silhouette within your INR cap.",
                    "your_version": "Your Version adapts the outfit to your casual preference without exceeding your budget.",
                },
                "piece_explanations": {
                    "p-top-1": "Strong silhouette and tonal match to the segmented upper garment.",
                    "p-bot-1": "Matches the tailored drape and clean neutral base of the detected trousers.",
                },
                "styling_tips": [
                    "Keep footwear streamlined to preserve clean leg proportions.",
                    "Layer with a tonal watch or minimal bag for visual cohesion.",
                ],
            }
        return AIResponse(
            ok=True,
            content=json.dumps(payload),
            provider="gemini",
            model="mock-gemini-3.8-flash",
        )


class TestAestheraPipeline(unittest.TestCase):
    def test_01_trained_kaggle_adapter_checkpoint_and_metrics(self):
        self.assertTrue(ADAPTER_CKPT_PATH.exists(), f"Missing trained checkpoint: {ADAPTER_CKPT_PATH}")
        metrics_file = PROJECT_ROOT / "reports" / "aesthera" / "evaluation_metrics.json"
        self.assertTrue(metrics_file.exists(), "Evaluation metrics report must exist")
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        zs = data["held_out_test"]["zero_shot_baseline"]
        ad = data["held_out_test"]["tuned_adapter"]
        self.assertGreater(ad["category_accuracy"], zs["category_accuracy"])
        self.assertGreater(ad["category_macro_f1"], zs["category_macro_f1"])
        self.assertGreaterEqual(ad["indian_wear_accuracy"], 0.90)
        self.assertGreaterEqual(ad["indian_binary_f1"], 0.95)
        self.assertGreaterEqual(ad["pattern_accuracy"], 0.84)
        self.assertGreater(ad["contrastive_style_retrieval_r1"], zs["raw_siglip_retrieval_r1"])
        self.assertLessEqual(ad.get("formal_as_sports_fp_rate", 0.0), 0.05)
        self.assertGreaterEqual(data["held_out_test"]["per_class_f1"].get("jewellery", 0.0), 0.90)

    def test_02_budget_aware_three_route_outfit_builder(self):
        groups = [
            [
                {"id": "t1", "price": 2500.0, "closest": 0.90, "yours": 0.80},
                {"id": "t2", "price": 900.0, "closest": 0.78, "yours": 0.88},
            ],
            [
                {"id": "b1", "price": 2200.0, "closest": 0.85, "yours": 0.75},
                {"id": "b2", "price": 1000.0, "closest": 0.72, "yours": 0.82},
            ],
        ]
        closest = build_outfit_route(groups, "closest", budget_inr=None)
        smart = build_outfit_route(groups, "closest", budget_inr=2500.0)
        yours = build_outfit_route(groups, "yours", budget_inr=2500.0)
        impossible = build_outfit_route(groups, "closest", budget_inr=500.0)

        self.assertIsNotNone(closest)
        self.assertEqual(closest["total"], 4700.0)
        self.assertIsNotNone(smart)
        self.assertLessEqual(smart["total"], 2500.0)
        self.assertIsNotNone(yours)
        self.assertEqual([i["id"] for i in yours["items"]], ["t2", "b2"])
        self.assertIsNone(impossible)

    def test_03_qualitative_match_labels_never_percentage(self):
        for sim in (0.85, 0.62, 0.48, 0.20):
            lbl = qualitative_match_label(sim, verdict="verified_match")
            self.assertNotIn("%", lbl)
            self.assertIn(lbl, {"Close Match", "Strong Match", "Good Match", "Style Alternative"})
        # A colour/category mismatch warning must NEVER be labelled Close Match
        self.assertEqual(qualitative_match_label(0.95, verdict="mismatch_warning"), "Style Alternative")

    def test_04_segformer_siglip_adapter_live_cpu_inference(self):
        self.assertTrue(STANDING_IMG.exists())
        vision = get_aesthera_vision_engine()
        img = Image.open(STANDING_IMG).convert("RGB")
        res = vision.segment_and_analyze(img)

        self.assertGreaterEqual(len(res["items"]), 2)
        self.assertEqual(res["models_used"]["segmenter"], "mattmdjaga/segformer_b2_clothes")
        self.assertEqual(res["models_used"]["backbone"], "Marqo/marqo-fashionSigLIP")
        self.assertEqual(res["models_used"]["adapter"], "aesthera_fashion_adapter_v3")
        self.assertIn("hitl_suggestions", res)
        for it in res["items"]:
            self.assertIn("colour", it)
            self.assertTrue(it["colour_hex"].startswith("#"))
            self.assertEqual(len(it["colour_lab"]), 3)
            self.assertIn("fit", it["tags"])
            self.assertIn("mood", it["tags"])
            self.assertIn("pattern", it["tags"])
            self.assertIsNotNone(it["adapter_prediction"])

    def test_05_fastapi_aesthera_endpoints_with_ai_explanation(self):
        settings = Settings(ai_primary_provider="gemini", ai_fallback_enabled=False, gemini_api_key="test-key")
        mgr = AIModelManager(settings=settings, providers={"gemini": _MockExplainerProvider()})
        app = create_app(settings=settings, ai_manager=mgr)
        client = TestClient(app)

        # 1. Status endpoint
        r_status = client.get("/api/aesthera/status")
        self.assertEqual(r_status.status_code, 200)
        st = r_status.json()
        self.assertTrue(st["ok"])
        self.assertTrue(st["vision"]["adapter_available"])

        # 2. Analyze endpoint
        b64 = base64.b64encode(STANDING_IMG.read_bytes()).decode("ascii")
        r_ana = client.post("/api/aesthera/analyze", json={"image": f"data:image/jpeg;base64,{b64}"})
        self.assertEqual(r_ana.status_code, 200)
        ana = r_ana.json()
        self.assertTrue(ana["ok"])
        self.assertTrue(ana["look_id"].startswith("look-"))
        self.assertGreaterEqual(len(ana["items"]), 1)
        self.assertEqual(ana["ai_look_summary"]["ai_provider"], "gemini")
        self.assertTrue(len(ana["ai_look_summary"]["summary"]) > 20)

        # 3. Recommend endpoint with mocked shopping provider (no real API credits)
        fake_products = [
            ProductCandidate(
                id="p-top-1",
                title="Relaxed Cotton Casual Shirt",
                brand="Westside",
                category="tops",
                price=1199.0,
                retailer="Westside",
                retailer_id="westside",
                product_url="https://www.westside.com/example-shirt",
                image_url="",
            ),
            ProductCandidate(
                id="p-bot-1",
                title="Tailored Beige Chinos Trousers",
                brand="Amazon India",
                category="bottoms",
                price=1499.0,
                retailer="Amazon India",
                retailer_id="amazon_in",
                product_url="https://www.amazon.in/dp/B000EXAMPLE",
                image_url="",
            ),
        ]
        fake_resp = ProviderSearchResult(
            candidates=fake_products,
            retailer_statuses=[],
            provider_id="mock_test",
            provider_name="Mock Test Provider",
        )

        with patch("backend.aesthera.search.get_active_provider") as mock_prov_fn:
            mock_prov = mock_prov_fn.return_value
            mock_prov.asearch_with_metadata = AsyncMock(return_value=fake_resp)

            r_rec = client.post(
                "/api/aesthera/recommend",
                json={
                    "look_id": ana["look_id"],
                    "gender": "men",
                    "budget": 5000,
                    "preference": "more casual",
                },
            )
            self.assertEqual(r_rec.status_code, 200)
            rec = r_rec.json()
            self.assertTrue(rec["ok"])
            self.assertIsNotNone(rec["closest"])
            self.assertIsNotNone(rec["smart_budget"])
            self.assertIsNotNone(rec["your_version"])
            self.assertEqual(rec["ai_explanation"]["ai_provider"], "gemini")
            self.assertIn("closest", rec["ai_explanation"]["route_explanations"])
            self.assertIn("smart_budget", rec["ai_explanation"]["route_explanations"])
            self.assertIn("your_version", rec["ai_explanation"]["route_explanations"])
            self.assertTrue(len(rec["ai_explanation"]["styling_tips"]) >= 1)
            self.assertIn("verification_summary", rec)
            for item in rec["closest"]["items"]:
                self.assertTrue(len(item.get("ai_reason", "")) > 5)
                self.assertIn("match_verification", item)

    def test_06_live_shopping_verification_catches_colour_and_pattern_mismatch(self):
        import asyncio
        import numpy as np

        # 1. Verify CIELAB colour verification cleanly separates solid black from red
        black_img = Image.new("RGB", (200, 200), (22, 22, 24))
        red_img = Image.new("RGB", (200, 200), (175, 28, 32))
        b_name, _, b_lab = extract_thumbnail_garment_colour(black_img)
        r_name, _, r_lab = extract_thumbnail_garment_colour(red_img)
        self.assertEqual(b_name, "black")
        self.assertIn(r_name, {"red", "maroon"})
        self.assertGreater(compute_lab_distance(b_lab, r_lab), 45.0)

        # 2. Verify clean search query builder never injects unconfident pattern noise
        piece = {
            "piece_id": "piece_top",
            "part": "top",
            "category": "blouse_top",
            "colour": "black",
            "colour_hex": "#161618",
            "colour_lab": b_lab,
            "tags": {"pattern": "solid", "mood": "formal"},
            "adapter_prediction": {"usage": "formal", "pattern": "solid", "pattern_confidence": 0.92},
            "_vector": np.ones(768, dtype=np.float32) / np.sqrt(768),
            "_style_vector": np.ones(256, dtype=np.float32) / np.sqrt(256),
        }
        queries = _build_search_queries(piece, "women", "formal business power dressing")
        self.assertTrue(len(queries) >= 1)
        self.assertNotIn("checked", queries[0].lower())
        self.assertIn("black", queries[0].lower())
        self.assertIn("formal", queries[0].lower())

        # 3. Verify live thumbnail comparison ranks verified black blouse above red Ajrak & generic checked
        candidates = [
            ProductCandidate(
                id="bad-red",
                title="Generic Women's Japan Satin Ajrak Black Printed Shirt",
                brand="Generic",
                category="tops",
                price=664.0,
                retailer="Amazon India",
                retailer_id="amazon_in",
                product_url="https://amazon.in/dp/BADRED",
                image_url="https://img.test/red.jpg",
            ),
            ProductCandidate(
                id="bad-checked",
                title="Generic Women Checked Shirt Top Soft Cotton",
                brand="Generic",
                category="tops",
                price=299.0,
                retailer="Amazon India",
                retailer_id="amazon_in",
                product_url="https://amazon.in/dp/BADCHK",
                image_url="https://img.test/black.jpg",
            ),
            ProductCandidate(
                id="good-black",
                title="Westside Wardrobe Solid Black Formal Tailored Blouse Top",
                brand="Westside",
                category="tops",
                price=1299.0,
                retailer="Westside",
                retailer_id="westside",
                product_url="https://westside.com/good-black",
                image_url="https://img.test/black_good.jpg",
            ),
        ]
        fake_resp = ProviderSearchResult(
            candidates=candidates,
            retailer_statuses=[],
            provider_id="mock_verify",
            provider_name="Mock Verify",
        )
        vision = get_aesthera_vision_engine()

        def _fake_thumb(url: str, timeout: float = 6.0):
            return red_img if "red.jpg" in url else black_img

        with (
            patch("backend.aesthera.search.get_active_provider") as mock_prov_fn,
            patch("backend.aesthera.search._fetch_thumbnail", side_effect=_fake_thumb),
        ):
            mock_prov_fn.return_value.asearch_with_metadata = AsyncMock(return_value=fake_resp)
            ranked, _, _ = asyncio.run(
                _search_candidates_for_piece(
                    piece,
                    gender="women",
                    preference="formal business power dressing",
                    vision=vision,
                    limit=10,
                )
            )

        self.assertGreaterEqual(len(ranked), 3)
        # Good black Westside blouse MUST rank #1!
        self.assertEqual(ranked[0]["id"], "good-black")
        by_id = {r["id"]: r for r in ranked}
        self.assertFalse(by_id["bad-red"]["match_verification"]["colour_match"])
        self.assertEqual(by_id["bad-red"]["match_verification"]["verdict"], "mismatch_warning")
        self.assertNotEqual(by_id["bad-red"]["match_label"], "Close Match")
        self.assertFalse(by_id["bad-checked"]["match_verification"]["pattern_match"])

    def test_07_burgundy_and_dark_shades_never_misclassified_as_black(self):
        import numpy as np

        hitl_path = PROJECT_ROOT / "backend" / "aesthera" / "hitl_reviews.json"
        cases = json.loads(hitl_path.read_text(encoding="utf-8"))["colour_test_cases"]
        for tc in cases:
            if "rgb" in tc:
                pixels = np.full((100, 100, 3), tc["rgb"], dtype=np.uint8)
            else:
                # 55% deep shadow + 45% illuminated burgundy folds
                a = np.full((55, 100, 3), tc["rgb_mix"][0], dtype=np.uint8)
                b = np.full((45, 100, 3), tc["rgb_mix"][1], dtype=np.uint8)
                pixels = np.vstack([a, b])
            col_name, _, _ = extract_dominant_colour_lab(pixels)
            self.assertIn(
                col_name,
                tc["expected"],
                f"Colour test '{tc['name']}' misclassified as '{col_name}' (expected one of {tc['expected']})",
            )

    def test_08_business_formal_never_classified_as_sports(self):
        vision = get_aesthera_vision_engine()
        formal_prompts = [
            "a photo of women solid black tailored formal blazer jacket office wear",
            "a photo of women solid black high waist tailored formal office trousers",
            "a photo of women solid burgundy formal silk blouse office power dressing",
        ]
        embs = vision.embed_texts(formal_prompts)
        self.assertIsNotNone(embs)
        for p, vec in zip(formal_prompts, embs):
            pred = vision.predict_with_adapter(vec)
            self.assertIsNotNone(pred)
            self.assertNotEqual(
                pred["usage"],
                "sports",
                f"Business formal prompt misclassified as sports: '{p}' -> {pred}",
            )

    def test_09_indian_ethnic_camel_query_translation_and_relaxation(self):
        import asyncio
        import numpy as np

        self.assertEqual(_map_to_shopping_category("kurta_set"), "all")
        self.assertEqual(_map_to_shopping_category("saree"), "all")
        self.assertEqual(_map_to_shopping_category("jewellery"), "all")

        piece = {
            "piece_id": "piece_ethnic",
            "part": "dress",
            "category": "kurta_set",
            "colour": "camel",
            "colour_hex": "#B88E5C",
            "colour_lab": [155.0, 134.0, 154.0],
            "tags": {"pattern": "solid", "mood": "festive"},
            "adapter_prediction": {"usage": "ethnic", "pattern": "solid", "pattern_confidence": 0.8},
            "_vector": np.ones(768, dtype=np.float32) / np.sqrt(768),
            "_style_vector": None,
        }
        qs = _build_search_queries(piece, "women", "festive ethnic wedding")
        self.assertTrue(any("beige" in q.lower() for q in qs), f"Expected 'camel' translated to 'beige' in {qs}")
        self.assertTrue(all("camel" not in q.lower() for q in qs))

        # Verify automatic relaxation triggers when strict queries return 0 products
        call_queries = []

        async def _fake_search(filt):
            call_queries.append(filt.query)
            if "beige" in filt.query.lower():
                return ProviderSearchResult(candidates=[], retailer_statuses=[], provider_id="mock", provider_name="Mock")
            return ProviderSearchResult(
                candidates=[
                    ProductCandidate(
                        id="eth-1",
                        title="Women Festive Embroidered Kurta Set with Dupatta",
                        brand="Biba",
                        category="dresses",
                        price=1899.0,
                        retailer="Meesho",
                        retailer_id="meesho",
                        product_url="https://meesho.com/kurta-set-1",
                        image_url="",
                    )
                ],
                retailer_statuses=[],
                provider_id="mock",
                provider_name="Mock",
            )

        vision = get_aesthera_vision_engine()
        with patch("backend.aesthera.search.get_active_provider") as mock_prov_fn:
            mock_prov_fn.return_value.asearch_with_metadata = AsyncMock(side_effect=_fake_search)
            ranked, _, _ = asyncio.run(
                _search_candidates_for_piece(piece, gender="women", preference="festive", vision=vision)
            )

        self.assertGreaterEqual(len(ranked), 1, "Relaxed ethnic query must rescue 0-hit traditional wear searches")
        self.assertTrue(any("ethnic kurta set" in q.lower() for q in call_queries))

    def test_10_advanced_filters_palette_and_extra_companions_in_routes(self):
        import asyncio
        import numpy as np

        black_img = Image.new("RGB", (200, 200), (20, 20, 22))
        burg_img = Image.new("RGB", (200, 200), (100, 22, 38))
        yellow_img = Image.new("RGB", (200, 200), (235, 210, 50))
        gold_img = Image.new("RGB", (200, 200), (204, 168, 76))
        _, _, b_lab = extract_thumbnail_garment_colour(black_img)

        vision = get_aesthera_vision_engine()
        look_items = [
            {
                "piece_id": "piece_1",
                "part": "top",
                "category": "outerwear",
                "colour": "black",
                "colour_hex": "#141416",
                "colour_lab": b_lab,
                "tags": {"fit": "tailored", "fabric": "linen", "pattern": "solid", "mood": "formal"},
                "adapter_prediction": {"usage": "formal", "pattern": "solid", "pattern_confidence": 0.9},
                "_vector": np.ones(768, dtype=np.float32) / np.sqrt(768),
                "_style_vector": None,
            }
        ]

        async def _fake_search(filt):
            q = filt.query.lower()
            if "jewellery" in q or "earrings" in q:
                cands = [
                    ProductCandidate(
                        id="jewel-1", title="Minimalist Gold Hoop Earrings", brand="Westside",
                        category="accessories", price=499.0, retailer="Westside", retailer_id="westside",
                        product_url="https://westside.com/earrings", image_url="https://img.test/gold.jpg",
                    )
                ]
            elif "flat" in q or "loafer" in q or "heel" in q:
                cands = [
                    ProductCandidate(
                        id="shoe-bad-stiletto", title="Black 5 inch Stiletto High Heel", brand="Generic",
                        category="footwear", price=799.0, retailer="Amazon India", retailer_id="amazon_in",
                        product_url="https://amazon.in/stiletto", image_url="https://img.test/black.jpg",
                    ),
                    ProductCandidate(
                        id="shoe-good-loafer", title="Burgundy Formal Office Loafers Flats", brand="Westside",
                        category="footwear", price=1299.0, retailer="Westside", retailer_id="westside",
                        product_url="https://westside.com/loafers", image_url="https://img.test/burg.jpg",
                    ),
                ]
            else:
                cands = [
                    ProductCandidate(
                        id="blz-black", title="Westside Solid Black Formal Blazer", brand="Westside",
                        category="tops", price=1999.0, retailer="Westside", retailer_id="westside",
                        product_url="https://westside.com/blz-black", image_url="https://img.test/black.jpg",
                    ),
                    ProductCandidate(
                        id="blz-burg", title="Westside Solid Burgundy Formal Power Blazer", brand="Westside",
                        category="tops", price=1899.0, retailer="Westside", retailer_id="westside",
                        product_url="https://westside.com/blz-burg", image_url="https://img.test/burg.jpg",
                    ),
                    ProductCandidate(
                        id="blz-yellow-excl", title="Yellow Bright Casual Blazer", brand="Amazon India",
                        category="tops", price=999.0, retailer="Amazon India", retailer_id="amazon_in",
                        product_url="https://amazon.in/blz-yellow", image_url="https://img.test/yellow.jpg",
                    ),
                ]
            return ProviderSearchResult(candidates=cands, retailer_statuses=[], provider_id="mock", provider_name="Mock")

        def _fake_thumb(url: str, timeout: float = 6.0):
            if "burg" in url:
                return burg_img
            if "yellow" in url:
                return yellow_img
            if "gold" in url:
                return gold_img
            return black_img

        settings = Settings(ai_primary_provider="gemini", ai_fallback_enabled=False, gemini_api_key="test-key")
        mgr = AIModelManager(settings=settings, providers={"gemini": _MockExplainerProvider()})

        with (
            patch("backend.aesthera.search.get_active_provider") as mock_prov_fn,
            patch("backend.aesthera.search._fetch_thumbnail", side_effect=_fake_thumb),
        ):
            mock_prov_fn.return_value.asearch_with_metadata = AsyncMock(side_effect=_fake_search)
            res = asyncio.run(
                run_aesthera_recommendation(
                    look_items=look_items,
                    gender="women",
                    budget_inr=5000,
                    preference="power dressing formal with footwear and jewellery",
                    customizations={
                        "required_categories": ["footwear", "jewellery"],
                        "color_preferences": ["burgundy", "navy blue", "black"],
                        "excluded_colors": ["yellow"],
                        "comfort_constraints": ["no high heels"],
                        "style": "Formal",
                    },
                    user_context={"palette_name": "Deep Autumn", "palette_colors": ["burgundy", "gold", "olive"]},
                    vision=vision,
                    ai_manager=mgr,
                )
            )

        self.assertTrue(res["ok"])
        # Extra requested companions MUST be in candidates AND bundled into the 3 Outfit Routes!
        self.assertIn("heels_flats", res["candidates_by_category"])
        self.assertIn("jewellery", res["candidates_by_category"])
        route_slots = {it["target_category"] for it in res["closest"]["items"]}
        self.assertIn("outerwear", route_slots)
        self.assertIn("heels_flats", route_slots)
        self.assertIn("jewellery", route_slots)

        # Excluded colour (yellow) and violated comfort rule (stiletto) must be filtered out!
        all_ids = {p["id"] for cands in res["candidates_by_category"].values() for p in cands}
        self.assertNotIn("blz-yellow-excl", all_ids)
        self.assertNotIn("shoe-bad-stiletto", all_ids)
        self.assertIn("blz-burg", all_ids)
        self.assertIn("shoe-good-loafer", all_ids)
        self.assertIn("jewel-1", all_ids)
        # HITL suggestions must include preferred/palette colour twist suggestions
        self.assertTrue(any(s["type"] == "colour_palette_twist" for s in res.get("hitl_suggestions", [])))

    def test_11_online_hitl_rejection_review_blocks_and_self_tunes(self):
        import asyncio
        import tempfile
        import numpy as np
        from backend.aesthera.feedback_engine import AESTHERAFeedbackEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            fb_engine = AESTHERAFeedbackEngine(db_path=Path(tmpdir) / "test_hitl.sqlite", sync_to_hitl_json=False)
            vision = get_aesthera_vision_engine()

            # 1. Create distinct embeddings for rejected shrug vs clean tailored blazer
            embs = vision.embed_texts([
                "embellished pearl bow black jacket shrug for women",
                "minimalist solid black tailored formal office blazer for women",
            ])
            shrug_vec, blazer_vec = embs[0], embs[1]

            # 2. User rejects the embellished bow shrug with a review!
            fb_res = fb_engine.record_review(
                product_id="shrug-1",
                product_title="IUGA Embellished Jacket Style Bow Black Shrug for Women",
                product_url="https://amazon.in/dp/SHRUG1",
                brand="IUGA",
                retailer_id="amazon_in",
                target_category="outerwear",
                feedback_type="reject_recommendation",
                reason_note="Too flashy, no shrug or bow, want clean tailored blazer",
                price=489.0,
                image_vector=shrug_vec,
                user_key="test_user_hitl",
            )
            self.assertTrue(fb_res["ok"])
            self.assertTrue(fb_res["is_negative"])
            self.assertIn("shrug", fb_res["avoid_keywords_added"])
            self.assertIn("bow", fb_res["avoid_keywords_added"])
            self.assertTrue(len(fb_res["positive_cues_added"]) >= 1)

            # 3. Re-run recommendation with exact same product pool (rejected item + embellished clone + clean blazer)
            black_img = Image.new("RGB", (200, 200), (20, 20, 22))
            _, _, b_lab = extract_thumbnail_garment_colour(black_img)
            look_items = [
                {
                    "piece_id": "piece_1",
                    "part": "top",
                    "category": "outerwear",
                    "colour": "black",
                    "colour_hex": "#141416",
                    "colour_lab": b_lab,
                    "tags": {"fit": "tailored", "fabric": "linen", "pattern": "solid", "mood": "formal"},
                    "adapter_prediction": {"usage": "formal", "pattern": "solid", "pattern_confidence": 0.9},
                    "_vector": blazer_vec,
                    "_style_vector": None,
                }
            ]

            cands = [
                ProductCandidate(
                    id="shrug-1",
                    title="IUGA Embellished Jacket Style Bow Black Shrug for Women",
                    brand="IUGA", category="tops", price=489.0,
                    retailer="Amazon India", retailer_id="amazon_in",
                    product_url="https://amazon.in/dp/SHRUG1", image_url="https://img.test/shrug1.jpg",
                ),
                ProductCandidate(
                    id="shrug-clone-2",
                    title="Embellished Pearl Bow Black Shrug Top for Women",
                    brand="Other", category="tops", price=479.0,
                    retailer="Amazon India", retailer_id="amazon_in",
                    product_url="https://amazon.in/dp/SHRUG2", image_url="https://img.test/shrug2.jpg",
                ),
                ProductCandidate(
                    id="blazer-clean-1",
                    title="Westside Minimalist Tailored Solid Black Formal Blazer",
                    brand="Westside", category="tops", price=1699.0,
                    retailer="Westside", retailer_id="westside",
                    product_url="https://westside.com/blazer-clean", image_url="https://img.test/blazer.jpg",
                ),
            ]
            fake_resp = ProviderSearchResult(candidates=cands, retailer_statuses=[], provider_id="mock", provider_name="Mock")
            captured_queries = []

            async def _fake_search(filt):
                captured_queries.append(filt.query)
                return fake_resp

            settings = Settings(ai_primary_provider="gemini", ai_fallback_enabled=False, gemini_api_key="test-key")
            mgr = AIModelManager(settings=settings, providers={"gemini": _MockExplainerProvider()})

            with (
                patch("backend.aesthera.search.get_active_provider") as mock_prov_fn,
                patch("backend.aesthera.search._fetch_thumbnail", return_value=black_img),
            ):
                mock_prov_fn.return_value.asearch_with_metadata = AsyncMock(side_effect=_fake_search)
                res = asyncio.run(
                    run_aesthera_recommendation(
                        look_items=look_items,
                        gender="women",
                        budget_inr=4000,
                        preference="business formal",
                        user_id="test_user_hitl",
                        vision=vision,
                        ai_manager=mgr,
                        feedback_engine=fb_engine,
                    )
                )

            out_cands = res["candidates_by_category"].get("outerwear", [])
            returned_ids = [p["id"] for p in out_cands]
            # Exact rejected item AND multi-avoid-keyword clone must NEVER reappear!
            self.assertNotIn("shrug-1", returned_ids)
            self.assertNotIn("shrug-clone-2", returned_ids)
            # Clean tailored blazer MUST rank #1!
            self.assertEqual(returned_ids[0], "blazer-clean-1")
            self.assertEqual(res["hitl_tuning_profile"]["blocked_count"], 1)
            # Verify search query itself adapted with learned positive steering cue!
            self.assertTrue(
                any(any(k in q.lower() for k in ("minimalist", "tailored", "clean", "plain")) for q in captured_queries),
                f"Expected review steering cue in queries: {captured_queries}",
            )


if __name__ == "__main__":
    unittest.main()
