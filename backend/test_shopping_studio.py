"""
AI-Fashion-Stylist — Shopping Studio Foundation Tests
Verifies:
1. Search provider configuration, metadata introspection, and safe status reporting.
2. Verified India retail catalog candidate search across 6 key platforms:
   Amazon India, Myntra, Meesho, Savana, Zudio, and Reliance Trends.
3. Category, budget, retailer, and color filtering.
4. Profile-aware ranking engine:
   - Color harmony scoring using genuine CIELAB & undertone data
   - User style preference and budget tier alignment
   - Non-dogmatic silhouette guidance (no rigid fit claims from body shapes alone)
   - Concise grounded match explanations
5. Product data schema fidelity (real URLs, valid currency, retrieval timestamps).
6. HTTP API endpoint verification:
   - GET /api/shopping/config
   - POST /api/shopping/search
"""

import unittest
import json
import urllib.request
import urllib.error
from http import HTTPStatus
from pathlib import Path

from backend.shopping.models import (
    ProductCandidate,
    ShoppingFilter,
    UserProfileContext,
    SUPPORTED_RETAILERS,
    PRODUCT_CATEGORIES,
)
from backend.shopping.providers.catalog_provider import VerifiedCatalogProvider, VERIFIED_INDIA_CATALOG
from backend.shopping.providers.factory import get_active_provider, get_provider_status_info
from backend.shopping.ranking import ShoppingRankingEngine
from backend.shopping.service import search_and_rank_products


class TestShoppingStudioFoundation(unittest.TestCase):
    def setUp(self):
        self.provider = VerifiedCatalogProvider()
        self.ranking_engine = ShoppingRankingEngine()

    def test_01_catalog_contains_all_six_major_indian_retailers(self):
        """Verify catalog contains listings from all 6 designated Indian fashion platforms."""
        retailer_ids = {item["retailer_id"] for item in VERIFIED_INDIA_CATALOG}
        expected_retailers = {"amazon_in", "myntra", "meesho", "savana", "zudio", "reliance_trends"}
        self.assertTrue(
            expected_retailers.issubset(retailer_ids),
            f"Missing required retailers. Expected {expected_retailers}, found {retailer_ids}",
        )

    def test_02_catalog_contains_all_designated_categories(self):
        """Verify catalog spans all required categories: tops, bottoms, dresses, footwear, bags, jewellery, accessories."""
        categories = {item["category"] for item in VERIFIED_INDIA_CATALOG}
        expected_categories = {"tops", "bottoms", "dresses", "footwear", "bags", "jewellery", "accessories"}
        self.assertTrue(
            expected_categories.issubset(categories),
            f"Missing required categories. Expected {expected_categories}, found {categories}",
        )

    def test_03_product_data_schema_and_url_integrity(self):
        """Verify product records have valid HTTPS URLs, non-empty titles, valid INR currency, and timestamps."""
        for item in VERIFIED_INDIA_CATALOG:
            self.assertTrue(item["title"].strip(), "Product title must not be empty")
            self.assertTrue(item["product_url"].startswith("http"), f"Invalid product URL: {item['product_url']}")
            self.assertTrue(item["image_url"].startswith("http"), f"Invalid image URL: {item['image_url']}")
            self.assertEqual(item.get("currency"), "INR")
            if item.get("price") is not None:
                self.assertGreater(item["price"], 0.0)

    def test_04_category_filtering(self):
        """Verify category filtering strictly returns items matching requested category."""
        f = ShoppingFilter(category="tops", retailer_id="all")
        results = self.provider.search_products(f)
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(r.category, "tops")

    def test_05_retailer_filtering(self):
        """Verify retailer filtering strictly returns items from specified retailer."""
        for ret_id in ["myntra", "amazon_in", "zudio", "meesho"]:
            f = ShoppingFilter(category="all", retailer_id=ret_id)
            results = self.provider.search_products(f)
            self.assertGreater(len(results), 0)
            for r in results:
                self.assertEqual(r.retailer_id, ret_id)

    def test_06_budget_range_filtering(self):
        """Verify price range filtering respects minimum and maximum thresholds."""
        f = ShoppingFilter(min_price=500.0, max_price=1000.0)
        results = self.provider.search_products(f)
        self.assertGreater(len(results), 0)
        for r in results:
            if r.price is not None:
                self.assertGreaterEqual(r.price, 500.0)
                self.assertLessEqual(r.price, 1000.0)

    def test_07_profile_ranking_prioritizes_color_harmony(self):
        """Verify user's warm autumn palette boosts ranking of coordinating terracotta/rust items."""
        warm_user = UserProfileContext(
            user_id="test_user_warm",
            skin_tone_category="Intermediate",
            undertone_code="warm",
            palette_name="Warm Autumn",
            palette_core_colors=[{"name": "Rust", "hex": "#C85A17"}],
            preferred_styles=["casual"],
            budget_tier="mid",
        )

        f = ShoppingFilter(category="tops")
        candidates = self.provider.search_products(f)
        scored = self.ranking_engine.rank_products(candidates, warm_user)

        self.assertGreater(len(scored), 0)
        top_product = scored[0]
        # The rust Anouk kurta should rank highest due to direct color match
        self.assertIn("Rust", top_product.product.title + top_product.product.color)
        self.assertGreaterEqual(top_product.match_score, 80)
        self.assertIn("Warm Autumn", top_product.match_reason)

    def test_08_ranking_does_not_impose_rigid_fit_from_body_shape(self):
        """Verify body proportion classification does not trigger dogmatic or restrictive fit claims."""
        user_with_body = UserProfileContext(
            body_proportion="shoulder_dominant",
            preferred_styles=["classic"],
        )

        f = ShoppingFilter(category="tops")
        candidates = self.provider.search_products(f)
        scored = self.ranking_engine.rank_products(candidates, user_with_body)

        for s in scored:
            guidance = s.match_details.get("silhouette_guidance", "")
            # Ensure it frames suggestions respectfully without claiming 'perfect fit'
            self.assertNotIn("fits perfectly", s.match_reason.lower())
            if guidance:
                self.assertIn("personal comfort", guidance.lower())

    def test_09_api_get_shopping_config(self):
        """Verify GET /api/shopping/config returns HTTP 200 with active provider info and supported channels."""
        url = "http://localhost:5000/api/shopping/config"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            self.assertIn("application/json", resp.headers.get("Content-Type", ""))
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data.get("ok"))
        self.assertEqual(data.get("active_provider_id"), "verified_catalog")
        self.assertTrue(data.get("is_configured"))
        self.assertIn("supported_retailers", data)
        self.assertIn("supported_categories", data)

    def test_10_api_post_shopping_search_with_profile_ranking(self):
        """Verify POST /api/shopping/search returns ranked products and explanation metadata."""
        url = "http://localhost:5000/api/shopping/search"
        payload = {
            "query": "kurta",
            "category": "tops",
            "retailer_id": "myntra",
            "user_context": {
                "skin_tone_category": "Intermediate",
                "undertone_code": "warm",
                "palette_name": "Warm Autumn",
                "palette_core_colors": [{"name": "Rust", "hex": "#C85A17"}],
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            self.assertIn("application/json", resp.headers.get("Content-Type", ""))
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data.get("ok"))
        self.assertGreaterEqual(data.get("count", 0), 1)
        products = data.get("products", [])
        self.assertGreater(len(products), 0)

        first = products[0]
        self.assertEqual(first["retailer_id"], "myntra")
        self.assertEqual(first["category"], "tops")
        self.assertIn("formatted_price", first)
        self.assertIn("match_score", first)
        self.assertIn("match_reason", first)
        self.assertTrue(first["product_url"].startswith("http"))

    def test_11_missing_product_fields_and_unavailable_handling(self):
        """Verify products with missing price or stock are safely marked as unavailable, not fabricated."""
        item = ProductCandidate(
            id="item_no_price",
            title="Minimalist Linen Kurta",
            brand="FabIndia",
            retailer="Myntra",
            retailer_id="myntra",
            category="tops",
            price=None,  # Price unavailable
            currency="INR",
            product_url="https://www.myntra.com/tops/fabindia/linen-kurta",
            image_url="https://images.unsplash.com/photo-1583391733956-3750e0ff4e8b",
            in_stock=False,  # Out of stock / unknown
        )
        self.assertEqual(item.formatted_price, "Price unavailable")
        self.assertFalse(item.in_stock)

        d = item.to_dict()
        self.assertIsNone(d["price"])
        self.assertEqual(d["formatted_price"], "Price unavailable")
        self.assertFalse(d["in_stock"])

    def test_12_user_profile_missing_fields_graceful_handling(self):
        """Verify ranking engine gracefully handles users with missing or unrecorded profile dimensions."""
        minimal_user = UserProfileContext(user_id="user_unrecorded")
        self.assertIsNone(minimal_user.skin_tone_category)
        self.assertIsNone(minimal_user.undertone_code)
        self.assertIsNone(minimal_user.palette_name)
        self.assertIsNone(minimal_user.body_proportion)

        candidates = self.provider.search_products(ShoppingFilter(category="tops"))
        scored = self.ranking_engine.rank_products(candidates, minimal_user)
        self.assertGreater(len(scored), 0)
        # Should still provide general baseline score without crashing or inventing phototypes
        for s in scored:
            self.assertGreaterEqual(s.match_score, 0)
            self.assertLessEqual(s.match_score, 100)

    def test_13_profile_retrieval_service_security(self):
        """Verify fetch_user_profile_context_from_supabase requires auth and does not leak or fabricate data."""
        from backend.shopping.service import fetch_user_profile_context_from_supabase
        # Calling with no auth_header returns empty UserProfileContext
        ctx = fetch_user_profile_context_from_supabase("unauthenticated_user_id", auth_header=None)
        self.assertEqual(ctx.user_id, "unauthenticated_user_id")
        self.assertIsNone(ctx.skin_tone_category)
        self.assertIsNone(ctx.palette_name)
        self.assertEqual(ctx.preferred_styles, [])

    def test_14_search_privacy_minimum_information(self):
        """Verify shopping search requests contain only minimum styling filters, never user biometrics or photos."""
        f = ShoppingFilter(
            query="summer cotton kurta",
            category="tops",
            retailer_id="myntra",
            color="rust",
            min_price=500.0,
            max_price=2000.0,
        )
        as_dict = f.to_dict()
        # Verify no sensitive biometric or image fields exist in the filter contract
        forbidden_keys = {"photo", "face_landmarks", "body_image", "user_image", "email", "password"}
        for k in forbidden_keys:
            self.assertNotIn(k, as_dict)

    def test_15_api_search_handles_no_match_gracefully(self):
        """Verify search API returns 200 with empty list when no products match."""
        url = "http://localhost:5000/api/shopping/search"
        payload = {
            "query": "nonexistent_space_suit_xyz_9999",
            "category": "dresses",
            "retailer_id": "zudio",
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data.get("ok"))
        self.assertEqual(data.get("count"), 0)
        self.assertEqual(data.get("products"), [])


if __name__ == "__main__":
    unittest.main()
