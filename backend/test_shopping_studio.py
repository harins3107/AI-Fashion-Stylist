"""
AI-Fashion-Stylist — Phase 1 Universal Multi-Retailer Shopping Tests
All external SerpApi HTTP requests are mocked via httpx.MockTransport so
automated test runs NEVER consume real API credits.

Verifies:
1. Five canonical Indian retailers (Amazon India, Westside, Meesho, Max Fashion, Savana).
2. Strict merchant/domain verification (rejects non-target merchants even in targeted results).
3. Numeric INR price parsing and inline query budget extraction across all 5 test queries.
4. Async SerpApiShoppingProvider (gl=in, hl=en, direct_link=true, min_price/max_price, no invalid site: domains).
5. Broad-first + selective concurrent targeted search (credit conservation).
6. Partial failure / timeout isolation across retailers.
7. Query-level TTL caching.
8. Strict live-mode integrity (no silent static demo fallback when unconfigured).
9. Profile-aware ranking and missing-field safety.
10. HTTP API contract (GET /api/shopping/config, POST /api/shopping/search) without exposing secrets.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import unittest
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List
from unittest.mock import patch

import httpx

from backend.shopping.cache import ShoppingQueryCache
from backend.shopping.models import (
    PRODUCT_CATEGORIES,
    SUPPORTED_RETAILERS,
    ProductCandidate,
    ShoppingFilter,
    UserProfileContext,
)
from backend.shopping.providers.catalog_provider import (
    VERIFIED_INDIA_CATALOG,
    VerifiedCatalogProvider,
)
from backend.shopping.deduplication import merge_and_deduplicate_products
from backend.shopping.providers.factory import get_active_provider, get_provider_status_info
from backend.shopping.providers.hybrid_router import HybridShoppingRouter
from backend.shopping.providers.openwebninja_amazon_provider import (
    OpenWebNinjaAmazonProvider,
    clear_openwebninja_amazon_cache,
)
from backend.shopping.providers.openwebninja_product_provider import (
    OpenWebNinjaProductSearchProvider,
    clear_openwebninja_product_cache,
)
from backend.shopping.providers.serpapi_provider import (
    SerpApiShoppingProvider,
    clear_shopping_cache,
)
from backend.shopping.telemetry import (
    ERROR_AUTH,
    ERROR_RATE_LIMIT,
    ERROR_SERVER,
    ERROR_TIMEOUT,
    get_usage_tracker,
)
from backend.shopping.url_utils import (
    URL_TYPE_CATEGORY,
    URL_TYPE_DIRECT_PRODUCT,
    URL_TYPE_GOOGLE_OFFER,
    URL_TYPE_INVALID,
    URL_TYPE_SEARCH,
    build_verified_amazon_in_url,
    classify_product_url,
    extract_asin,
)
from backend.shopping.ranking import ShoppingRankingEngine
from backend.shopping.retailers import (
    CANONICAL_RETAILER_IDS,
    build_retailer_query,
    identify_retailer,
    parse_inr_price,
    parse_shopping_query,
)
from backend.shopping.service import (
    asearch_and_rank_products,
    fetch_user_profile_context_from_supabase,
    search_and_rank_products,
)


def _mock_serp_item(
    product_id: str,
    title: str,
    source: str,
    link: str,
    price: float,
    thumbnail: str = "https://encrypted-tbn0.gstatic.com/shopping?q=test",
    delivery: str | None = "Free delivery",
    rating: float | None = 4.3,
) -> Dict[str, Any]:
    return {
        "product_id": product_id,
        "title": title,
        "source": source,
        "link": link,
        "product_link": f"https://www.google.com/shopping/product/{product_id}",
        "price": f"₹{int(price):,}.00",
        "extracted_price": price,
        "thumbnail": thumbnail,
        "delivery": delivery,
        "rating": rating,
        "reviews": 124,
    }


class TestUniversalShoppingPhase1(unittest.TestCase):
    def setUp(self) -> None:
        clear_shopping_cache()
        self.ranking_engine = ShoppingRankingEngine()
        self.catalog_provider = VerifiedCatalogProvider()

    def test_01_canonical_five_retailers_configured(self) -> None:
        """Verify exactly the 5 canonical Indian retailers are registered."""
        self.assertEqual(
            CANONICAL_RETAILER_IDS,
            ("amazon_in", "westside", "meesho", "max_fashion", "savana"),
        )
        ids = [r["id"] for r in SUPPORTED_RETAILERS]
        self.assertEqual(
            ids,
            ["all", "amazon_in", "westside", "meesho", "max_fashion", "savana"],
        )

    def test_02_strict_retailer_identification(self) -> None:
        """Verify merchant & domain matching accepts canonical retailers and rejects foreign ones."""
        self.assertEqual(
            identify_retailer("Amazon.in", "https://www.amazon.in/dp/B09TEST123"),
            "amazon_in",
        )
        self.assertEqual(
            identify_retailer("Westside", "https://www.westside.com/products/lov-sweater-123"),
            "westside",
        )
        self.assertEqual(
            identify_retailer("Meesho", "https://www.meesho.com/beige-sweater/p/1abc2"),
            "meesho",
        )
        self.assertEqual(
            identify_retailer("Max Fashion", "https://www.maxfashion.in/in/en/SHOP-Max-White-Shirt/p/100"),
            "max_fashion",
        )
        self.assertEqual(
            identify_retailer("Savana by Urbanic", "https://www.savana.com/details/korean-top-99"),
            "savana",
        )
        # Google Shopping wrapper URLs still verify via source
        self.assertEqual(
            identify_retailer("Savana", "https://www.google.com/shopping/product/12345"),
            "savana",
        )
        # Reject other Indian / foreign merchants even if domain or name looks vaguely similar
        self.assertIsNone(identify_retailer("Myntra", "https://www.myntra.com/tops/123/buy"))
        self.assertIsNone(identify_retailer("Flipkart", "https://www.flipkart.com/shirt/p/itm1"))
        self.assertIsNone(identify_retailer("Amazon.com", "https://www.amazon.com/dp/B00US"))
        self.assertIsNone(identify_retailer("Nike Air Max", "https://www.nike.com/in/t/air-max"))
        self.assertIsNone(identify_retailer("Ajio", "https://www.google.com/shopping/product/999"))

    def test_03_inr_price_parsing_and_five_benchmark_queries(self) -> None:
        """Verify numeric INR parsing and budget extraction on all 5 required test queries."""
        self.assertEqual(parse_inr_price("₹1,299.00"), 1299.0)
        self.assertEqual(parse_inr_price("Rs. 799"), 799.0)
        self.assertEqual(parse_inr_price(849), 849.0)
        self.assertIsNone(parse_inr_price("$29.99"))
        self.assertIsNone(parse_inr_price(None))

        cases = [
            ("Oversized beige sweaters under ₹1,000", 1000.0, "Beige"),
            ("Black wide-leg trousers under ₹1,500", 1500.0, "Black"),
            ("Korean-style tops for college under ₹800", 800.0, None),
            ("Floral summer dresses under ₹1,200", 1200.0, None),
            ("White casual shirts for women under ₹1,000", 1000.0, "White"),
        ]
        for raw_q, expected_max, expected_color in cases:
            parsed = parse_shopping_query(raw_q)
            self.assertEqual(parsed["max_price"], expected_max, f"Failed max_price for {raw_q}")
            self.assertEqual(parsed["extracted_color"], expected_color, f"Failed color for {raw_q}")
            self.assertNotIn("₹", parsed["cleaned_query"])
            self.assertNotIn("under", parsed["cleaned_query"].lower())

    def test_04_retailer_query_builder_has_no_invalid_site_domains(self) -> None:
        """Ensure old buggy `site:amazon_in.com` construction is completely gone."""
        for rid in CANONICAL_RETAILER_IDS:
            q = build_retailer_query("black wide-leg trousers", rid)
            self.assertNotIn("site:", q)
            self.assertNotIn("amazon_in.com", q)
            self.assertNotIn("max_fashion.com", q)

    def test_05_async_serpapi_broad_first_and_selective_targeted_search(self) -> None:
        """
        Verify broad-first query + selective concurrent targeted search:
        - Broad query returns 2 Amazon + 2 Meesho items (plus 1 Myntra item to reject
          and 1 over-budget item to filter out).
        - Provider should issue targeted calls ONLY for Westside, Max Fashion, and Savana
          (total API calls = 1 broad + 3 targeted = 4, NOT 6).
        """
        recorded_requests: List[Dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            params = dict(request.url.params)
            recorded_requests.append(params)
            q = params.get("q", "").lower()

            # Assert required SerpApi India params on every call
            self.assertEqual(params.get("engine"), "google_shopping")
            self.assertEqual(params.get("gl"), "in")
            self.assertEqual(params.get("hl"), "en")
            self.assertEqual(params.get("direct_link"), "true")

            if "westside" in q:
                items = [
                    _mock_serp_item(
                        "w1",
                        "LOV by Westside Oversized Beige Knit Sweater",
                        "Westside",
                        "https://www.westside.com/products/beige-sweater-1",
                        999,
                    ),
                    # Non-Westside result injected into targeted query MUST be rejected!
                    _mock_serp_item(
                        "fake_w",
                        "Flipkart Oversized Beige Sweater",
                        "Flipkart",
                        "https://www.flipkart.com/beige-sweater/p/1",
                        699,
                    ),
                ]
            elif "max fashion" in q:
                items = [
                    _mock_serp_item(
                        "mx1",
                        "Max Women Oversized Beige Pullover Sweater",
                        "Max Fashion",
                        "https://www.maxfashion.in/in/en/p/beige-sweater",
                        899,
                    )
                ]
            elif "savana" in q:
                items = [
                    _mock_serp_item(
                        "s1",
                        "Savana Cozy Oversized Beige Knit Sweater",
                        "Savana",
                        "https://www.savana.com/details/beige-sweater-1",
                        950,
                    )
                ]
            else:
                # Broad query returns Amazon + Meesho (2 each), plus Myntra (ignored) and >₹1000 (filtered)
                items = [
                    _mock_serp_item(
                        "a1",
                        "Symbol Women Oversized Beige Sweater",
                        "Amazon.in",
                        "https://www.amazon.in/dp/B01BEIGE1",
                        799,
                    ),
                    _mock_serp_item(
                        "a2",
                        "Kazo Beige Relaxed Fit Knit Sweater",
                        "Amazon.in",
                        "https://www.amazon.in/dp/B01BEIGE2",
                        949,
                    ),
                    _mock_serp_item(
                        "a_over",
                        "Luxury Cashmere Beige Sweater",
                        "Amazon.in",
                        "https://www.amazon.in/dp/B01OVER",
                        2499,
                    ),
                    _mock_serp_item(
                        "m1",
                        "Meesho Women Oversized Beige Winter Sweater",
                        "Meesho",
                        "https://www.meesho.com/beige-sweater-1/p/m1",
                        549,
                    ),
                    _mock_serp_item(
                        "m2",
                        "Meesho Ribbed Beige Knit Sweater",
                        "Meesho",
                        "https://www.meesho.com/beige-sweater-2/p/m2",
                        629,
                    ),
                    _mock_serp_item(
                        "myntra_skip",
                        "H&M Beige Sweater",
                        "Myntra",
                        "https://www.myntra.com/sweaters/hm/1/buy",
                        899,
                    ),
                ]

            return httpx.Response(200, json={"shopping_results": items})

        provider = SerpApiShoppingProvider(
            api_key="test_serpapi_key_123456",
            cache=ShoppingQueryCache(default_ttl_seconds=300),
            transport=httpx.MockTransport(handler),
        )

        f = ShoppingFilter(query="Oversized beige sweaters under ₹1,000")
        res = asyncio.run(asearch_and_rank_products(f, provider_override=provider))

        self.assertTrue(res["ok"])
        # 1 broad + 3 targeted (Westside, Max Fashion, Savana); Amazon & Meesho already had >=2 hits!
        self.assertEqual(res["search_metadata"]["api_calls_made"], 4)
        self.assertFalse(res["search_metadata"]["cache_hit"])

        products = res["products"]
        retailers_found = {p["retailer_id"] for p in products}
        self.assertEqual(
            retailers_found,
            {"amazon_in", "westside", "meesho", "max_fashion", "savana"},
        )
        # All prices strictly <= 1000 and no Flipkart/Myntra leaked
        for p in products:
            self.assertIsNotNone(p["price"])
            self.assertLessEqual(p["price"], 1000.0)
            self.assertEqual(p["currency"], "INR")
            self.assertTrue(p["product_url"].startswith("https://"))
            self.assertNotIn("myntra", p["product_url"])
            self.assertNotIn("flipkart", p["product_url"])

        # Second identical search MUST hit query cache (0 extra HTTP calls)
        before_count = len(recorded_requests)
        res2 = asyncio.run(asearch_and_rank_products(f, provider_override=provider))
        self.assertTrue(res2["search_metadata"]["cache_hit"])
        self.assertEqual(len(recorded_requests), before_count)

    def test_06_partial_failure_does_not_break_other_retailers(self) -> None:
        """Verify that if Westside times out and Savana returns 500, Amazon/Meesho/Max still succeed."""
        def handler(request: httpx.Request) -> httpx.Response:
            q = request.url.params.get("q", "").lower()
            if "westside" in q:
                raise httpx.ReadTimeout("Simulated Westside timeout")
            if "savana" in q:
                return httpx.Response(500, json={"error": "Upstream provider failure"})
            if "max fashion" in q:
                return httpx.Response(
                    200,
                    json={
                        "shopping_results": [
                            _mock_serp_item(
                                "mx_tr",
                                "Max Black Wide-Leg Pleated Trousers",
                                "Max Fashion",
                                "https://www.maxfashion.in/in/en/p/black-trousers",
                                1299,
                            )
                        ]
                    },
                )
            # Broad query covers Amazon & Meesho
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        _mock_serp_item(
                            "a_tr1",
                            "Symbol Black Wide-Leg Trousers",
                            "Amazon.in",
                            "https://www.amazon.in/dp/B0BLK1",
                            1199,
                        ),
                        _mock_serp_item(
                            "a_tr2",
                            "Kotty Women Black Wide-Leg Trousers",
                            "Amazon.in",
                            "https://www.amazon.in/dp/B0BLK2",
                            899,
                        ),
                        _mock_serp_item(
                            "m_tr1",
                            "Meesho Black High-Waist Wide-Leg Trousers",
                            "Meesho",
                            "https://www.meesho.com/black-trousers/p/mt1",
                            599,
                        ),
                        _mock_serp_item(
                            "m_tr2",
                            "Meesho Black Flared Wide-Leg Pants",
                            "Meesho",
                            "https://www.meesho.com/black-trousers/p/mt2",
                            699,
                        ),
                    ]
                },
            )

        provider = SerpApiShoppingProvider(
            api_key="test_serpapi_key_123456",
            cache=ShoppingQueryCache(default_ttl_seconds=300),
            transport=httpx.MockTransport(handler),
        )
        f = ShoppingFilter(query="Black wide-leg trousers under ₹1,500")
        res = asyncio.run(asearch_and_rank_products(f, provider_override=provider))

        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["count"], 5)

        status_map = {s["retailer_id"]: s for s in res["retailer_statuses"]}
        self.assertEqual(status_map["amazon_in"]["status"], "success")
        self.assertEqual(status_map["meesho"]["status"], "success")
        self.assertEqual(status_map["max_fashion"]["status"], "success")
        self.assertEqual(status_map["westside"]["status"], "timeout")
        self.assertEqual(status_map["savana"]["status"], "error")
        self.assertIsNotNone(status_map["westside"]["error"])
        self.assertIsNotNone(status_map["savana"]["error"])

    def test_07_multi_retailer_subset_and_single_retailer_credit_saving(self) -> None:
        """Selecting a single retailer makes only 1 API call; selecting 2 searches only those 2."""
        calls: List[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            q = request.url.params.get("q", "")
            calls.append(q)
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        _mock_serp_item(
                            "sav_top",
                            "Savana Korean-Style Square Neck College Top",
                            "Savana",
                            "https://www.savana.com/details/korean-top",
                            690,
                        )
                    ]
                },
            )

        provider = SerpApiShoppingProvider(
            api_key="test_serpapi_key_123456",
            cache=ShoppingQueryCache(default_ttl_seconds=300),
            transport=httpx.MockTransport(handler),
        )
        f = ShoppingFilter(
            query="Korean-style tops for college under ₹800",
            retailers=["savana"],
        )
        res = asyncio.run(asearch_and_rank_products(f, provider_override=provider))

        self.assertTrue(res["ok"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(res["search_metadata"]["api_calls_made"], 1)
        self.assertEqual(len(res["products"]), 1)
        self.assertEqual(res["products"][0]["retailer_id"], "savana")

    def test_07b_serpapi_no_results_message_treated_as_empty_not_error(self) -> None:
        """SerpApi's 'Google hasn't returned any results' maps cleanly to status='empty'."""
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"error": "Google hasn't returned any results for this query."},
            )

        provider = SerpApiShoppingProvider(
            api_key="test_serpapi_key_123456",
            cache=ShoppingQueryCache(default_ttl_seconds=0),
            transport=httpx.MockTransport(handler),
        )
        res = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="ultra rare item", retailers=["westside"]),
                provider_override=provider,
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["count"], 0)
        self.assertEqual(res["retailer_statuses"][0]["status"], "empty")
        self.assertIsNone(res["retailer_statuses"][0]["error"])

    def test_08_color_filter_and_no_fabricated_fields(self) -> None:
        """Verify color filter works and missing image/brand/availability are not fabricated."""
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        {
                            "product_id": "raw_white_1",
                            "title": "Women White Casual Cotton Shirt",
                            "source": "Max Fashion",
                            "link": "https://www.maxfashion.in/in/en/p/white-shirt",
                            "price": "₹799",
                            # No thumbnail, no brand, no delivery/stock
                        },
                        {
                            "product_id": "raw_red_2",
                            "title": "Women Red Casual Cotton Shirt",
                            "source": "Max Fashion",
                            "link": "https://www.maxfashion.in/in/en/p/red-shirt",
                            "price": "₹799",
                        },
                    ]
                },
            )

        provider = SerpApiShoppingProvider(
            api_key="test_serpapi_key_123456",
            cache=ShoppingQueryCache(default_ttl_seconds=0),
            transport=httpx.MockTransport(handler),
        )
        f = ShoppingFilter(
            query="casual shirts for women under ₹1,000",
            retailers=["max_fashion"],
            color="white",
        )
        res = asyncio.run(asearch_and_rank_products(f, provider_override=provider))

        self.assertTrue(res["ok"])
        self.assertEqual(len(res["products"]), 1)
        p = res["products"][0]
        self.assertEqual(p["title"], "Women White Casual Cotton Shirt")
        self.assertEqual(p["image_url"], "")  # Not fabricated with fake stock image
        self.assertIsNone(p["brand"])  # Not fabricated
        self.assertIsNone(p["in_stock"])  # Not fabricated

    def test_09_no_mock_fallback_when_live_mode_unconfigured(self) -> None:
        """When live mode is active without API keys, never silently serve demo catalog."""
        with patch.dict(
            os.environ,
            {
                "SHOPPING_SEARCH_PROVIDER": "serpapi",
                "SERPAPI_API_KEY": "",
                "OPENWEBNINJA_API_KEY": "",
            },
            clear=False,
        ):
            provider = get_active_provider()
            self.assertEqual(provider.provider_id, "hybrid_multi_provider")
            self.assertFalse(provider.is_configured)

            res = search_and_rank_products(
                ShoppingFilter(query="Floral summer dresses under ₹1,200"),
                provider_override=provider,
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["products"], [])
            self.assertIn("SERPAPI_API_KEY", res.get("error", ""))

        with patch.dict(
            os.environ,
            {"SHOPPING_SEARCH_PROVIDER": "serpapi_only", "SERPAPI_API_KEY": ""},
            clear=False,
        ):
            serp_only = get_active_provider()
            self.assertEqual(serp_only.provider_id, "serpapi_google_shopping")
            self.assertFalse(serp_only.is_configured)

    def test_10_profile_ranking_color_harmony_and_non_dogmatic_body_guidance(self) -> None:
        """Verify profile-aware ranking prioritizes palette harmony without rigid fit claims."""
        warm_user = UserProfileContext(
            user_id="test_user_warm",
            skin_tone_category="Intermediate",
            undertone_code="warm",
            palette_name="Warm Autumn",
            palette_core_colors=[{"name": "Rust", "hex": "#C85A17"}],
            body_proportion="shoulder_dominant",
            preferred_styles=["casual"],
            budget_tier="mid",
        )
        candidates = self.catalog_provider.search_products(ShoppingFilter(category="tops"))
        scored = self.ranking_engine.rank_products(candidates, warm_user)

        self.assertGreater(len(scored), 0)
        self.assertIn("Rust", scored[0].product.title + (scored[0].product.color or ""))
        self.assertGreaterEqual(scored[0].match_score, 80)
        for s in scored:
            self.assertNotIn("fits perfectly", s.match_reason.lower())

    def test_11_offline_catalog_covers_all_five_canonical_retailers(self) -> None:
        """Offline demo catalog (explicit mode only) also aligns with all 5 canonical retailers."""
        retailer_ids = {item["retailer_id"] for item in VERIFIED_INDIA_CATALOG}
        self.assertEqual(retailer_ids, set(CANONICAL_RETAILER_IDS))

    def test_12_security_profile_fetch_requires_auth_and_no_secret_leak(self) -> None:
        """Verify profile retrieval requires auth and config endpoint never exposes SERPAPI_API_KEY."""
        ctx = fetch_user_profile_context_from_supabase("unauthenticated_user_id", auth_header=None)
        self.assertIsNone(ctx.skin_tone_category)
        self.assertEqual(ctx.preferred_styles, [])

        with patch.dict(
            os.environ,
            {
                "SERPAPI_API_KEY": "super_secret_key_should_never_leak_999",
                "OPENWEBNINJA_API_KEY": "ak_super_secret_own_key_never_leak_888",
            },
            clear=False,
        ):
            info = get_provider_status_info()
            serialized = json.dumps(info)
            self.assertNotIn("super_secret_key_should_never_leak_999", serialized)
            self.assertNotIn("ak_super_secret_own_key_never_leak_888", serialized)

    def test_13_http_api_endpoints_with_mocked_provider(self) -> None:
        """Verify GET /api/shopping/config and POST /api/shopping/search over real HTTP."""
        from backend.ui import PersonalAnalysisHandler

        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        _mock_serp_item(
                            "fl_1",
                            "Meesho Floral Cotton Summer Dress",
                            "Meesho",
                            "https://www.meesho.com/floral-summer-dress/p/fl1",
                            799,
                        ),
                        _mock_serp_item(
                            "fl_2",
                            "Amazon Floral Chiffon Summer Midi Dress",
                            "Amazon.in",
                            "https://www.amazon.in/dp/B0FLDRESS",
                            1099,
                        ),
                    ]
                },
            )

        mock_provider = SerpApiShoppingProvider(
            api_key="test_key_http_123456",
            cache=ShoppingQueryCache(default_ttl_seconds=60),
            transport=httpx.MockTransport(mock_handler),
        )

        server = ThreadingHTTPServer(("127.0.0.1", 0), PersonalAnalysisHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with patch(
                "backend.shopping.service.get_active_provider",
                return_value=mock_provider,
            ):
                # 1. GET /api/shopping/config
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/shopping/config", timeout=5) as resp:
                    self.assertEqual(resp.status, HTTPStatus.OK)
                    cfg = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(cfg["ok"])
                self.assertEqual(
                    [r["id"] for r in cfg["supported_retailers"]],
                    ["all", "amazon_in", "westside", "meesho", "max_fashion", "savana"],
                )
                self.assertNotIn("test_key_http_123456", json.dumps(cfg))

                # 2. POST /api/shopping/search
                payload = {
                    "query": "Floral summer dresses under ₹1,200",
                    "retailers": ["amazon_in", "meesho"],
                    "category": "dresses",
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/shopping/search",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, HTTPStatus.OK)
                    data = json.loads(resp.read().decode("utf-8"))

                self.assertTrue(data["ok"])
                self.assertEqual(data["count"], 2)
                self.assertEqual(data["parsed_filters"]["max_price"], 1200.0)
                self.assertIn("retailer_statuses", data)
                self.assertIn("search_metadata", data)
                self.assertIn("search_duration_ms", data)
                self.assertEqual(
                    {p["retailer_id"] for p in data["products"]},
                    {"amazon_in", "meesho"},
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


def _mock_amazon_item(
    asin: str,
    title: str,
    price: str = "₹799",
    original_price: str | None = "₹1,499",
    rating: str | None = "4.2",
    num_ratings: int | None = 312,
    photo: str | None = "https://m.media-amazon.com/images/I/test.jpg",
    delivery: str | None = "FREE delivery Thu, 25 Dec",
    has_variations: bool | None = True,
    url: str | None = None,
) -> Dict[str, Any]:
    return {
        "asin": asin,
        "product_title": title,
        "product_price": price,
        "product_original_price": original_price,
        "currency": "INR",
        "product_star_rating": rating,
        "product_num_ratings": num_ratings,
        "product_url": url if url is not None else f"https://www.amazon.in/dp/{asin}",
        "product_photo": photo,
        "delivery": delivery,
        "is_prime": True,
        "is_best_seller": False,
        "is_amazon_choice": False,
        "has_variations": has_variations,
        "sales_volume": "200+ bought in past month",
    }


def _mock_own_product_item(
    product_id: str,
    title: str,
    store_name: str,
    price: str = "₹899",
    original_price: str | None = "₹1,299",
    page_url: str | None = None,
) -> Dict[str, Any]:
    return {
        "product_id": product_id,
        "product_title": title,
        "price": price,
        "original_price": original_price,
        "on_sale": bool(original_price),
        "product_page_url": page_url
        or f"https://www.google.com/search?ibp=oshop&q=test&prds=pid:{product_id}&gl=in",
        "product_photos": ["https://encrypted-tbn0.gstatic.com/shopping?q=own_test"],
        "store_name": store_name,
        "product_rating": 4.1,
        "product_num_reviews": 84,
        "shipping": "Free delivery",
    }


class TestMultiProviderPhase2A(unittest.TestCase):
    """
    Phase 2A Multi-Provider Option B test suite (100% mocked, 0 live API credits).
    Covers all 15 required scenarios: Amazon Data success/auth/429/timeout/missing-fields,
    ASIN deduplication, direct URL classification, SerpApi healthy no-fallback,
    SerpApi 429/5xx/timeout failover, Amazon failure resilience, All Retailers routing,
    post-merge budget enforcement, and telemetry/caching.
    """

    def setUp(self) -> None:
        clear_shopping_cache()
        clear_openwebninja_amazon_cache()
        clear_openwebninja_product_cache()
        get_usage_tracker().clear()

    def test_01_amazon_data_successful_response(self) -> None:
        """1. Amazon Data returns rich Amazon India ProductCandidate with ASIN & direct URL."""
        seen_headers: Dict[str, str] = {}
        seen_params: Dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.update(dict(request.headers))
            seen_params.update(dict(request.url.params))
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "domain": "www.amazon.in",
                        "country": "IN",
                        "products": [
                            _mock_amazon_item(
                                "B0CXYZ1234",
                                "Symbol Women Oversized Beige Knit Sweater",
                                price="₹849",
                                original_price="₹1,699",
                                rating="4.4",
                                num_ratings=510,
                            )
                        ],
                    },
                },
            )

        provider = OpenWebNinjaAmazonProvider(
            api_key="ak_test_key_never_logged",
            cache=ShoppingQueryCache(default_ttl_seconds=300),
            transport=httpx.MockTransport(handler),
        )
        res = asyncio.run(
            provider.asearch_with_metadata(
                ShoppingFilter(query="Oversized beige sweaters under ₹1,000", retailers=["amazon_in"])
            )
        )

        self.assertEqual(seen_headers.get("x-api-key"), "ak_test_key_never_logged")
        self.assertEqual(seen_params.get("country"), "IN")
        self.assertEqual(seen_params.get("page"), "1")
        self.assertIsNone(res.error)
        self.assertEqual(len(res.candidates), 1)

        p = res.candidates[0]
        self.assertEqual(p.retailer_id, "amazon_in")
        self.assertEqual(p.asin, "B0CXYZ1234")
        self.assertEqual(p.product_url, "https://www.amazon.in/dp/B0CXYZ1234")
        self.assertEqual(p.url_type, URL_TYPE_DIRECT_PRODUCT)
        self.assertEqual(p.price, 849.0)
        self.assertEqual(p.original_price, 1699.0)
        self.assertEqual(p.formatted_price, "₹849")
        self.assertEqual(p.formatted_original_price, "₹1,699")
        self.assertEqual(p.currency, "INR")
        self.assertEqual(p.rating, 4.4)
        self.assertEqual(p.reviews, 510)
        self.assertTrue(p.in_stock)
        self.assertIn("FREE delivery", p.availability or "")
        self.assertTrue(p.has_variations)
        self.assertEqual(p.source_provider, "openwebninja_amazon_data")
        self.assertTrue(p.raw_attributes.get("is_prime"))
        self.assertNotIn("ak_test_key_never_logged", json.dumps(p.to_dict()))

    def test_02_amazon_data_auth_failure(self) -> None:
        """2. Amazon Data HTTP 401/403 returns structured ERROR_AUTH without crashing or leaking key."""
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"message": "You are not subscribed to this API."})

        provider = OpenWebNinjaAmazonProvider(
            api_key="ak_secret_403_test",
            cache=ShoppingQueryCache(default_ttl_seconds=0),
            transport=httpx.MockTransport(handler),
        )
        res = asyncio.run(
            provider.asearch_with_metadata(ShoppingFilter(query="beige sweater", retailers=["amazon_in"]))
        )
        self.assertEqual(res.candidates, [])
        self.assertEqual(res.error_category, ERROR_AUTH)
        self.assertEqual(res.retailer_statuses[0].status, "error")
        self.assertNotIn("ak_secret_403_test", res.error or "")

    def test_03_amazon_data_rate_limiting(self) -> None:
        """3. Amazon Data HTTP 429 categorizes cleanly as ERROR_RATE_LIMIT with no infinite retries."""
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(429, json={"message": "Too Many Requests"})

        provider = OpenWebNinjaAmazonProvider(
            api_key="ak_secret_429_test",
            cache=ShoppingQueryCache(default_ttl_seconds=0),
            transport=httpx.MockTransport(handler),
        )
        res = asyncio.run(
            provider.asearch_with_metadata(ShoppingFilter(query="black trousers", retailers=["amazon_in"]))
        )
        self.assertEqual(calls, 1)  # No retry storm
        self.assertEqual(res.candidates, [])
        self.assertEqual(res.error_category, ERROR_RATE_LIMIT)
        self.assertEqual(res.retailer_statuses[0].status, "error")

    def test_04_amazon_data_timeout(self) -> None:
        """4. Amazon Data timeout returns status='timeout' and ERROR_TIMEOUT."""
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Simulated Amazon Data timeout")

        provider = OpenWebNinjaAmazonProvider(
            api_key="ak_secret_timeout_test",
            cache=ShoppingQueryCache(default_ttl_seconds=0),
            transport=httpx.MockTransport(handler),
        )
        res = asyncio.run(
            provider.asearch_with_metadata(ShoppingFilter(query="casual tops", retailers=["amazon_in"]))
        )
        self.assertEqual(res.candidates, [])
        self.assertEqual(res.error_category, ERROR_TIMEOUT)
        self.assertEqual(res.retailer_statuses[0].status, "timeout")

    def test_05_amazon_data_missing_fields_handled_safely(self) -> None:
        """5. Missing/null Amazon product fields never crash and are never fabricated."""
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "domain": "www.amazon.in",
                        "products": [
                            {
                                "asin": "B0MINIMAL1",
                                "product_title": "Minimal Cotton Top",
                                "product_price": "₹599",
                                "product_original_price": None,
                                "currency": "INR",
                                "product_star_rating": None,
                                "product_num_ratings": None,
                                "product_url": "",  # Built from verified ASIN + www.amazon.in domain
                                "product_photo": None,
                                "delivery": None,
                                "has_variations": None,
                            },
                            {
                                # Unusable record missing title & ASIN -> skipped safely
                                "asin": None,
                                "product_title": "",
                                "product_price": None,
                            },
                        ],
                    },
                },
            )

        provider = OpenWebNinjaAmazonProvider(
            api_key="ak_test_missing",
            cache=ShoppingQueryCache(default_ttl_seconds=0),
            transport=httpx.MockTransport(handler),
        )
        res = asyncio.run(
            provider.asearch_with_metadata(ShoppingFilter(query="cotton top", retailers=["amazon_in"]))
        )
        self.assertEqual(len(res.candidates), 1)
        p = res.candidates[0]
        self.assertEqual(p.asin, "B0MINIMAL1")
        self.assertEqual(p.product_url, "https://www.amazon.in/dp/B0MINIMAL1")
        self.assertEqual(p.url_type, URL_TYPE_DIRECT_PRODUCT)
        self.assertIsNone(p.image_url)
        self.assertIsNone(p.original_price)
        self.assertIsNone(p.rating)
        self.assertIsNone(p.reviews)
        self.assertIsNone(p.availability)
        self.assertIsNone(p.brand)

    def test_06_asin_and_conservative_deduplication(self) -> None:
        """
        6. ASIN-based merge prefers direct URL & richer metadata while keeping provenance.
        Non-Amazon products with different brands are NEVER merged.
        """
        serp_amazon = ProductCandidate(
            id="serp_amz_1",
            title="Symbol Women Oversized Beige Sweater",
            retailer="Amazon India",
            retailer_id="amazon_in",
            category="tops",
            product_url="https://www.google.com/search?ibp=oshop&q=symbol+sweater&gl=in",
            url_type=URL_TYPE_GOOGLE_OFFER,
            image_url="https://encrypted-tbn0.gstatic.com/thumb.jpg",
            price=849.0,
            brand="Symbol",
            asin="B0DUP12345",
            source_provider="serpapi_google_shopping",
        )
        own_amazon = ProductCandidate(
            id="own_amz_B0DUP12345",
            title="Symbol Women Oversized Beige Sweater",
            retailer="Amazon India",
            retailer_id="amazon_in",
            category="tops",
            product_url="https://www.amazon.in/dp/B0DUP12345",
            url_type=URL_TYPE_DIRECT_PRODUCT,
            image_url="https://m.media-amazon.com/images/I/hd.jpg",
            price=849.0,
            original_price=1499.0,
            rating=4.5,
            reviews=210,
            availability="FREE delivery Tomorrow",
            asin="B0DUP12345",
            brand=None,  # Amazon Data lacks explicit brand -> should inherit 'Symbol' from SerpApi!
            source_provider="openwebninja_amazon_data",
        )
        # Different-brand similar non-Amazon products MUST stay separate
        westside_a = ProductCandidate(
            id="w_a",
            title="Women Beige Knit Sweater",
            retailer="Westside",
            retailer_id="westside",
            category="tops",
            product_url="https://www.google.com/search?ibp=oshop&q=w_a",
            image_url=None,
            price=999.0,
            brand="LOV",
            source_provider="serpapi_google_shopping",
        )
        westside_b = ProductCandidate(
            id="w_b",
            title="Women Beige Knit Sweater",
            retailer="Westside",
            retailer_id="westside",
            category="tops",
            product_url="https://www.google.com/search?ibp=oshop&q=w_b",
            image_url=None,
            price=999.0,
            brand="Nuon",
            source_provider="serpapi_google_shopping",
        )

        merged, stats = merge_and_deduplicate_products([serp_amazon, own_amazon, westside_a, westside_b])
        self.assertEqual(len(merged), 3)
        self.assertEqual(stats["asin_merges"], 1)
        self.assertEqual(stats["merged_duplicates"], 1)

        amz = [p for p in merged if p.retailer_id == "amazon_in"][0]
        self.assertEqual(amz.product_url, "https://www.amazon.in/dp/B0DUP12345")
        self.assertEqual(amz.url_type, URL_TYPE_DIRECT_PRODUCT)
        self.assertEqual(amz.original_price, 1499.0)
        self.assertEqual(amz.brand, "Symbol")  # Enriched from SerpApi without losing Amazon Data fields
        self.assertEqual(amz.rating, 4.5)
        self.assertEqual(
            set(amz.raw_attributes.get("merged_providers", [])),
            {"openwebninja_amazon_data", "serpapi_google_shopping"},
        )

    def test_07_url_classification_and_verified_amazon_url_building(self) -> None:
        """7. URL classifier distinguishes direct, Google offer, category, search, and invalid URLs."""
        self.assertEqual(
            classify_product_url("https://www.amazon.in/dp/B09TEST123"),
            URL_TYPE_DIRECT_PRODUCT,
        )
        self.assertEqual(
            classify_product_url("https://www.google.com/search?ibp=oshop&q=sweater&gl=in"),
            URL_TYPE_GOOGLE_OFFER,
        )
        self.assertEqual(
            classify_product_url("https://www.westside.com/collections/women-sweaters"),
            URL_TYPE_CATEGORY,
        )
        self.assertEqual(
            classify_product_url("https://www.amazon.in/s?k=beige+sweater"),
            URL_TYPE_SEARCH,
        )
        self.assertEqual(classify_product_url("javascript:alert(1)"), URL_TYPE_INVALID)
        self.assertEqual(classify_product_url(""), URL_TYPE_INVALID)

        # ASIN extraction & safe URL construction
        self.assertEqual(extract_asin("https://www.amazon.in/Product-Name/dp/B09TEST123/ref=sr_1_1"), "B09TEST123")
        self.assertEqual(
            build_verified_amazon_in_url(None, "b09test123", "www.amazon.in"),
            "https://www.amazon.in/dp/B09TEST123",
        )
        # Reject non-India domain and invalid ASINs
        self.assertIsNone(build_verified_amazon_in_url(None, "B09TEST123", "www.amazon.com"))
        self.assertIsNone(build_verified_amazon_in_url(None, "BAD", "www.amazon.in"))

    def test_08_serpapi_success_never_triggers_fallback(self) -> None:
        """8. When SerpApi succeeds (with results OR empty), Product Search fallback gets 0 calls."""
        fallback_calls = 0

        def serp_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        _mock_serp_item(
                            "w_ok",
                            "Westside Floral Summer Dress",
                            "Westside",
                            "https://www.westside.com/products/floral-dress",
                            1150,
                        )
                    ]
                },
            )

        def serp_empty_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"error": "Google hasn't returned any results for this query."})

        def fb_handler(request: httpx.Request) -> httpx.Response:
            nonlocal fallback_calls
            fallback_calls += 1
            return httpx.Response(200, json={"status": "OK", "data": {"products": []}})

        router_ok = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_handler)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_handler)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_handler)
            ),
        )
        res_ok = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="floral dress under ₹1,200", retailers=["westside"]),
                provider_override=router_ok,
            )
        )
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["count"], 1)
        self.assertFalse(res_ok["search_metadata"]["fallback_activated"])
        self.assertEqual(fallback_calls, 0)  # Neither Amazon Data nor Product Search called!

        # Empty valid response from SerpApi must ALSO not trigger fallback
        router_empty = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_empty_handler)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_handler)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_handler)
            ),
        )
        res_empty = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="nonexistent xyz dress", retailers=["westside"]),
                provider_override=router_empty,
            )
        )
        self.assertTrue(res_empty["ok"])
        self.assertEqual(res_empty["count"], 0)
        self.assertFalse(res_empty["search_metadata"]["fallback_activated"])
        self.assertEqual(fallback_calls, 0)

    def test_09_serpapi_429_triggers_product_search_fallback(self) -> None:
        """9. SerpApi HTTP 429 activates OpenWeb Ninja Product Search v2 failover."""
        fb_calls = 0

        def serp_429(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"error": "Your account has run out of searches."})

        def fb_ok(request: httpx.Request) -> httpx.Response:
            nonlocal fb_calls
            fb_calls += 1
            self.assertEqual(request.url.params.get("country"), "in")
            self.assertEqual(request.url.params.get("language"), "en")
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "products": [
                            _mock_own_product_item("fb_1", "Meesho White Casual Shirt", "Meesho", price="₹549")
                        ]
                    },
                },
            )

        router = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_429)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_ok)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_ok)
            ),
        )
        res = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="White casual shirts under ₹1,000", retailers=["meesho"]),
                provider_override=router,
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(fb_calls, 1)
        self.assertTrue(res["search_metadata"]["fallback_activated"])
        self.assertEqual(res["search_metadata"]["fallback_provider_id"], "openwebninja_product_search")
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["products"][0]["retailer_id"], "meesho")
        self.assertEqual(res["products"][0]["source_provider"], "openwebninja_product_search")

    def test_10_serpapi_5xx_triggers_fallback(self) -> None:
        """10. SerpApi HTTP 503 triggers OpenWeb Ninja Product Search v2 failover."""
        def serp_503(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "Service Unavailable"})

        def fb_ok(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "products": [
                            _mock_own_product_item("fb_sav", "Savana Korean Style Top", "Savana", price="₹749")
                        ]
                    },
                },
            )

        router = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_503)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_ok)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_ok)
            ),
        )
        res = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="Korean style top under ₹800", retailers=["savana"]),
                provider_override=router,
            )
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["search_metadata"]["fallback_activated"])
        self.assertEqual(res["search_metadata"]["fallback_provider_id"], "openwebninja_product_search")
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["products"][0]["retailer_id"], "savana")

    def test_11_serpapi_timeout_triggers_fallback(self) -> None:
        """11. SerpApi timeout triggers OpenWeb Ninja Product Search v2 failover."""
        def serp_timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Simulated SerpApi timeout")

        def fb_ok(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "products": [
                            _mock_own_product_item("fb_max", "Max Fashion Black Wide Trousers", "Max Fashion", price="₹1,299")
                        ]
                    },
                },
            )

        router = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_timeout)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_ok)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_ok)
            ),
        )
        res = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="Black wide-leg trousers under ₹1,500", retailers=["max_fashion"]),
                provider_override=router,
            )
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["search_metadata"]["fallback_activated"])
        self.assertEqual(res["search_metadata"]["fallback_provider_id"], "openwebninja_product_search")
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["products"][0]["retailer_id"], "max_fashion")

    def test_12_amazon_failure_retains_serpapi_results(self) -> None:
        """
        12. When Amazon Data fails during All Retailers search, usable SerpApi Amazon +
        non-Amazon results are retained and search succeeds.
        Also verifies Amazon-only falls back cleanly to SerpApi when Amazon Data fails.
        """
        def amz_fail(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"message": "Amazon upstream 500"})

        def serp_ok(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        _mock_serp_item(
                            "serp_amz_keep",
                            "Symbol Beige Oversized Sweater",
                            "Amazon.in",
                            "https://www.amazon.in/dp/B0SERPKEEP",
                            899,
                        ),
                        _mock_serp_item(
                            "serp_meesho_keep",
                            "Meesho Beige Oversized Sweater",
                            "Meesho",
                            "https://www.meesho.com/beige-sweater/p/mk1",
                            549,
                        ),
                    ]
                },
            )

        router = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_ok)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(amz_fail)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(amz_fail)
            ),
        )

        # Case A: All Retailers retains SerpApi Amazon + Meesho
        res_all = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="Oversized beige sweater under ₹1,000", retailers=["amazon_in", "meesho"]),
                provider_override=router,
            )
        )
        self.assertTrue(res_all["ok"])
        self.assertEqual({p["retailer_id"] for p in res_all["products"]}, {"amazon_in", "meesho"})
        status_map = {s["retailer_id"]: s for s in res_all["retailer_statuses"]}
        self.assertEqual(status_map["amazon_in"]["status"], "success")
        self.assertEqual(status_map["meesho"]["status"], "success")

        # Case B: Amazon-only falls back to SerpApi
        res_amz = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="Oversized beige sweater under ₹1,000", retailers=["amazon_in"]),
                provider_override=router,
            )
        )
        self.assertTrue(res_amz["ok"])
        self.assertTrue(res_amz["search_metadata"]["fallback_activated"])
        self.assertEqual(res_amz["search_metadata"]["fallback_provider_id"], "serpapi_google_shopping")
        self.assertEqual(res_amz["count"], 1)
        self.assertEqual(res_amz["products"][0]["retailer_id"], "amazon_in")

    def test_13_all_retailers_routing_and_amazon_only_zero_serpapi_calls(self) -> None:
        """
        13. Verifies Option B routing rules:
        - All Retailers combines Amazon Data + SerpApi, merges ASIN duplicates, and skips
          redundant SerpApi targeted Amazon fan-out.
        - Amazon-only uses Amazon Data directly with 0 SerpApi calls.
        """
        serp_queries: List[str] = []
        amz_calls = 0
        fb_calls = 0

        def serp_handler(request: httpx.Request) -> httpx.Response:
            q = request.url.params.get("q", "")
            serp_queries.append(q)
            low = q.lower()
            if "westside" in low:
                return httpx.Response(
                    200,
                    json={
                        "shopping_results": [
                            _mock_serp_item("w1", "Westside Beige Sweater", "Westside", "https://www.westside.com/products/s1", 999)
                        ]
                    },
                )
            if "max fashion" in low:
                return httpx.Response(
                    200,
                    json={
                        "shopping_results": [
                            _mock_serp_item("mx1", "Max Beige Sweater", "Max Fashion", "https://www.maxfashion.in/in/en/p/s1", 899)
                        ]
                    },
                )
            if "savana" in low:
                return httpx.Response(
                    200,
                    json={
                        "shopping_results": [
                            _mock_serp_item("s1", "Savana Beige Sweater", "Savana", "https://www.savana.com/details/s1", 950)
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        # Duplicate ASIN with Amazon Data (should merge!)
                        _mock_serp_item(
                            "serp_dup",
                            "Symbol Oversized Beige Sweater",
                            "Amazon.in",
                            "https://www.amazon.in/dp/B0MERGE001",
                            799,
                        ),
                        _mock_serp_item("m1", "Meesho Beige Sweater 1", "Meesho", "https://www.meesho.com/s1/p/m1", 599),
                        _mock_serp_item("m2", "Meesho Beige Sweater 2", "Meesho", "https://www.meesho.com/s2/p/m2", 649),
                    ]
                },
            )

        def amz_handler(request: httpx.Request) -> httpx.Response:
            nonlocal amz_calls
            amz_calls += 1
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "domain": "www.amazon.in",
                        "products": [
                            _mock_amazon_item("B0MERGE001", "Symbol Oversized Beige Sweater", price="₹799", original_price="₹1,499"),
                            _mock_amazon_item("B0UNIQUE02", "Kazo Beige Ribbed Sweater", price="₹949", original_price="₹1,799"),
                        ],
                    },
                },
            )

        def fb_handler(request: httpx.Request) -> httpx.Response:
            nonlocal fb_calls
            fb_calls += 1
            return httpx.Response(200, json={"status": "OK", "data": {"products": []}})

        router = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_handler)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(amz_handler)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(fb_handler)
            ),
        )

        res = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="Oversized beige sweater under ₹1,000"),
                provider_override=router,
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(amz_calls, 1)
        self.assertEqual(fb_calls, 0)
        self.assertFalse(res["search_metadata"]["fallback_activated"])
        # Verify SerpApi NEVER sent a targeted Amazon query (skipped because Amazon Data handled it)
        self.assertFalse(any("amazon" in q.lower() for q in serp_queries))
        # Verify all 5 retailers returned products and ASIN duplicate was merged
        self.assertEqual(
            {p["retailer_id"] for p in res["products"]},
            {"amazon_in", "westside", "meesho", "max_fashion", "savana"},
        )
        self.assertEqual(res["search_metadata"]["dedupe_stats"]["asin_merges"], 1)

        # Now verify Amazon-only executes 0 SerpApi calls
        serp_before = len(serp_queries)
        res_only_amz = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(query="Oversized beige sweater under ₹1,000", retailers=["amazon_in"]),
                provider_override=router,
            )
        )
        self.assertTrue(res_only_amz["ok"])
        self.assertEqual(len(serp_queries), serp_before)  # 0 SerpApi calls!
        self.assertEqual(res_only_amz["count"], 2)
        self.assertTrue(all(p["url_type"] == URL_TYPE_DIRECT_PRODUCT for p in res_only_amz["products"]))

    def test_14_budget_filtering_enforced_after_provider_merging(self) -> None:
        """14. Strict min_price and max_price filtering is enforced across combined providers."""
        def serp_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "shopping_results": [
                        _mock_serp_item("m_low", "Meesho Cheap Trousers", "Meesho", "https://www.meesho.com/p/1", 499),
                        _mock_serp_item("m_in", "Meesho Black Wide Trousers", "Meesho", "https://www.meesho.com/p/2", 950),
                        _mock_serp_item("m_high", "Meesho Luxury Trousers", "Meesho", "https://www.meesho.com/p/3", 2100),
                    ]
                },
            )

        def amz_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "domain": "www.amazon.in",
                        "products": [
                            _mock_amazon_item("B0LOW00001", "Amazon Cheap Trousers", price="₹550"),
                            _mock_amazon_item("B0IN000002", "Amazon Black Wide Trousers", price="₹1,299"),
                            _mock_amazon_item("B0HIGH0003", "Amazon Expensive Trousers", price="₹2,499"),
                        ],
                    },
                },
            )

        router = HybridShoppingRouter(
            serpapi_provider=SerpApiShoppingProvider(
                api_key="serp_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(serp_handler)
            ),
            amazon_provider=OpenWebNinjaAmazonProvider(
                api_key="own_test", cache=ShoppingQueryCache(default_ttl_seconds=0), transport=httpx.MockTransport(amz_handler)
            ),
            product_fallback_provider=OpenWebNinjaProductSearchProvider(
                api_key="", cache=ShoppingQueryCache(default_ttl_seconds=0)
            ),
        )
        res = asyncio.run(
            asearch_and_rank_products(
                ShoppingFilter(
                    query="Black wide-leg trousers",
                    retailers=["amazon_in", "meesho"],
                    min_price=800,
                    max_price=1500,
                ),
                provider_override=router,
            )
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["count"], 2)
        for p in res["products"]:
            self.assertGreaterEqual(p["price"], 800.0)
            self.assertLessEqual(p["price"], 1500.0)

    def test_15_independent_provider_caching_and_usage_tracking(self) -> None:
        """15. Provider caches operate independently and usage tracker records local estimates cleanly."""
        amz_calls = 0

        def amz_handler(request: httpx.Request) -> httpx.Response:
            nonlocal amz_calls
            amz_calls += 1
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "data": {
                        "domain": "www.amazon.in",
                        "products": [_mock_amazon_item("B0CACHE001", "Amazon White Casual Shirt", price="₹749")],
                    },
                },
            )

        amz = OpenWebNinjaAmazonProvider(
            api_key="ak_cache_test",
            cache=ShoppingQueryCache(default_ttl_seconds=300),
            transport=httpx.MockTransport(amz_handler),
        )
        f = ShoppingFilter(query="White casual shirt under ₹1,000", retailers=["amazon_in"])

        r1 = asyncio.run(amz.asearch_with_metadata(f))
        r2 = asyncio.run(amz.asearch_with_metadata(f))
        self.assertEqual(amz_calls, 1)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(r2.api_calls_made, 0)

        summary = get_usage_tracker().get_summary()
        self.assertIn("estimated", summary["note"].lower())
        amz_stats = summary["by_provider"]["openwebninja_amazon_data"]
        self.assertEqual(amz_stats["estimated_requests"], 1)
        self.assertEqual(amz_stats["cache_hits"], 1)
        self.assertEqual(amz_stats["cache_misses"], 1)


if __name__ == "__main__":
    unittest.main()
