"""
Verified India Fashion Catalog Provider (Offline / Demo Mode Only).
Provides a deterministic local catalog across the five canonical Indian fashion
retailers: Amazon India, Westside, Meesho, Max Fashion, and Savana.

IMPORTANT: Never silently returned as live results when live search mode is active.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from ..retailers import (
    RETAILER_REGISTRY,
    matches_color_filter,
    normalize_retailer_list,
    parse_shopping_query,
)
from .base import BaseProductSearchProvider

VERIFIED_INDIA_CATALOG: List[Dict[str, Any]] = [
    # --- AMAZON INDIA ---
    {
        "id": "cat_amzn_top_01",
        "title": "BIBA Women's Printed Cotton Blend Tunic Top",
        "retailer": "Amazon India",
        "retailer_id": "amazon_in",
        "category": "tops",
        "product_url": "https://www.amazon.in/dp/B09V7N7R7Q",
        "image_url": "https://images.unsplash.com/photo-1539571696357-5a69c17a67c6?w=600&auto=format&fit=crop",
        "price": 949.0,
        "currency": "INR",
        "color": "Olive Green",
        "color_hex": "#588157",
        "brand": "BIBA",
        "description": "Mandarin collar tunic with floral print and roll-up sleeves in lightweight cotton blend.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.2,
    },
    {
        "id": "cat_amzn_bot_02",
        "title": "AURELIA Women's Solid Rayon Cigarette Pants",
        "retailer": "Amazon India",
        "retailer_id": "amazon_in",
        "category": "bottoms",
        "product_url": "https://www.amazon.in/dp/B07XB79K99",
        "image_url": "https://images.unsplash.com/photo-1541099649105-f69ad21f3246?w=600&auto=format&fit=crop",
        "price": 649.0,
        "currency": "INR",
        "color": "Beige",
        "color_hex": "#D8C7B5",
        "brand": "Aurelia",
        "description": "Ankle-length slim fit trousers with elasticated back waistband and side pockets.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.2,
    },
    {
        "id": "cat_amzn_dr_03",
        "title": "FabAlley Women's Solid A-Line Midi Wrap Dress",
        "retailer": "Amazon India",
        "retailer_id": "amazon_in",
        "category": "dresses",
        "product_url": "https://www.amazon.in/dp/B08HJ7K8LM",
        "image_url": "https://images.unsplash.com/photo-1595777457583-95e059d581b8?w=600&auto=format&fit=crop",
        "price": 1150.0,
        "currency": "INR",
        "color": "Wine Red",
        "color_hex": "#842D40",
        "brand": "FabAlley",
        "description": "Surplice neckline wrap dress with flared skirt and tie waist closure in crepe fabric.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.2,
    },
    {
        "id": "cat_amzn_acc_04",
        "title": "Vincent Chase Polarized UV400 Cateye Sunglasses",
        "retailer": "Amazon India",
        "retailer_id": "amazon_in",
        "category": "accessories",
        "product_url": "https://www.amazon.in/dp/B08DFJK92L",
        "image_url": "https://images.unsplash.com/photo-1511499767150-a48a237f0083?w=600&auto=format&fit=crop",
        "price": 999.0,
        "currency": "INR",
        "color": "Tortoise Shell",
        "color_hex": "#5D3A1A",
        "brand": "Vincent Chase",
        "description": "Lightweight acetate frame with gradient brown lenses and UV400 protection.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.4,
    },
    # --- WESTSIDE ---
    {
        "id": "cat_westside_top_01",
        "title": "LOV by Westside Rust Ribbed Knit Casual Sweater",
        "retailer": "Westside",
        "retailer_id": "westside",
        "category": "tops",
        "product_url": "https://www.westside.com/collections/women-tops",
        "image_url": "https://images.unsplash.com/photo-1583391733956-3750e0ff4e8b?w=600&auto=format&fit=crop",
        "price": 999.0,
        "currency": "INR",
        "color": "Rust",
        "color_hex": "#C85A17",
        "brand": "LOV",
        "description": "Soft ribbed relaxed-fit knit top in warm rust tone with crew neckline.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.4,
    },
    {
        "id": "cat_westside_bot_02",
        "title": "Wardrobe by Westside Tailored Black Wide-Leg Trousers",
        "retailer": "Westside",
        "retailer_id": "westside",
        "category": "bottoms",
        "product_url": "https://www.westside.com/collections/women-trousers",
        "image_url": "https://images.unsplash.com/photo-1509631179647-0177331693ae?w=600&auto=format&fit=crop",
        "price": 1499.0,
        "currency": "INR",
        "color": "Black",
        "color_hex": "#211D22",
        "brand": "Wardrobe",
        "description": "High-waisted pleated wide-leg tailored black trousers for work and smart casual wear.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.5,
    },
    {
        "id": "cat_westside_ft_03",
        "title": "Luna Blu by Westside Tan Block Heel Mules",
        "retailer": "Westside",
        "retailer_id": "westside",
        "category": "footwear",
        "product_url": "https://www.westside.com/collections/women-footwear",
        "image_url": "https://images.unsplash.com/photo-1543163521-1bf539c55dd2?w=600&auto=format&fit=crop",
        "price": 1299.0,
        "currency": "INR",
        "color": "Tan Brown",
        "color_hex": "#9E694D",
        "brand": "Luna Blu",
        "description": "Slip-on mules with stacked block heel and cushioned insole.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.5,
    },
    # --- MEESHO ---
    {
        "id": "cat_meesho_top_01",
        "title": "Adrika Alluring Rayon Flared Peplum Top",
        "retailer": "Meesho",
        "retailer_id": "meesho",
        "category": "tops",
        "product_url": "https://www.meesho.com/adrika-alluring-tops/p/1z9abc",
        "image_url": "https://images.unsplash.com/photo-1503342217505-b0a15ec3261c?w=600&auto=format&fit=crop",
        "price": 389.0,
        "currency": "INR",
        "color": "Terracotta",
        "color_hex": "#D4A373",
        "brand": "Adrika",
        "description": "Soft viscose rayon printed peplum top with front buttons and gathered waistline.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.0,
    },
    {
        "id": "cat_meesho_dr_02",
        "title": "Aishani Floral Cotton Summer Midi Dress",
        "retailer": "Meesho",
        "retailer_id": "meesho",
        "category": "dresses",
        "product_url": "https://www.meesho.com/aishani-floral-summer-dress/p/23k4m",
        "image_url": "https://images.unsplash.com/photo-1572804013309-59a88b7e92f1?w=600&auto=format&fit=crop",
        "price": 699.0,
        "currency": "INR",
        "color": "Forest Green",
        "color_hex": "#344E41",
        "brand": "Aishani",
        "description": "Breathable floral summer midi dress with tiered flare hem.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.1,
    },
    {
        "id": "cat_meesho_bag_03",
        "title": "Voguish Velvet Embroidered Potli Bag",
        "retailer": "Meesho",
        "retailer_id": "meesho",
        "category": "bags",
        "product_url": "https://www.meesho.com/potli-clutch-ethnic/p/89jhq",
        "image_url": "https://images.unsplash.com/photo-1566150905458-1bf1fc113f0d?w=600&auto=format&fit=crop",
        "price": 349.0,
        "currency": "INR",
        "color": "Emerald Green",
        "color_hex": "#1B4332",
        "brand": "Voguish",
        "description": "Handcrafted festive potli pouch with pearl tassel drawstrings.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.2,
    },
    # --- MAX FASHION ---
    {
        "id": "cat_max_top_01",
        "title": "Max Women White Casual Cotton Button-Down Shirt",
        "retailer": "Max Fashion",
        "retailer_id": "max_fashion",
        "category": "tops",
        "product_url": "https://www.maxfashion.in/in/en/c/mxwomen-tops-shirts",
        "image_url": "https://images.unsplash.com/photo-1434389677669-e08b4cac3105?w=600&auto=format&fit=crop",
        "price": 799.0,
        "currency": "INR",
        "color": "White",
        "color_hex": "#FAF7F1",
        "brand": "Max",
        "description": "Crisp white relaxed casual shirt in breathable 100% cotton weave.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.3,
    },
    {
        "id": "cat_max_jw_02",
        "title": "Max Gold-Plated Minimalist Hoop Earrings Set",
        "retailer": "Max Fashion",
        "retailer_id": "max_fashion",
        "category": "jewellery",
        "product_url": "https://www.maxfashion.in/in/en/c/mxwomen-accessories",
        "image_url": "https://images.unsplash.com/photo-1535632066927-ab7c9ab60908?w=600&auto=format&fit=crop",
        "price": 399.0,
        "currency": "INR",
        "color": "Gold",
        "color_hex": "#D4AF37",
        "brand": "Max",
        "description": "Everyday minimalist gold-tone hoop earrings set.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.3,
    },
    # --- SAVANA ---
    {
        "id": "cat_savana_top_01",
        "title": "Savana Korean-Style Square-Neck Ruched Crop Top",
        "retailer": "Savana",
        "retailer_id": "savana",
        "category": "tops",
        "product_url": "https://www.savana.com/product/textured-ruched-crop-top",
        "image_url": "https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=600&auto=format&fit=crop",
        "price": 690.0,
        "currency": "INR",
        "color": "Warm Ivory",
        "color_hex": "#E9D8A6",
        "brand": "Savana",
        "description": "Chic Korean-style textured smocked crop top with structured square neckline.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.4,
    },
    {
        "id": "cat_savana_bot_02",
        "title": "Savana High-Rise Pleated Flowy Palazzo Pants",
        "retailer": "Savana",
        "retailer_id": "savana",
        "category": "bottoms",
        "product_url": "https://www.savana.com/product/high-rise-pleated-palazzo",
        "image_url": "https://images.unsplash.com/photo-1517445312882-bc9910d016b7?w=600&auto=format&fit=crop",
        "price": 850.0,
        "currency": "INR",
        "color": "Mocha Brown",
        "color_hex": "#663B2A",
        "brand": "Savana",
        "description": "Draped fluid wide-leg palazzo silhouette with self-fabric tie belt.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.5,
    },
    {
        "id": "cat_savana_bag_03",
        "title": "Savana Half-Moon Minimalist Shoulder Bag",
        "retailer": "Savana",
        "retailer_id": "savana",
        "category": "bags",
        "product_url": "https://www.savana.com/product/half-moon-shoulder-bag",
        "image_url": "https://images.unsplash.com/photo-1548036328-c9fa89d128fa?w=600&auto=format&fit=crop",
        "price": 990.0,
        "currency": "INR",
        "color": "Deep Burgundy",
        "color_hex": "#842D40",
        "brand": "Savana",
        "description": "Sleek crescent silhouette with magnetic flap closure and gold-finish hardware.",
        "in_stock": True,
        "availability": "In stock",
        "rating": 4.6,
    },
]


class VerifiedCatalogProvider(BaseProductSearchProvider):
    """
    Deterministic offline catalog provider across the five canonical retailers.
    Used only when SHOPPING_SEARCH_PROVIDER=verified_catalog (never silently in live mode).
    """

    def __init__(self, catalog_data: Optional[List[Dict[str, Any]]] = None):
        self._catalog = catalog_data or VERIFIED_INDIA_CATALOG

    @property
    def provider_id(self) -> str:
        return "verified_catalog"

    @property
    def provider_name(self) -> str:
        return "Offline Demo Catalog (5 Retailers)"

    @property
    def is_configured(self) -> bool:
        return True

    @property
    def is_live(self) -> bool:
        return False

    def search_products(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> List[ProductCandidate]:
        parsed = parse_shopping_query(
            raw_query=filter_params.query,
            explicit_min_price=filter_params.min_price,
            explicit_max_price=filter_params.max_price,
            explicit_color=filter_params.color,
            explicit_category=filter_params.category,
        )

        requested_retailers = set(
            normalize_retailer_list(
                retailers=filter_params.retailers,
                retailer_id=filter_params.retailer_id,
            )
        )
        eff_min = parsed["min_price"]
        eff_max = parsed["max_price"]
        eff_color = parsed["color"]
        eff_cat = parsed["category"]
        query_terms = [t.strip().lower() for t in (parsed["cleaned_query"] or "").split() if t.strip()]

        results: List[ProductCandidate] = []
        now_ts = datetime.now(timezone.utc).isoformat()

        for item in self._catalog:
            if item["retailer_id"].lower() not in requested_retailers:
                continue

            if eff_cat and eff_cat != "all":
                if item["category"].lower() != eff_cat:
                    continue

            if eff_min is not None and item.get("price") is not None:
                if item["price"] < eff_min:
                    continue
            if eff_max is not None and item.get("price") is not None:
                if item["price"] > eff_max:
                    continue

            if eff_color:
                if not matches_color_filter(
                    eff_color,
                    title=item["title"],
                    color=item.get("color"),
                    description=item.get("description"),
                ):
                    continue

            if query_terms:
                searchable_text = (
                    f"{item['title']} {item.get('brand', '')} {item.get('color', '')} "
                    f"{item.get('description', '')} {item['category']} {item['retailer']}"
                ).lower()
                if not any(term in searchable_text for term in query_terms):
                    continue

            results.append(
                ProductCandidate(
                    id=item["id"],
                    title=item["title"],
                    retailer=item["retailer"],
                    retailer_id=item["retailer_id"],
                    category=item["category"],
                    product_url=item["product_url"],
                    image_url=item["image_url"],
                    price=item.get("price"),
                    currency=item.get("currency", "INR"),
                    color=item.get("color"),
                    color_hex=item.get("color_hex"),
                    brand=item.get("brand"),
                    description=item.get("description"),
                    in_stock=item.get("in_stock"),
                    availability=item.get("availability"),
                    rating=item.get("rating"),
                    retrieval_timestamp=now_ts,
                    source_provider=self.provider_id,
                )
            )
            if len(results) >= filter_params.limit:
                break

        return results

    async def asearch_with_metadata(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> ProviderSearchResult:
        t0 = time.perf_counter()
        requested_retailers = normalize_retailer_list(
            retailers=filter_params.retailers,
            retailer_id=filter_params.retailer_id,
        )
        candidates = self.search_products(filter_params, context_hints)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        counts: Dict[str, int] = {rid: 0 for rid in requested_retailers}
        for c in candidates:
            if c.retailer_id in counts:
                counts[c.retailer_id] += 1

        statuses = [
            RetailerSearchStatus(
                retailer_id=rid,
                retailer_name=RETAILER_REGISTRY[rid]["name"],
                status="success" if counts[rid] > 0 else "empty",
                product_count=counts[rid],
                error=None,
                duration_ms=elapsed_ms,
                query_mode="catalog",
            )
            for rid in requested_retailers
        ]

        return ProviderSearchResult(
            candidates=candidates,
            retailer_statuses=statuses,
            cache_hit=False,
            api_calls_made=0,
            provider_id=self.provider_id,
            provider_name=self.provider_name,
        )
