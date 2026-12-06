"""
SerpApi Google Shopping Search Provider
Enables live shopping retrieval from Google Shopping India when configured.
Operates only if SERPAPI_API_KEY is present in environment variables;
otherwise gracefully reports unconfigured state without fabricating responses.
"""

import os
import json
import urllib.request
import urllib.parse
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from .base import BaseProductSearchProvider
from ..models import ProductCandidate, ShoppingFilter


class SerpApiShoppingProvider(BaseProductSearchProvider):
    """
    Search provider that queries Google Shopping India via SerpApi.
    """

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key or os.environ.get("SERPAPI_API_KEY")

    @property
    def provider_id(self) -> str:
        return "serpapi_google_shopping"

    @property
    def provider_name(self) -> str:
        return "Google Shopping India (via SerpApi)"

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and len(self._api_key.strip()) > 5)

    def search_products(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> List[ProductCandidate]:
        if not self.is_configured:
            # Never fabricate live results when unconfigured
            return []

        query = filter_params.query or ""
        if filter_params.category and filter_params.category != "all":
            query = f"{query} {filter_params.category}".strip()
        if filter_params.retailer_id and filter_params.retailer_id != "all":
            retailer_names = {
                "amazon_in": "Amazon India",
                "myntra": "Myntra",
                "meesho": "Meesho",
                "savana": "Savana",
                "zudio": "Zudio",
                "reliance_trends": "Reliance Trends",
            }
            ret_name = retailer_names.get(filter_params.retailer_id, "")
            if ret_name:
                query = f"{query} site:{filter_params.retailer_id}.com OR {ret_name}".strip()

        params = {
            "engine": "google_shopping",
            "q": query or "Indian fashion ethnic western wear",
            "gl": "in",
            "hl": "en",
            "api_key": self._api_key,
            "num": min(filter_params.limit, 20),
        }

        url = f"https://serpapi.com/search.json?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "AI-Fashion-Stylist/2.0"})

        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            # Log error without crashing
            print(f"[SerpApiShoppingProvider] Error fetching from SerpApi: {e}")
            return []

        results: List[ProductCandidate] = []
        shopping_results = data.get("shopping_results", [])
        now_ts = datetime.now(timezone.utc).isoformat()

        for idx, item in enumerate(shopping_results):
            raw_price = item.get("extracted_price")
            price_val = float(raw_price) if raw_price is not None else None

            candidate = ProductCandidate(
                id=f"serp_{item.get('product_id', idx)}",
                title=item.get("title", "Fashion Item"),
                retailer=item.get("source", "Retailer"),
                retailer_id="live_search",
                category=filter_params.category if filter_params.category != "all" else "apparel",
                product_url=item.get("link", item.get("product_link", "")),
                image_url=item.get("thumbnail", ""),
                price=price_val,
                currency="INR",
                color=filter_params.color or "Selected Hue",
                brand=item.get("source"),
                description=item.get("snippet"),
                in_stock=True,
                rating=float(item.get("rating")) if item.get("rating") else None,
                retrieval_timestamp=now_ts,
                source_provider=self.provider_id,
                raw_attributes=item,
            )
            results.append(candidate)

        return results
