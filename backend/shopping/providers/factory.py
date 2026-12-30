"""
Provider Factory
Resolves the active product search provider based on backend environment configuration.

Architecture (Phase 2A - Option B):
- Default live mode (`hybrid`, `serpapi`, `live`, or unset):
  Returns `HybridShoppingRouter` combining:
  1. SerpApi Google Shopping India (primary broad & non-Amazon multi-retailer)
  2. OpenWeb Ninja Real-Time Amazon Data (dedicated Amazon India direct provider)
  3. OpenWeb Ninja Real-Time Product Search v2 (conditional SerpApi failure fallback)
- Explicit overrides:
  - `SHOPPING_SEARCH_PROVIDER=serpapi_only`: SerpApiShoppingProvider directly.
  - `SHOPPING_SEARCH_PROVIDER=openwebninja_amazon`: OpenWebNinjaAmazonProvider directly.
  - `SHOPPING_SEARCH_PROVIDER=verified_catalog`: Offline demo catalog (explicit only).

Safety rule: In live mode, NEVER silently fall back to static demo/catalog products.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from ..env import get_cache_ttl_seconds, load_project_env
from ..telemetry import get_usage_tracker
from .base import BaseProductSearchProvider
from .catalog_provider import VerifiedCatalogProvider
from .hybrid_router import HybridShoppingRouter
from .openwebninja_amazon_provider import OpenWebNinjaAmazonProvider
from .openwebninja_product_provider import OpenWebNinjaProductSearchProvider
from .serpapi_provider import SerpApiShoppingProvider


def get_active_provider() -> BaseProductSearchProvider:
    """Resolve the active product search provider from environment configuration."""
    load_project_env()
    provider_type = os.environ.get("SHOPPING_SEARCH_PROVIDER", "").strip().lower()

    if provider_type == "verified_catalog":
        return VerifiedCatalogProvider()

    if provider_type == "serpapi_only":
        return SerpApiShoppingProvider()

    if provider_type == "openwebninja_amazon":
        return OpenWebNinjaAmazonProvider()

    # Default live mode ("hybrid", "serpapi", "live", "serpapi_google_shopping", or unset):
    # Returns HybridShoppingRouter (never silently swaps to offline demo catalog).
    return HybridShoppingRouter()


def get_provider_status_info() -> Dict[str, Any]:
    """
    Provide safe public status metadata about available search providers for the UI.
    NEVER exposes API keys or secret headers.
    """
    load_project_env()
    provider = get_active_provider()
    serp_configured = SerpApiShoppingProvider().is_configured
    amazon_configured = OpenWebNinjaAmazonProvider().is_configured
    product_fb_configured = OpenWebNinjaProductSearchProvider().is_configured

    return {
        "active_provider_id": provider.provider_id,
        "active_provider_name": provider.provider_name,
        "is_configured": provider.is_configured,
        "is_live": provider.is_live,
        "cache_ttl_seconds": get_cache_ttl_seconds(),
        "routing_mode": "option_b_hybrid" if provider.provider_id == "hybrid_multi_provider" else provider.provider_id,
        "supported_providers": [
            {
                "id": "serpapi_google_shopping",
                "name": "Google Shopping India (Primary Multi-Retailer)",
                "role": "primary_multi_retailer",
                "status": "active" if (provider.is_live and serp_configured) else (
                    "configured" if serp_configured else "missing_api_key"
                ),
                "mode": "live_api",
            },
            {
                "id": "openwebninja_amazon_data",
                "name": "Amazon India Direct Search",
                "role": "dedicated_amazon_india",
                "status": "active" if (provider.is_live and amazon_configured) else (
                    "configured" if amazon_configured else "missing_api_key"
                ),
                "mode": "live_api",
            },
            {
                "id": "openwebninja_product_search",
                "name": "Google Shopping India Failover Backup",
                "role": "conditional_failure_fallback",
                "status": "standby_failover" if (provider.is_live and product_fb_configured) else (
                    "configured" if product_fb_configured else "missing_api_key"
                ),
                "mode": "live_api_fallback",
            },
            {
                "id": "verified_catalog",
                "name": "Offline Demo Catalog (Amazon, Westside, Meesho, Max Fashion, Savana)",
                "role": "offline_demo",
                "status": "active" if not provider.is_live else "standby_offline_only",
                "mode": "verified_catalog",
            },
        ],
        "usage_estimates": get_usage_tracker().get_summary(),
        "setup_instructions": (
            "Set SERPAPI_API_KEY and OPENWEBNINJA_API_KEY in the root .env file to enable "
            "live multi-retailer discovery across Amazon India (direct product links), "
            "Westside, Meesho, Max Fashion, and Savana with automatic failover."
        ),
    }
