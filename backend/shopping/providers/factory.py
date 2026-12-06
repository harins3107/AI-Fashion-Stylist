"""
Provider Factory
Resolves the active product search provider based on backend environment configuration.
"""

import os
from typing import Dict, Any
from .base import BaseProductSearchProvider
from .catalog_provider import VerifiedCatalogProvider
from .serpapi_provider import SerpApiShoppingProvider


def get_active_provider() -> BaseProductSearchProvider:
    """
    Returns the configured search provider.
    Defaults to VerifiedCatalogProvider for safe, reproducible operation without non-consensual scraping.
    """
    provider_type = os.environ.get("SHOPPING_SEARCH_PROVIDER", "verified_catalog").lower()

    if provider_type == "serpapi":
        serp = SerpApiShoppingProvider()
        if serp.is_configured:
            return serp

    # Default robust provider
    return VerifiedCatalogProvider()


def get_provider_status_info() -> Dict[str, Any]:
    """
    Provides public status metadata about available search providers for the UI.
    Does NOT leak secret API keys.
    """
    provider = get_active_provider()
    serp_configured = bool(os.environ.get("SERPAPI_API_KEY"))

    return {
        "active_provider_id": provider.provider_id,
        "active_provider_name": provider.provider_name,
        "is_configured": provider.is_configured,
        "supported_providers": [
            {
                "id": "verified_catalog",
                "name": "Verified India Fashion Catalog (Amazon, Myntra, Meesho, Savana, Zudio, Trends)",
                "status": "active",
                "mode": "verified_catalog",
            },
            {
                "id": "serpapi_google_shopping",
                "name": "Live Google Shopping India (SerpApi)",
                "status": "configured" if serp_configured else "available_via_env_key",
                "mode": "live_api",
            },
        ],
        "setup_instructions": (
            "To enable live web search across Indian retailers, set SERPAPI_API_KEY and "
            "SHOPPING_SEARCH_PROVIDER=serpapi in your backend environment (.env). "
            "By default, the Verified India Fashion Catalog provides authentic, non-fabricated product candidates."
        ),
    }
