"""
Abstract Base Product Search Provider
Defines the contract for searching fashion items across online retail platforms.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..models import ProductCandidate, ProviderSearchResult, ShoppingFilter


class BaseProductSearchProvider(ABC):
    """
    Abstract interface for retrieving fashion products from external or local catalogs.
    """

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Unique identifier for this search provider."""
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name."""
        pass

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Whether required credentials / feeds are active."""
        pass

    @property
    def is_live(self) -> bool:
        """Whether this provider performs live external search."""
        return False

    @abstractmethod
    def search_products(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> List[ProductCandidate]:
        """
        Execute product candidate search according to supplied filters.
        Must return genuine product records or an empty list if none match.
        """
        pass

    async def asearch_with_metadata(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> ProviderSearchResult:
        """
        Async search returning normalized candidates plus per-retailer statuses
        and search diagnostics. Subclasses using httpx.AsyncClient override this.
        """
        candidates = await asyncio.to_thread(
            self.search_products, filter_params, context_hints
        )
        return ProviderSearchResult(
            candidates=candidates,
            retailer_statuses=[],
            cache_hit=False,
            api_calls_made=0,
            provider_id=self.provider_id,
            provider_name=self.provider_name,
        )
