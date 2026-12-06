"""
Abstract Base Product Search Provider
Defines the contract for searching fashion items across online retail platforms.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from ..models import ProductCandidate, ShoppingFilter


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
