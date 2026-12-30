"""
Shopping Studio Data Models
Structured representations for products, filters, retailer statuses,
ranking metrics, and profile context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .retailers import CANONICAL_RETAILER_IDS, RETAILER_REGISTRY
from .url_utils import classify_product_url

SUPPORTED_RETAILERS: List[Dict[str, Any]] = [
    {"id": "all", "name": "All Retailers"},
    *[
        {
            "id": RETAILER_REGISTRY[rid]["id"],
            "name": RETAILER_REGISTRY[rid]["name"],
            "domain": RETAILER_REGISTRY[rid]["domain"],
        }
        for rid in CANONICAL_RETAILER_IDS
    ],
]

PRODUCT_CATEGORIES: List[str] = [
    "all",
    "tops",
    "bottoms",
    "dresses",
    "footwear",
    "bags",
    "jewellery",
    "accessories",
]


@dataclass
class ProductCandidate:
    id: str
    title: str
    retailer: str
    retailer_id: str
    category: Optional[str]
    product_url: str
    image_url: Optional[str]
    price: Optional[float] = None
    original_price: Optional[float] = None
    currency: str = "INR"
    color: Optional[str] = None
    color_hex: Optional[str] = None
    brand: Optional[str] = None
    description: Optional[str] = None
    in_stock: Optional[bool] = None
    availability: Optional[str] = None
    rating: Optional[float] = None
    reviews: Optional[int] = None
    asin: Optional[str] = None
    has_variations: Optional[bool] = None
    url_type: str = "unknown"
    retrieval_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_provider: str = "serpapi_google_shopping"
    raw_attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.url_type or self.url_type == "unknown":
            self.url_type = classify_product_url(self.product_url)

    @property
    def formatted_price(self) -> str:
        if self.price is not None:
            if float(self.price).is_integer():
                return f"₹{int(self.price):,}"
            return f"₹{self.price:,.2f}"
        return "Price unavailable"

    @property
    def formatted_original_price(self) -> Optional[str]:
        if self.original_price is not None and (
            self.price is None or self.original_price > self.price
        ):
            if float(self.original_price).is_integer():
                return f"₹{int(self.original_price):,}"
            return f"₹{self.original_price:,.2f}"
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "retailer": self.retailer,
            "retailer_id": self.retailer_id,
            "category": self.category,
            "product_url": self.product_url,
            "url_type": self.url_type,
            "image_url": self.image_url or "",
            "price": self.price,
            "original_price": self.original_price,
            "currency": self.currency,
            "formatted_price": self.formatted_price,
            "formatted_original_price": self.formatted_original_price,
            "color": self.color,
            "color_hex": self.color_hex,
            "brand": self.brand,
            "description": self.description,
            "in_stock": self.in_stock,
            "availability": self.availability,
            "rating": self.rating,
            "reviews": self.reviews,
            "asin": self.asin,
            "has_variations": self.has_variations,
            "retrieval_timestamp": self.retrieval_timestamp,
            "source_provider": self.source_provider,
            "raw_attributes": self.raw_attributes,
        }


@dataclass
class ScoredProduct:
    product: ProductCandidate
    match_score: int  # 0 to 100
    match_reason: str
    match_details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        res = self.product.to_dict()
        res["match_score"] = self.match_score
        res["match_reason"] = self.match_reason
        res["match_details"] = self.match_details
        return res


@dataclass
class RetailerSearchStatus:
    retailer_id: str
    retailer_name: str
    status: str  # "success" | "empty" | "error" | "timeout" | "unconfigured"
    product_count: int = 0
    error: Optional[str] = None
    error_category: Optional[str] = None
    duration_ms: Optional[int] = None
    query_mode: str = "broad"  # "broad" | "targeted" | "broad+targeted" | "amazon_direct" | "failover" | "catalog"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retailer_id": self.retailer_id,
            "retailer_name": self.retailer_name,
            "status": self.status,
            "product_count": self.product_count,
            "error": self.error,
            "error_category": self.error_category,
            "duration_ms": self.duration_ms,
            "query_mode": self.query_mode,
        }


@dataclass
class ProviderSearchResult:
    candidates: List[ProductCandidate] = field(default_factory=list)
    retailer_statuses: List[RetailerSearchStatus] = field(default_factory=list)
    cache_hit: bool = False
    api_calls_made: int = 0
    provider_id: str = ""
    provider_name: str = ""
    error: Optional[str] = None
    error_category: Optional[str] = None
    fallback_activated: bool = False
    fallback_provider_id: Optional[str] = None
    provider_events: List[Dict[str, Any]] = field(default_factory=list)
    dedupe_stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShoppingFilter:
    query: Optional[str] = None
    category: str = "all"
    retailer_id: str = "all"
    retailers: Optional[List[str]] = None
    color: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    limit: int = 24

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "category": self.category,
            "retailer_id": self.retailer_id,
            "retailers": self.retailers,
            "color": self.color,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "limit": self.limit,
        }


@dataclass
class UserProfileContext:
    user_id: Optional[str] = None
    skin_tone_category: Optional[str] = None  # e.g. "Intermediate", "Deep", "Fair"
    undertone_code: Optional[str] = None      # e.g. "warm", "cool", "neutral"
    palette_name: Optional[str] = None        # e.g. "Warm Autumn & Golden Spring"
    palette_core_colors: List[Dict[str, str]] = field(default_factory=list)
    palette_avoid_colors: List[Dict[str, str]] = field(default_factory=list)
    face_shape: Optional[str] = None
    body_proportion: Optional[str] = None
    preferred_styles: List[str] = field(default_factory=list)
    favorite_colors: List[str] = field(default_factory=list)
    clothing_sizes: Dict[str, str] = field(default_factory=dict)
    fit_preferences: List[str] = field(default_factory=list)
    budget_tier: str = "mid"
    wardrobe_categories: List[str] = field(default_factory=list)
