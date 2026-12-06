"""
Shopping Studio Data Models
Structured representations for products, filters, ranking metrics, and profile context.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone


SUPPORTED_RETAILERS = [
    {"id": "all", "name": "All Retailers"},
    {"id": "amazon_in", "name": "Amazon India", "domain": "amazon.in"},
    {"id": "myntra", "name": "Myntra", "domain": "myntra.com"},
    {"id": "meesho", "name": "Meesho", "domain": "meesho.com"},
    {"id": "savana", "name": "Savana", "domain": "savana.com"},
    {"id": "zudio", "name": "Zudio", "domain": "zudio.com"},
    {"id": "reliance_trends", "name": "Reliance Trends", "domain": "reliancetrends.com"},
]

PRODUCT_CATEGORIES = [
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
    category: str
    product_url: str
    image_url: str
    price: Optional[float] = None
    currency: str = "INR"
    color: str = "Multi"
    color_hex: Optional[str] = None
    brand: Optional[str] = None
    description: Optional[str] = None
    in_stock: Optional[bool] = True
    rating: Optional[float] = None
    retrieval_timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_provider: str = "verified_catalog"
    raw_attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def formatted_price(self) -> str:
        if self.price is not None:
            return f"₹{int(self.price):,}"
        return "Price unavailable"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "retailer": self.retailer,
            "retailer_id": self.retailer_id,
            "category": self.category,
            "product_url": self.product_url,
            "image_url": self.image_url,
            "price": self.price,
            "currency": self.currency,
            "formatted_price": self.formatted_price,
            "color": self.color,
            "color_hex": self.color_hex,
            "brand": self.brand or self.retailer,
            "description": self.description,
            "in_stock": self.in_stock,
            "rating": self.rating,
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
class ShoppingFilter:
    query: Optional[str] = None
    category: str = "all"
    retailer_id: str = "all"
    color: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    limit: int = 24

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "category": self.category,
            "retailer_id": self.retailer_id,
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
