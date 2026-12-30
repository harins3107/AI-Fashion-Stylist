"""
Canonical Indian Fashion Retailer Registry, Merchant Identification,
INR Price Parsing, and Deterministic Query Filter Extraction.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

CANONICAL_RETAILER_IDS: Tuple[str, ...] = (
    "amazon_in",
    "westside",
    "meesho",
    "max_fashion",
    "savana",
)

RETAILER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "amazon_in": {
        "id": "amazon_in",
        "name": "Amazon India",
        "domain": "amazon.in",
        "domains": ("amazon.in", "amzn.in", "amzn.to"),
        "merchant_aliases": (
            "amazon.in",
            "amazon india",
            "amazon fashion",
            "amazon.in - fashion",
            "amazon",
        ),
        "search_keyword": "Amazon",
    },
    "westside": {
        "id": "westside",
        "name": "Westside",
        "domain": "westside.com",
        "domains": ("westside.com",),
        "merchant_aliases": (
            "westside",
            "westside.com",
            "westside india",
            "westside online",
            "trent westside",
        ),
        "search_keyword": "Westside",
    },
    "meesho": {
        "id": "meesho",
        "name": "Meesho",
        "domain": "meesho.com",
        "domains": ("meesho.com",),
        "merchant_aliases": (
            "meesho",
            "meesho.com",
            "meesho india",
        ),
        "search_keyword": "Meesho",
    },
    "max_fashion": {
        "id": "max_fashion",
        "name": "Max Fashion",
        "domain": "maxfashion.in",
        "domains": ("maxfashion.in", "maxfashion.com"),
        "merchant_aliases": (
            "max fashion",
            "maxfashion",
            "maxfashion.in",
            "max fashion india",
            "max",
        ),
        "search_keyword": "Max Fashion",
    },
    "savana": {
        "id": "savana",
        "name": "Savana",
        "domain": "savana.com",
        "domains": ("savana.com",),
        "merchant_aliases": (
            "savana",
            "savana by urbanic",
            "savana.com",
            "savana india",
        ),
        "search_keyword": "Savana",
    },
}

# Known non-target merchants so we never accidentally misattribute them
KNOWN_OTHER_MERCHANTS = (
    "myntra",
    "flipkart",
    "ajio",
    "nykaa",
    "tata cliq",
    "tatacliq",
    "snapdeal",
    "zara",
    "h&m",
    "uniqlo",
    "shein",
    "limeroad",
    "bewakoof",
    "reliancetrends",
    "reliance trends",
    "zudio",
    "shoppers stop",
    "lifestyle",
    "pantaloons",
    "firstcry",
    "mango",
    "marks & spencer",
    "urbanic",
)

COLOR_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "black": ("black", "jet black", "charcoal", "ebony", "noir", "onyx"),
    "charcoal": ("charcoal", "dark grey", "graphite", "slate", "grey", "black"),
    "white": ("white", "off-white", "off white", "ivory", "cream", "ecru", "snow"),
    "ivory": ("ivory", "off-white", "off white", "cream", "white", "ecru", "beige"),
    "beige": ("beige", "tan", "khaki", "sand", "taupe", "oatmeal", "camel", "cream", "nude", "ecru", "fawn", "champagne"),
    "camel": ("camel", "beige", "tan", "fawn", "sand", "khaki", "brown", "mustard", "gold", "cream"),
    "neutral": ("neutral", "beige", "ivory", "cream", "off-white", "taupe", "khaki", "sand", "oatmeal", "white"),
    "rust": ("rust", "terracotta", "burnt orange", "copper", "cinnamon", "brick"),
    "terracotta": ("terracotta", "rust", "burnt orange", "copper", "brick", "brown"),
    "olive": ("olive", "sage", "khaki green", "army green", "moss", "forest green", "green"),
    "green": ("green", "olive", "sage", "emerald", "mint", "forest", "teal", "pistachio"),
    "emerald": ("emerald", "green", "dark green", "bottle green", "teal", "forest"),
    "teal": ("teal", "peacock", "turquoise", "blue green", "green", "blue"),
    "burgundy": ("burgundy", "wine", "maroon", "oxblood", "plum", "berry", "crimson", "merlot", "claret"),
    "maroon": ("maroon", "burgundy", "wine", "oxblood", "crimson", "dark red", "red"),
    "plum": ("plum", "wine", "burgundy", "purple", "mauve", "berry"),
    "red": ("red", "crimson", "scarlet", "maroon", "wine", "burgundy", "coral"),
    "pink": ("pink", "rose", "blush", "dusty rose", "magenta", "fuchsia", "peach", "mauve"),
    "coral": ("coral", "peach", "pink", "orange", "salmon"),
    "orange": ("orange", "rust", "peach", "coral", "tangerine", "saffron"),
    "navy": ("navy", "navy blue", "blue", "indigo", "cobalt", "denim", "royal blue", "sky blue", "midnight blue"),
    "navy blue": ("navy blue", "navy", "dark blue", "blue", "indigo", "midnight blue"),
    "blue": ("blue", "navy", "denim", "indigo", "cobalt", "sky blue", "teal", "aqua"),
    "gold": ("gold", "golden", "mustard", "yellow", "ochre", "amber", "champagne"),
    "mustard": ("mustard", "yellow", "gold", "ochre", "marigold", "amber"),
    "yellow": ("yellow", "mustard", "lemon", "gold", "ochre", "marigold"),
    "brown": ("brown", "mocha", "chocolate", "espresso", "camel", "tan", "coffee", "chestnut", "cognac"),
    "grey": ("grey", "gray", "charcoal", "silver", "ash", "slate", "heather"),
    "lavender": ("lavender", "lilac", "purple", "mauve", "violet"),
    "purple": ("purple", "lavender", "lilac", "violet", "plum", "mauve"),
}

# Colors we recognize when scanning natural-language queries
QUERY_COLOR_WORDS: Tuple[str, ...] = (
    "off-white",
    "off white",
    "navy blue",
    "sky blue",
    "olive green",
    "dusty rose",
    "beige",
    "black",
    "white",
    "ivory",
    "cream",
    "rust",
    "terracotta",
    "olive",
    "sage",
    "green",
    "burgundy",
    "maroon",
    "wine",
    "red",
    "pink",
    "navy",
    "blue",
    "gold",
    "mustard",
    "yellow",
    "brown",
    "mocha",
    "tan",
    "grey",
    "gray",
    "lavender",
    "purple",
)


def normalize_retailer_list(
    retailers: Optional[List[str]] = None,
    retailer_id: Optional[str] = None,
) -> List[str]:
    """
    Normalize requested retailers into a deduplicated list of canonical retailer IDs.
    Supports both multi-retailer `retailers` arrays and legacy `retailer_id`.
    """
    raw_items: List[str] = []
    if retailers:
        raw_items.extend(retailers)
    elif retailer_id and retailer_id.strip().lower() != "all":
        raw_items.append(retailer_id)

    cleaned: List[str] = []
    for item in raw_items:
        code = str(item or "").strip().lower()
        if not code:
            continue
        if code == "all":
            return list(CANONICAL_RETAILER_IDS)
        if code in RETAILER_REGISTRY and code not in cleaned:
            cleaned.append(code)

    if not cleaned:
        return list(CANONICAL_RETAILER_IDS)
    return cleaned


def _extract_host(url: Optional[str]) -> str:
    if not url or not isinstance(url, str):
        return ""
    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower().strip()
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _normalize_merchant_text(text: Optional[str]) -> str:
    if not text or not isinstance(text, str):
        return ""
    s = text.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def identify_retailer(
    source: Optional[str] = None,
    product_url: Optional[str] = None,
) -> Optional[str]:
    """
    Strictly identify whether a search result belongs to one of the five canonical
    Indian retailers using verified URL domains and merchant source metadata.
    Never guesses or defaults to a requested retailer if evidence does not match.
    """
    host = _extract_host(product_url)
    norm_source = _normalize_merchant_text(source)

    # 1. Verified domain check (highest confidence when direct URL is present)
    if host and "google." not in host:
        for retailer_id, meta in RETAILER_REGISTRY.items():
            for domain in meta["domains"]:
                if host == domain or host.endswith(f".{domain}"):
                    return retailer_id
        # Explicit foreign domain (not google redirect, not one of our 5 domains) -> reject
        return None

    # 2. Merchant source metadata verification (used when URL is absent or Google redirect)
    if not norm_source:
        return None

    # Reject if explicitly another known merchant (note: "Savana by Urbanic" is Savana, not Urbanic)
    if "savana" not in norm_source:
        for other in KNOWN_OTHER_MERCHANTS:
            if other in norm_source:
                return None

    # Amazon India (reject amazon.com / amazon.co.uk explicitly)
    if any(foreign in norm_source for foreign in ("amazon.com", "amazon.co.uk", "amazon.de", "amazon.ae")):
        return None
    if norm_source in RETAILER_REGISTRY["amazon_in"]["merchant_aliases"] or "amazon.in" in norm_source:
        return "amazon_in"
    if re.search(r"\bamazon\b", norm_source):
        return "amazon_in"

    # Westside
    if norm_source in RETAILER_REGISTRY["westside"]["merchant_aliases"] or "westside" in norm_source:
        return "westside"

    # Meesho
    if norm_source in RETAILER_REGISTRY["meesho"]["merchant_aliases"] or "meesho" in norm_source:
        return "meesho"

    # Max Fashion (avoid false positives like "Air Max" or "TJ Maxx")
    if norm_source in RETAILER_REGISTRY["max_fashion"]["merchant_aliases"]:
        return "max_fashion"
    if "maxfashion" in norm_source or "max fashion" in norm_source or "maxfashion.in" in norm_source:
        return "max_fashion"

    # Savana
    if norm_source in RETAILER_REGISTRY["savana"]["merchant_aliases"] or "savana" in norm_source:
        return "savana"

    return None


def parse_inr_price(raw_price: Any) -> Optional[float]:
    """
    Parse numeric INR price from SerpApi `extracted_price` or formatted price strings
    such as '₹1,299.00', 'Rs. 899', 'INR 1,499'. Returns None if unparseable or non-positive.
    """
    if raw_price is None or isinstance(raw_price, bool):
        return None

    if isinstance(raw_price, (int, float)):
        val = float(raw_price)
        return round(val, 2) if val > 0 else None

    text = str(raw_price).strip()
    if not text:
        return None

    # Reject clearly non-INR foreign currency symbols unless INR/Rs/₹ is present
    if any(sym in text for sym in ("$", "£", "€")) and not any(tok in text.upper() for tok in ("₹", "INR", "RS")):
        return None

    cleaned = text.replace(",", "")
    match = re.search(r"(\d+(?:\.\d{1,2})?)", cleaned)
    if not match:
        return None

    try:
        val = float(match.group(1))
        return round(val, 2) if val > 0 else None
    except ValueError:
        return None


def matches_color_filter(
    color_filter: Optional[str],
    title: str = "",
    color: Optional[str] = None,
    description: Optional[str] = None,
) -> bool:
    """Check whether a product matches a requested color filter using color synonyms."""
    if not color_filter or color_filter.strip().lower() == "all":
        return True

    target = color_filter.strip().lower()
    terms = COLOR_SYNONYMS.get(target, (target,))
    haystack = f"{title or ''} {color or ''} {description or ''}".lower()
    return any(re.search(rf"\b{re.escape(term)}\b", haystack) for term in terms)


def infer_color_from_text(text: str) -> Optional[str]:
    """Extract a visible color mention from a product title/snippet without inventing one."""
    if not text:
        return None
    lower = text.lower()
    for word in QUERY_COLOR_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", lower):
            return word.title()
    return None


def infer_category_from_text(text: str) -> Optional[str]:
    """Infer a standard wardrobe category from product title/description when not explicitly set."""
    if not text:
        return None
    lower = text.lower()
    if any(k in lower for k in ("dress", "gown", "anarkali", "maxi", "midi", "sundress", "bodycon")):
        return "dresses"
    if any(k in lower for k in ("trouser", "pant", "jean", "palazzo", "skirt", "short", "legging", "cargo", "jogger")):
        return "bottoms"
    if any(k in lower for k in ("shoe", "sneaker", "heel", "sandal", "flat", "loafer", "boot", "mule", "slipper", "footwear")):
        return "footwear"
    if any(k in lower for k in ("bag", "tote", "purse", "clutch", "handbag", "backpack", "potli", "sling")):
        return "bags"
    if any(k in lower for k in ("earring", "jhumka", "necklace", "pendant", "bangle", "bracelet", "ring", "jewel")):
        return "jewellery"
    if any(k in lower for k in ("belt", "sunglass", "scarf", "stole", "cap", "hat", "watch", "hair clip")):
        return "accessories"
    if any(k in lower for k in ("top", "shirt", "kurta", "kurti", "sweater", "cardigan", "blouse", "tee", "t-shirt", "tunic", "hoodie", "pullover", "sweatshirt", "knit", "jacket", "coat", "blazer")):
        return "tops"
    return None


def parse_shopping_query(
    raw_query: Optional[str],
    explicit_min_price: Optional[float] = None,
    explicit_max_price: Optional[float] = None,
    explicit_color: Optional[str] = None,
    explicit_category: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deterministically extract inline budget constraints (e.g. 'under ₹1,000',
    'between 500 and 1500') and optional color/category hints from a user search query.
    Explicit UI filters always take precedence over inline extracted values.
    """
    original = (raw_query or "").strip()
    cleaned_query = original
    extracted_min: Optional[float] = None
    extracted_max: Optional[float] = None
    extracted_color: Optional[str] = None
    extracted_category: Optional[str] = None

    if original:
        # 1. Between X and Y (e.g. "between ₹500 and ₹1,500", "500 to 1500")
        between_pattern = re.compile(
            r"\b(?:between\s+)?(?:₹|rs\.?|inr)?\s*(\d[\d,]*)\s*(?:to|and|-)\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*)\b",
            re.IGNORECASE,
        )
        m_between = between_pattern.search(cleaned_query)
        if m_between:
            v1 = parse_inr_price(m_between.group(1))
            v2 = parse_inr_price(m_between.group(2))
            if v1 and v2:
                extracted_min, extracted_max = (min(v1, v2), max(v1, v2))
                cleaned_query = between_pattern.sub(" ", cleaned_query, count=1)

        # 2. Under / below / less than / upto / max X (e.g. "under ₹1,000", "below 800")
        if extracted_max is None:
            under_pattern = re.compile(
                r"\b(?:under|below|less\s+than|up\s*to|upto|max(?:imum)?|within)\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*)\b",
                re.IGNORECASE,
            )
            m_under = under_pattern.search(cleaned_query)
            if m_under:
                extracted_max = parse_inr_price(m_under.group(1))
                cleaned_query = under_pattern.sub(" ", cleaned_query, count=1)

        # 3. Above / over / min X (e.g. "above ₹1,000")
        if extracted_min is None:
            above_pattern = re.compile(
                r"\b(?:above|over|more\s+than|min(?:imum)?|starting\s+from)\s*(?:₹|rs\.?|inr)?\s*(\d[\d,]*)\b",
                re.IGNORECASE,
            )
            m_above = above_pattern.search(cleaned_query)
            if m_above:
                extracted_min = parse_inr_price(m_above.group(1))
                cleaned_query = above_pattern.sub(" ", cleaned_query, count=1)

        # Clean stray currency symbols & whitespace
        cleaned_query = re.sub(r"[₹]", " ", cleaned_query)
        cleaned_query = re.sub(r"\s+", " ", cleaned_query).strip(" ,.-")

        # Extract color hint (informational; we keep color in cleaned_query for Google Shopping relevance)
        extracted_color = infer_color_from_text(cleaned_query)
        extracted_category = infer_category_from_text(cleaned_query)

    effective_min = explicit_min_price if explicit_min_price is not None else extracted_min
    effective_max = explicit_max_price if explicit_max_price is not None else extracted_max
    effective_color = (
        explicit_color.strip()
        if explicit_color and explicit_color.strip().lower() != "all"
        else None
    )
    effective_category = (
        explicit_category.strip().lower()
        if explicit_category and explicit_category.strip().lower() != "all"
        else "all"
    )

    return {
        "raw_query": original,
        "cleaned_query": cleaned_query,
        "min_price": effective_min,
        "max_price": effective_max,
        "extracted_min_price": extracted_min,
        "extracted_max_price": extracted_max,
        "color": effective_color,
        "extracted_color": extracted_color,
        "category": effective_category,
        "extracted_category": extracted_category,
    }


def build_retailer_query(base_query: str, retailer_id: str) -> str:
    """
    Build a targeted Google Shopping search query for a verified canonical retailer.
    Uses clean retailer brand terms (never invalid fabricated site: domains).
    """
    meta = RETAILER_REGISTRY.get(retailer_id)
    if not meta:
        return base_query.strip()

    keyword = meta["search_keyword"]
    clean = (base_query or "").strip()
    if not clean:
        return f"fashion clothing {keyword}"

    if keyword.lower() in clean.lower() or meta["name"].lower() in clean.lower():
        return clean
    return f"{clean} {keyword}"
