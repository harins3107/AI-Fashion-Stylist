"""
Explicit Product URL Classification, ASIN Extraction, and Safe URL Validation.

URL Types:
- direct_product_page   : Verified direct merchant product page (e.g., amazon.in/dp/<ASIN>)
- google_shopping_offer : Intermediate Google Shopping offer/product page (ibp=oshop, shopping/product)
- retailer_category_page: Retailer category or collection listing page
- retailer_search_page  : Retailer on-site search results page
- invalid_url           : Missing, malformed, or non-HTTP(S) URL

Safety rule: Never fabricate direct retailer URLs. Amazon India direct URLs may only
be constructed from a strictly validated ASIN when the API response confirms Amazon India.
"""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlparse

URL_TYPE_DIRECT_PRODUCT = "direct_product_page"
URL_TYPE_GOOGLE_OFFER = "google_shopping_offer"
URL_TYPE_CATEGORY = "retailer_category_page"
URL_TYPE_SEARCH = "retailer_search_page"
URL_TYPE_INVALID = "invalid_url"

URL_TYPE_PRIORITY = {
    URL_TYPE_DIRECT_PRODUCT: 4,
    URL_TYPE_GOOGLE_OFFER: 3,
    URL_TYPE_CATEGORY: 2,
    URL_TYPE_SEARCH: 1,
    URL_TYPE_INVALID: 0,
}

_ASIN_RE = re.compile(r"^[A-Z0-9]{10}$")
_AMAZON_URL_ASIN_RE = re.compile(r"/(?:dp|gp/product)/([A-Z0-9]{10})(?:[/?#]|$)", re.IGNORECASE)


def extract_asin(url: Optional[str] = None, raw_asin: Optional[str] = None) -> Optional[str]:
    """Validate and return a canonical 10-character Amazon ASIN, or None."""
    if raw_asin:
        cand = str(raw_asin).strip().upper()
        if _ASIN_RE.fullmatch(cand):
            return cand
    if url and isinstance(url, str):
        m = _AMAZON_URL_ASIN_RE.search(url.strip())
        if m:
            return m.group(1).upper()
    return None


def normalize_product_url(url: Optional[str]) -> str:
    """Normalize an HTTP(S) URL for deduplication (lowercase host + stripped path)."""
    if not url or not isinstance(url, str):
        return ""
    raw = url.strip()
    if not raw.startswith(("http://", "https://")):
        return ""
    try:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        if not host:
            return ""
        # Normalize Amazon product URLs directly to amazon.in/dp/<asin>
        if "amazon." in host:
            asin = extract_asin(raw)
            if asin:
                return f"{host}/dp/{asin.lower()}"
        path = parsed.path.rstrip("/")
        return f"{host}{path}".lower()
    except Exception:
        return ""


def classify_product_url(url: Optional[str]) -> str:
    """
    Classify a product URL into one of the five explicit URL categories.
    """
    if not url or not isinstance(url, str):
        return URL_TYPE_INVALID
    raw = url.strip()
    if not raw.startswith(("http://", "https://")):
        return URL_TYPE_INVALID

    try:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        path = (parsed.path or "").lower()
        query = (parsed.query or "").lower()
    except Exception:
        return URL_TYPE_INVALID

    if not host or "." not in host:
        return URL_TYPE_INVALID

    # Google Shopping intermediate offer / redirect URLs
    if host == "google.com" or host.endswith(".google.com") or host.endswith(".google.co.in") or host == "google.co.in":
        if "ibp=oshop" in query or "/shopping/product" in path or "/shopping/" in path:
            return URL_TYPE_GOOGLE_OFFER
        if "/goto" in path or "/aclk" in path or "/url" in path:
            return URL_TYPE_GOOGLE_OFFER
        return URL_TYPE_SEARCH

    # Retailer on-site search pages
    if path.rstrip("/") in ("/s", "/search", "/search.html") or path.startswith(("/search/", "/s/")):
        return URL_TYPE_SEARCH

    # Amazon India direct product pages
    if "amazon.in" in host or host in ("amzn.in", "amzn.to"):
        if extract_asin(raw) or host in ("amzn.in", "amzn.to"):
            return URL_TYPE_DIRECT_PRODUCT
        if "/s" == path.rstrip("/") or "k=" in query:
            return URL_TYPE_SEARCH
        return URL_TYPE_CATEGORY

    # Westside
    if "westside.com" in host:
        if "/products/" in path:
            return URL_TYPE_DIRECT_PRODUCT
        if "/collections/" in path:
            return URL_TYPE_CATEGORY

    # Meesho
    if "meesho.com" in host:
        if "/p/" in path:
            return URL_TYPE_DIRECT_PRODUCT
        return URL_TYPE_CATEGORY

    # Max Fashion
    if "maxfashion.in" in host or "maxfashion.com" in host:
        if "/p/" in path or "/shop-" in path:
            return URL_TYPE_DIRECT_PRODUCT
        if "/c/" in path or "/categories/" in path:
            return URL_TYPE_CATEGORY

    # Savana
    if "savana.com" in host:
        if any(seg in path for seg in ("/details/", "/product/", "/products/")):
            return URL_TYPE_DIRECT_PRODUCT
        return URL_TYPE_CATEGORY

    # General Indian fashion retailers (Myntra, AJIO, Tata CLiQ, Nykaa Fashion, Biba, Flipkart, etc.)
    if any(seg in path for seg in ("/p/", "/dp/", "/product/", "/products/", "/buy", "/p-mp", "/details/")):
        return URL_TYPE_DIRECT_PRODUCT
    if any(seg in path for seg in ("/c/", "/categories/", "/collections/", "/category/")):
        return URL_TYPE_CATEGORY

    return URL_TYPE_CATEGORY


def build_verified_amazon_in_url(
    raw_url: Optional[str],
    asin: Optional[str],
    confirmed_domain: Optional[str] = None,
) -> Optional[str]:
    """
    Return a verified direct Amazon India product URL.
    Only constructs https://www.amazon.in/dp/<ASIN> when:
      1. ASIN is strictly validated (10 alphanumeric chars), AND
      2. Amazon India domain is confirmed via `raw_url` host or API `confirmed_domain`.
    Never fabricates a URL if Amazon India cannot be verified.
    """
    valid_asin = extract_asin(raw_url, asin)
    raw_clean = (raw_url or "").strip()
    raw_host = ""
    if raw_clean.startswith(("http://", "https://")):
        try:
            raw_host = (urlparse(raw_clean).hostname or "").lower().removeprefix("www.")
        except Exception:
            raw_host = ""

    dom_clean = (confirmed_domain or "").strip().lower().removeprefix("www.")
    is_amazon_in_confirmed = (
        raw_host == "amazon.in"
        or raw_host.endswith(".amazon.in")
        or dom_clean == "amazon.in"
        or dom_clean.endswith(".amazon.in")
    )

    if not is_amazon_in_confirmed:
        return None

    if valid_asin:
        return f"https://www.amazon.in/dp/{valid_asin}"

    if raw_clean.startswith(("http://", "https://")) and raw_host.endswith("amazon.in"):
        return raw_clean

    return None
