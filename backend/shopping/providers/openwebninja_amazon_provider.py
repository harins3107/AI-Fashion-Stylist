"""
OpenWeb Ninja Real-Time Amazon Data Provider (Amazon India).

Official verified endpoint:
  GET https://api.openwebninja.com/realtime-amazon-data/search
  Header: x-api-key: <OPENWEBNINJA_API_KEY>
  Params: query, country=IN, page=1

Features:
- Strictly targets Amazon India (amazon.in) with INR pricing and direct /dp/<ASIN> URLs.
- Preserves ASIN, current price, original MRP, ratings/reviews, delivery/availability,
  variation flags, and safe Amazon metadata in raw_attributes.
- Independent TTL cache, rate-limit spacing, in-flight request deduplication,
  explicit error categorization, and telemetry without ever logging secrets.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

from ..cache import ShoppingQueryCache
from ..env import get_cache_ttl_seconds, load_project_env
from ..models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from ..retailers import (
    RETAILER_REGISTRY,
    infer_category_from_text,
    infer_color_from_text,
    matches_color_filter,
    parse_inr_price,
    parse_shopping_query,
)
from ..telemetry import (
    ERROR_AUTH,
    ERROR_INVALID_RESPONSE,
    ERROR_NETWORK,
    ERROR_NONE,
    ERROR_RATE_LIMIT,
    ERROR_SERVER,
    ERROR_SERVICE,
    ERROR_TIMEOUT,
    ERROR_UNCONFIGURED,
    AsyncInFlightDeduplicator,
    AsyncMinIntervalLimiter,
    ProviderCallEvent,
    classify_http_error_category,
    get_usage_tracker,
)
from ..url_utils import (
    URL_TYPE_DIRECT_PRODUCT,
    URL_TYPE_INVALID,
    build_verified_amazon_in_url,
    classify_product_url,
    extract_asin,
)
from .base import BaseProductSearchProvider

logger = logging.getLogger("ai_fashion_stylist.shopping.openwebninja_amazon")

AMAZON_DATA_ENDPOINT = "https://api.openwebninja.com/realtime-amazon-data/search"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MIN_INTERVAL_SECONDS = 1.05  # Respects OpenWeb Ninja free-plan 1 req/s limit

_AMAZON_CACHE = ShoppingQueryCache(max_entries=256, default_ttl_seconds=get_cache_ttl_seconds())
_AMAZON_RATE_LIMITER = AsyncMinIntervalLimiter(min_interval_seconds=DEFAULT_MIN_INTERVAL_SECONDS)
_AMAZON_INFLIGHT = AsyncInFlightDeduplicator()


def clear_openwebninja_amazon_cache() -> None:
    """Clear the OpenWeb Ninja Amazon Data query cache."""
    _AMAZON_CACHE.clear()


def _parse_availability(item: Dict[str, Any]) -> Tuple[Optional[bool], Optional[str]]:
    raw_avail = str(item.get("product_availability") or "").strip()
    delivery = str(item.get("delivery") or "").strip()
    combined = f"{raw_avail} {delivery}".lower()

    if any(tok in combined for tok in ("currently unavailable", "out of stock", "sold out")):
        return False, raw_avail or "Out of stock"
    if delivery:
        return True, delivery
    if raw_avail:
        return True, raw_avail
    return None, None


def _parse_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


class OpenWebNinjaAmazonProvider(BaseProductSearchProvider):
    """
    Dedicated Amazon India product search provider backed by OpenWeb Ninja
    Real-Time Amazon Data API (country=IN).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        cache: Optional[ShoppingQueryCache] = None,
        cache_ttl_seconds: Optional[int] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        min_interval_seconds: Optional[float] = None,
    ):
        load_project_env()
        self._explicit_api_key = api_key
        self._timeout = timeout_seconds
        self._cache = cache if cache is not None else _AMAZON_CACHE
        self._cache_ttl = (
            cache_ttl_seconds if cache_ttl_seconds is not None else get_cache_ttl_seconds()
        )
        self._transport = transport
        # Avoid artificial sleep during mocked tests when transport is injected
        if min_interval_seconds is not None:
            self._rate_limiter = AsyncMinIntervalLimiter(min_interval_seconds)
        elif transport is not None:
            self._rate_limiter = AsyncMinIntervalLimiter(0.0)
        else:
            self._rate_limiter = _AMAZON_RATE_LIMITER
        self._inflight = AsyncInFlightDeduplicator() if transport is not None else _AMAZON_INFLIGHT

    def _get_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        load_project_env()
        return os.environ.get("OPENWEBNINJA_API_KEY", "").strip()

    @property
    def provider_id(self) -> str:
        return "openwebninja_amazon_data"

    @property
    def provider_name(self) -> str:
        return "Amazon India Direct (OpenWeb Ninja)"

    @property
    def is_configured(self) -> bool:
        key = self._get_api_key()
        return bool(key and len(key) > 5 and not key.lower().startswith("your-"))

    @property
    def is_live(self) -> bool:
        return True

    def _build_query(self, cleaned_query: str, category: str, color: Optional[str]) -> str:
        parts: List[str] = []
        base = (cleaned_query or "").strip()
        if base:
            parts.append(base)
        if color and color.lower() != "all" and color.lower() not in base.lower():
            parts.insert(0, color.strip())
        if category and category.lower() != "all" and category.lower() not in base.lower():
            parts.append(category.strip())
        final = " ".join(parts).strip()
        return final or "women fashion clothing"

    def _build_cache_key(
        self,
        query: str,
        category: str,
        color: Optional[str],
        min_price: Optional[float],
        max_price: Optional[float],
        limit: int,
    ) -> Tuple[Any, ...]:
        return (
            self.provider_id,
            query.lower().strip(),
            (category or "all").lower(),
            (color or "").lower().strip(),
            min_price,
            max_price,
            limit,
        )

    async def _fetch_amazon_in(
        self,
        client: httpx.AsyncClient,
        query: str,
        page: int = 1,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], Optional[str], str, Optional[int], int]:
        """
        Execute a single Amazon India search call.
        Returns (products, confirmed_domain, error_message, error_category, http_status, duration_ms).
        """
        await self._rate_limiter.acquire()
        t0 = time.perf_counter()
        params = {
            "query": query,
            "country": "IN",
            "page": str(max(1, page)),
        }

        try:
            resp = await client.get(
                AMAZON_DATA_ENDPOINT,
                headers={"x-api-key": self._get_api_key()},
                params=params,
                timeout=self._timeout,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            if resp.status_code in (401, 403):
                return (
                    [],
                    None,
                    "Amazon Data authentication or subscription failed.",
                    ERROR_AUTH,
                    resp.status_code,
                    elapsed_ms,
                )
            if resp.status_code == 429:
                return (
                    [],
                    None,
                    "Amazon Data rate limit or monthly quota reached.",
                    ERROR_RATE_LIMIT,
                    resp.status_code,
                    elapsed_ms,
                )
            if resp.status_code >= 500:
                return (
                    [],
                    None,
                    f"Amazon Data upstream server error (HTTP {resp.status_code}).",
                    ERROR_SERVER,
                    resp.status_code,
                    elapsed_ms,
                )
            if resp.status_code >= 400:
                return (
                    [],
                    None,
                    f"Amazon Data rejected request (HTTP {resp.status_code}).",
                    ERROR_SERVICE,
                    resp.status_code,
                    elapsed_ms,
                )

            payload = resp.json()
            if not isinstance(payload, dict):
                return (
                    [],
                    None,
                    "Amazon Data returned an unexpected payload format.",
                    ERROR_INVALID_RESPONSE,
                    resp.status_code,
                    elapsed_ms,
                )

            if str(payload.get("status") or "").upper() == "ERROR" or payload.get("error"):
                raw_err = payload.get("error")
                err_msg = (
                    str(raw_err.get("message") or raw_err)
                    if isinstance(raw_err, dict)
                    else str(raw_err or "Amazon Data service error.")
                )
                err_cat = classify_http_error_category(resp.status_code, err_msg)
                return [], None, err_msg, err_cat, resp.status_code, elapsed_ms

            data = payload.get("data")
            if not isinstance(data, dict):
                return [], None, None, ERROR_NONE, resp.status_code, elapsed_ms

            domain = str(data.get("domain") or "").strip() or None
            products = data.get("products")
            if not isinstance(products, list):
                products = []
            return products, domain, None, ERROR_NONE, resp.status_code, elapsed_ms

        except httpx.TimeoutException:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning("OpenWeb Ninja Amazon Data timed out for query=%r (%dms)", query, elapsed_ms)
            return (
                [],
                None,
                f"Amazon India search timed out after {self._timeout:.0f}s.",
                ERROR_TIMEOUT,
                None,
                elapsed_ms,
            )
        except httpx.RequestError as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning("OpenWeb Ninja Amazon Data network error: %s", type(exc).__name__)
            return (
                [],
                None,
                f"Network error contacting Amazon India provider ({type(exc).__name__}).",
                ERROR_NETWORK,
                None,
                elapsed_ms,
            )
        except ValueError:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return (
                [],
                None,
                "Invalid JSON response from Amazon India provider.",
                ERROR_INVALID_RESPONSE,
                None,
                elapsed_ms,
            )

    def _parse_candidate(
        self,
        item: Dict[str, Any],
        confirmed_domain: Optional[str],
        effective_category: str,
        effective_color: Optional[str],
        effective_min_price: Optional[float],
        effective_max_price: Optional[float],
        now_ts: str,
    ) -> Optional[ProductCandidate]:
        if not isinstance(item, dict):
            return None

        title = str(item.get("product_title") or item.get("title") or "").strip()
        if not title:
            return None

        raw_url = str(item.get("product_url") or "").strip() or None
        asin = extract_asin(raw_url, item.get("asin"))
        verified_url = build_verified_amazon_in_url(raw_url, asin, confirmed_domain)
        if not verified_url:
            # Reject non-Amazon.in items or unverified URLs without fabricating links
            return None

        url_type = classify_product_url(verified_url)
        if url_type == URL_TYPE_INVALID:
            return None

        # Verify INR currency when explicitly reported
        raw_currency = str(item.get("currency") or "").strip().upper()
        if raw_currency and raw_currency != "INR":
            return None

        price_val = parse_inr_price(item.get("product_price"))
        original_price_val = parse_inr_price(item.get("product_original_price"))
        if original_price_val is not None and price_val is not None and original_price_val <= price_val:
            original_price_val = None

        if effective_min_price is not None:
            if price_val is None or price_val < effective_min_price:
                return None
        if effective_max_price is not None:
            if price_val is None or price_val > effective_max_price:
                return None

        inferred_color = infer_color_from_text(title)
        if effective_color:
            if not matches_color_filter(
                effective_color,
                title=title,
                color=inferred_color,
                description=None,
            ):
                return None

        raw_img = str(item.get("product_photo") or "").strip()
        image_url = raw_img if raw_img.startswith(("http://", "https://")) else None

        category = (
            effective_category
            if effective_category and effective_category != "all"
            else infer_category_from_text(title)
        )

        in_stock, availability = _parse_availability(item)
        rating = _parse_float(item.get("product_star_rating"))
        reviews = _parse_int(item.get("product_num_ratings"))
        if reviews == 0 and rating is None:
            reviews = None

        raw_brand = item.get("product_brand") or item.get("brand")
        brand = str(raw_brand).strip() if raw_brand else None

        has_variations = (
            bool(item["has_variations"])
            if item.get("has_variations") is not None
            else None
        )

        prod_id = f"amz_in_{asin}" if asin else f"amz_in_{abs(hash(verified_url)) % 10**10}"

        safe_raw: Dict[str, Any] = {
            "asin": asin,
            "domain": confirmed_domain or "www.amazon.in",
            "link_type": "direct" if url_type == URL_TYPE_DIRECT_PRODUCT else url_type,
            "raw_price": item.get("product_price"),
            "raw_original_price": item.get("product_original_price"),
            "delivery": item.get("delivery"),
            "sales_volume": item.get("sales_volume"),
            "is_prime": item.get("is_prime"),
            "is_best_seller": item.get("is_best_seller"),
            "is_amazon_choice": item.get("is_amazon_choice"),
            "coupon_text": item.get("coupon_text"),
            "product_num_offers": item.get("product_num_offers"),
            "product_minimum_offer_price": item.get("product_minimum_offer_price"),
            "has_variations": has_variations,
        }
        if isinstance(item.get("product_variations"), (dict, list)):
            safe_raw["product_variations"] = item["product_variations"]

        return ProductCandidate(
            id=prod_id,
            title=title,
            retailer=RETAILER_REGISTRY["amazon_in"]["name"],
            retailer_id="amazon_in",
            category=category,
            product_url=verified_url,
            url_type=url_type,
            image_url=image_url,
            price=price_val,
            original_price=original_price_val,
            currency="INR",
            color=inferred_color,
            color_hex=None,
            brand=brand,
            description=None,
            in_stock=in_stock,
            availability=availability,
            rating=rating,
            reviews=reviews,
            asin=asin,
            has_variations=has_variations,
            retrieval_timestamp=now_ts,
            source_provider=self.provider_id,
            raw_attributes={k: v for k, v in safe_raw.items() if v is not None},
        )

    async def asearch_with_metadata(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> ProviderSearchResult:
        if not self.is_configured:
            status = RetailerSearchStatus(
                retailer_id="amazon_in",
                retailer_name=RETAILER_REGISTRY["amazon_in"]["name"],
                status="unconfigured",
                product_count=0,
                error="OPENWEBNINJA_API_KEY is not configured in the backend environment.",
                error_category=ERROR_UNCONFIGURED,
                query_mode="amazon_direct",
            )
            return ProviderSearchResult(
                candidates=[],
                retailer_statuses=[status],
                cache_hit=False,
                api_calls_made=0,
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error=status.error,
                error_category=ERROR_UNCONFIGURED,
            )

        parsed = parse_shopping_query(
            raw_query=filter_params.query,
            explicit_min_price=filter_params.min_price,
            explicit_max_price=filter_params.max_price,
            explicit_color=filter_params.color,
            explicit_category=filter_params.category,
        )
        query = self._build_query(
            cleaned_query=parsed["cleaned_query"],
            category=parsed["category"],
            color=parsed["color"],
        )
        eff_min = parsed["min_price"]
        eff_max = parsed["max_price"]
        eff_color = parsed["color"]
        eff_cat = parsed["category"]
        limit = max(1, min(int(filter_params.limit or 24), 60))

        cache_key = self._build_cache_key(query, eff_cat, eff_color, eff_min, eff_max, limit)
        cached = self._cache.get(cache_key)
        if cached is not None:
            cached.cache_hit = True
            cached.api_calls_made = 0
            event = ProviderCallEvent(
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                search_type="amazon_direct",
                http_status=200,
                duration_ms=0,
                estimated_requests=0,
                cache_hit=True,
                error_category=ERROR_NONE,
            )
            get_usage_tracker().record(event)
            cached.provider_events = [event.to_dict()]
            return cached

        async def _execute() -> ProviderSearchResult:
            client_kwargs: Dict[str, Any] = {
                "headers": {"User-Agent": "AI-Fashion-Stylist/2.0"},
                "follow_redirects": True,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport

            async with httpx.AsyncClient(**client_kwargs) as client:
                raw_items, domain, err, err_cat, http_status, elapsed_ms = (
                    await self._fetch_amazon_in(client, query, page=1)
                )

            event = ProviderCallEvent(
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                search_type="amazon_direct",
                http_status=http_status,
                duration_ms=elapsed_ms,
                estimated_requests=1,
                cache_hit=False,
                error_category=err_cat,
            )
            get_usage_tracker().record(event)

            if err:
                status_str = "timeout" if err_cat == ERROR_TIMEOUT else "error"
                status = RetailerSearchStatus(
                    retailer_id="amazon_in",
                    retailer_name=RETAILER_REGISTRY["amazon_in"]["name"],
                    status=status_str,
                    product_count=0,
                    error=err,
                    error_category=err_cat,
                    duration_ms=elapsed_ms,
                    query_mode="amazon_direct",
                )
                return ProviderSearchResult(
                    candidates=[],
                    retailer_statuses=[status],
                    cache_hit=False,
                    api_calls_made=1,
                    provider_id=self.provider_id,
                    provider_name=self.provider_name,
                    error=err,
                    error_category=err_cat,
                    provider_events=[event.to_dict()],
                )

            now_ts = datetime.now(timezone.utc).isoformat()
            candidates: List[ProductCandidate] = []
            seen_asins: set[str] = set()
            seen_urls: set[str] = set()

            for item in raw_items:
                cand = self._parse_candidate(
                    item=item,
                    confirmed_domain=domain,
                    effective_category=eff_cat,
                    effective_color=eff_color,
                    effective_min_price=eff_min,
                    effective_max_price=eff_max,
                    now_ts=now_ts,
                )
                if cand is None:
                    continue
                if cand.asin and cand.asin in seen_asins:
                    continue
                if cand.product_url in seen_urls:
                    continue
                if cand.asin:
                    seen_asins.add(cand.asin)
                seen_urls.add(cand.product_url)
                candidates.append(cand)
                if len(candidates) >= limit:
                    break

            status = RetailerSearchStatus(
                retailer_id="amazon_in",
                retailer_name=RETAILER_REGISTRY["amazon_in"]["name"],
                status="success" if candidates else "empty",
                product_count=len(candidates),
                error=None,
                error_category=ERROR_NONE,
                duration_ms=elapsed_ms,
                query_mode="amazon_direct",
            )
            result = ProviderSearchResult(
                candidates=candidates,
                retailer_statuses=[status],
                cache_hit=False,
                api_calls_made=1,
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error=None,
                error_category=ERROR_NONE,
                provider_events=[event.to_dict()],
            )

            if self._cache_ttl > 0:
                self._cache.set(cache_key, result, ttl_seconds=self._cache_ttl)
            return result

        return await self._inflight.run(cache_key, _execute)

    def search_products(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> List[ProductCandidate]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run, self.asearch_with_metadata(filter_params, context_hints)
                ).result().candidates

        return asyncio.run(self.asearch_with_metadata(filter_params, context_hints)).candidates
