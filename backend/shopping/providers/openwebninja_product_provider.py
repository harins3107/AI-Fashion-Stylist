"""
OpenWeb Ninja Real-Time Product Search v2 Provider (Conditional Failover Backup).

Official verified endpoint:
  GET https://api.openwebninja.com/realtime-product-search/v2/search
  Header: x-api-key: <OPENWEBNINJA_API_KEY>
  Params: q, country=in, language=en, limit=20

Architecture role:
  Triggered ONLY as a conditional fallback when SerpApi Google Shopping returns a
  genuine provider failure (HTTP 429, 5xx, timeout, network/service error).
  Never executed in parallel with a healthy SerpApi call.
"""

from __future__ import annotations

import asyncio
import hashlib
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
    build_retailer_query,
    identify_retailer,
    infer_category_from_text,
    infer_color_from_text,
    matches_color_filter,
    normalize_retailer_list,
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
    classify_product_url,
    extract_asin,
)
from .base import BaseProductSearchProvider

logger = logging.getLogger("ai_fashion_stylist.shopping.openwebninja_product")

PRODUCT_SEARCH_ENDPOINT = "https://api.openwebninja.com/realtime-product-search/v2/search"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MIN_INTERVAL_SECONDS = 1.05

_PRODUCT_SEARCH_CACHE = ShoppingQueryCache(max_entries=256, default_ttl_seconds=get_cache_ttl_seconds())
_PRODUCT_SEARCH_LIMITER = AsyncMinIntervalLimiter(min_interval_seconds=DEFAULT_MIN_INTERVAL_SECONDS)
_PRODUCT_SEARCH_INFLIGHT = AsyncInFlightDeduplicator()


def clear_openwebninja_product_cache() -> None:
    """Clear the OpenWeb Ninja Product Search v2 query cache."""
    _PRODUCT_SEARCH_CACHE.clear()


def _stable_id(retailer_id: str, raw_id: Optional[str], url: str, title: str) -> str:
    if raw_id:
        return f"ownp_{retailer_id}_{raw_id}"
    digest = hashlib.sha1(f"{retailer_id}|{url}|{title}".encode("utf-8")).hexdigest()[:12]
    return f"ownp_{retailer_id}_{digest}"


class OpenWebNinjaProductSearchProvider(BaseProductSearchProvider):
    """
    Failover Google Shopping India product search provider powered by
    OpenWeb Ninja Real-Time Product Search API v2.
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
        self._cache = cache if cache is not None else _PRODUCT_SEARCH_CACHE
        self._cache_ttl = (
            cache_ttl_seconds if cache_ttl_seconds is not None else get_cache_ttl_seconds()
        )
        self._transport = transport
        if min_interval_seconds is not None:
            self._rate_limiter = AsyncMinIntervalLimiter(min_interval_seconds)
        elif transport is not None:
            self._rate_limiter = AsyncMinIntervalLimiter(0.0)
        else:
            self._rate_limiter = _PRODUCT_SEARCH_LIMITER
        self._inflight = AsyncInFlightDeduplicator() if transport is not None else _PRODUCT_SEARCH_INFLIGHT

    def _get_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        load_project_env()
        return os.environ.get("OPENWEBNINJA_API_KEY", "").strip()

    @property
    def provider_id(self) -> str:
        return "openwebninja_product_search"

    @property
    def provider_name(self) -> str:
        return "Google Shopping India Backup (OpenWeb Ninja)"

    @property
    def is_configured(self) -> bool:
        key = self._get_api_key()
        return bool(key and len(key) > 5 and not key.lower().startswith("your-"))

    @property
    def is_live(self) -> bool:
        return True

    def _build_query(
        self,
        cleaned_query: str,
        retailers: List[str],
        category: str,
        color: Optional[str],
    ) -> str:
        parts: List[str] = []
        base = (cleaned_query or "").strip()
        if base:
            parts.append(base)
        if color and color.lower() != "all" and color.lower() not in base.lower():
            parts.insert(0, color.strip())
        if category and category.lower() != "all" and category.lower() not in base.lower():
            parts.append(category.strip())
        combined = " ".join(parts).strip() or "women fashion clothing India"
        if len(retailers) == 1:
            return build_retailer_query(combined, retailers[0])
        return combined

    def _build_cache_key(
        self,
        query: str,
        retailers: List[str],
        category: str,
        color: Optional[str],
        min_price: Optional[float],
        max_price: Optional[float],
        limit: int,
    ) -> Tuple[Any, ...]:
        return (
            self.provider_id,
            query.lower().strip(),
            tuple(sorted(retailers)),
            (category or "all").lower(),
            (color or "").lower().strip(),
            min_price,
            max_price,
            limit,
        )

    async def _fetch_products(
        self,
        client: httpx.AsyncClient,
        query: str,
        limit: int = 20,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], str, Optional[int], int]:
        await self._rate_limiter.acquire()
        t0 = time.perf_counter()
        params = {
            "q": query,
            "country": "in",
            "language": "en",
            "limit": min(max(limit, 10), 20),
        }

        try:
            resp = await client.get(
                PRODUCT_SEARCH_ENDPOINT,
                headers={"x-api-key": self._get_api_key()},
                params=params,
                timeout=self._timeout,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            if resp.status_code in (401, 403):
                return (
                    [],
                    "OpenWeb Ninja Product Search authentication or subscription failed.",
                    ERROR_AUTH,
                    resp.status_code,
                    elapsed_ms,
                )
            if resp.status_code == 429:
                return (
                    [],
                    "OpenWeb Ninja Product Search rate limit or quota reached.",
                    ERROR_RATE_LIMIT,
                    resp.status_code,
                    elapsed_ms,
                )
            if resp.status_code >= 500:
                return (
                    [],
                    f"OpenWeb Ninja Product Search server error (HTTP {resp.status_code}).",
                    ERROR_SERVER,
                    resp.status_code,
                    elapsed_ms,
                )
            if resp.status_code >= 400:
                return (
                    [],
                    f"OpenWeb Ninja Product Search rejected request (HTTP {resp.status_code}).",
                    ERROR_SERVICE,
                    resp.status_code,
                    elapsed_ms,
                )

            payload = resp.json()
            if not isinstance(payload, dict):
                return (
                    [],
                    "Unexpected payload format from OpenWeb Ninja Product Search.",
                    ERROR_INVALID_RESPONSE,
                    resp.status_code,
                    elapsed_ms,
                )

            if str(payload.get("status") or "").upper() == "ERROR" or payload.get("error"):
                raw_err = payload.get("error")
                err_msg = (
                    str(raw_err.get("message") or raw_err)
                    if isinstance(raw_err, dict)
                    else str(raw_err or "Product Search service error.")
                )
                return (
                    [],
                    err_msg,
                    classify_http_error_category(resp.status_code, err_msg),
                    resp.status_code,
                    elapsed_ms,
                )

            data = payload.get("data")
            items: List[Dict[str, Any]] = []
            if isinstance(data, dict) and isinstance(data.get("products"), list):
                items = data["products"]
            elif isinstance(data, list):
                items = data
            elif isinstance(payload.get("products"), list):
                items = payload["products"]

            return items, None, ERROR_NONE, resp.status_code, elapsed_ms

        except httpx.TimeoutException:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning("OpenWeb Ninja Product Search timed out for query=%r (%dms)", query, elapsed_ms)
            return (
                [],
                f"Backup product search timed out after {self._timeout:.0f}s.",
                ERROR_TIMEOUT,
                None,
                elapsed_ms,
            )
        except httpx.RequestError as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning("OpenWeb Ninja Product Search network error: %s", type(exc).__name__)
            return (
                [],
                f"Network error contacting backup product search ({type(exc).__name__}).",
                ERROR_NETWORK,
                None,
                elapsed_ms,
            )
        except ValueError:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return (
                [],
                "Invalid JSON response from backup product search.",
                ERROR_INVALID_RESPONSE,
                None,
                elapsed_ms,
            )

    def _parse_candidate(
        self,
        item: Dict[str, Any],
        allowed_retailers: set[str],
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

        offer = item.get("offer") if isinstance(item.get("offer"), dict) else {}
        store = str(item.get("store_name") or offer.get("store_name") or item.get("source") or "").strip()
        offer_url = str(offer.get("offer_page_url") or item.get("offer_page_url") or "").strip()
        prod_url = str(item.get("product_page_url") or item.get("link") or "").strip()

        chosen_url = offer_url if classify_product_url(offer_url) == URL_TYPE_DIRECT_PRODUCT else (offer_url or prod_url)
        url_type = classify_product_url(chosen_url)
        if url_type == URL_TYPE_INVALID:
            return None

        retailer_id = identify_retailer(source=store, product_url=chosen_url)
        if not retailer_id or retailer_id not in allowed_retailers:
            return None

        raw_price = offer.get("price") or item.get("price") or item.get("extracted_price")
        price_val = parse_inr_price(raw_price)
        orig_price_val = parse_inr_price(item.get("original_price"))
        if orig_price_val is not None and price_val is not None and orig_price_val <= price_val:
            orig_price_val = None

        if effective_min_price is not None:
            if price_val is None or price_val < effective_min_price:
                return None
        if effective_max_price is not None:
            if price_val is None or price_val > effective_max_price:
                return None

        desc = str(item.get("product_description") or item.get("description") or "").strip() or None
        inferred_color = infer_color_from_text(f"{title} {desc or ''}")
        if effective_color:
            if not matches_color_filter(
                effective_color,
                title=title,
                color=inferred_color,
                description=desc,
            ):
                return None

        photos = item.get("product_photos") if isinstance(item.get("product_photos"), list) else []
        raw_img = str(photos[0] if photos else (item.get("thumbnail") or "")).strip()
        image_url = raw_img if raw_img.startswith(("http://", "https://")) else None

        category = (
            effective_category
            if effective_category and effective_category != "all"
            else infer_category_from_text(f"{title} {desc or ''}")
        )

        shipping = str(item.get("shipping") or offer.get("shipping") or "").strip() or None
        in_stock = True if shipping else None

        rating: Optional[float] = None
        raw_rating = item.get("product_rating") if item.get("product_rating") is not None else item.get("rating")
        if raw_rating is not None:
            try:
                rating = float(raw_rating)
            except (TypeError, ValueError):
                rating = None

        reviews: Optional[int] = None
        raw_reviews = (
            item.get("product_num_reviews")
            if item.get("product_num_reviews") is not None
            else item.get("review_count")
        )
        if raw_reviews is not None:
            try:
                reviews = int(str(raw_reviews).replace(",", ""))
            except (TypeError, ValueError):
                reviews = None

        asin = extract_asin(chosen_url)
        retailer_meta = RETAILER_REGISTRY[retailer_id]
        prod_id = _stable_id(
            retailer_id=retailer_id,
            raw_id=str(item.get("product_id")) if item.get("product_id") else None,
            url=chosen_url,
            title=title,
        )

        return ProductCandidate(
            id=prod_id,
            title=title,
            retailer=retailer_meta["name"],
            retailer_id=retailer_id,
            category=category,
            product_url=chosen_url,
            url_type=url_type,
            image_url=image_url,
            price=price_val,
            original_price=orig_price_val,
            currency="INR",
            color=inferred_color,
            color_hex=None,
            brand=None,
            description=desc,
            in_stock=in_stock,
            availability=shipping,
            rating=rating,
            reviews=reviews,
            asin=asin,
            has_variations=None,
            retrieval_timestamp=now_ts,
            source_provider=self.provider_id,
            raw_attributes={
                "source": store,
                "link_type": "direct" if url_type == URL_TYPE_DIRECT_PRODUCT else "google_shopping",
                "raw_price": raw_price,
                "shipping": shipping,
                "on_sale": item.get("on_sale"),
                "has_multiple_offers": item.get("has_multiple_offers"),
                "product_id": item.get("product_id"),
            },
        )

    async def asearch_with_metadata(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> ProviderSearchResult:
        requested_retailers = normalize_retailer_list(
            retailers=filter_params.retailers,
            retailer_id=filter_params.retailer_id,
        )
        is_failover = bool((context_hints or {}).get("is_failover", False))

        if not self.is_configured:
            statuses = [
                RetailerSearchStatus(
                    retailer_id=rid,
                    retailer_name=RETAILER_REGISTRY[rid]["name"],
                    status="unconfigured",
                    product_count=0,
                    error="OPENWEBNINJA_API_KEY is not configured.",
                    error_category=ERROR_UNCONFIGURED,
                    query_mode="failover" if is_failover else "broad",
                )
                for rid in requested_retailers
            ]
            return ProviderSearchResult(
                candidates=[],
                retailer_statuses=statuses,
                cache_hit=False,
                api_calls_made=0,
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error="OPENWEBNINJA_API_KEY is not configured.",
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
            retailers=requested_retailers,
            category=parsed["category"],
            color=parsed["color"],
        )
        eff_min = parsed["min_price"]
        eff_max = parsed["max_price"]
        eff_color = parsed["color"]
        eff_cat = parsed["category"]
        limit = max(1, min(int(filter_params.limit or 24), 60))

        cache_key = self._build_cache_key(query, requested_retailers, eff_cat, eff_color, eff_min, eff_max, limit)
        cached = self._cache.get(cache_key)
        if cached is not None:
            cached.cache_hit = True
            cached.api_calls_made = 0
            event = ProviderCallEvent(
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                search_type="failover" if is_failover else "broad",
                http_status=200,
                duration_ms=0,
                estimated_requests=0,
                cache_hit=True,
                fallback_activated=is_failover,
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
                raw_items, err, err_cat, http_status, elapsed_ms = await self._fetch_products(
                    client, query, limit=20
                )

            event = ProviderCallEvent(
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                search_type="failover" if is_failover else "broad",
                http_status=http_status,
                duration_ms=elapsed_ms,
                estimated_requests=1,
                cache_hit=False,
                fallback_activated=is_failover,
                error_category=err_cat,
            )
            get_usage_tracker().record(event)

            if err:
                status_str = "timeout" if err_cat == ERROR_TIMEOUT else "error"
                statuses = [
                    RetailerSearchStatus(
                        retailer_id=rid,
                        retailer_name=RETAILER_REGISTRY[rid]["name"],
                        status=status_str,
                        product_count=0,
                        error=err,
                        error_category=err_cat,
                        duration_ms=elapsed_ms,
                        query_mode="failover" if is_failover else "broad",
                    )
                    for rid in requested_retailers
                ]
                return ProviderSearchResult(
                    candidates=[],
                    retailer_statuses=statuses,
                    cache_hit=False,
                    api_calls_made=1,
                    provider_id=self.provider_id,
                    provider_name=self.provider_name,
                    error=err,
                    error_category=err_cat,
                    fallback_activated=is_failover,
                    fallback_provider_id=self.provider_id if is_failover else None,
                    provider_events=[event.to_dict()],
                )

            now_ts = datetime.now(timezone.utc).isoformat()
            allowed = set(requested_retailers)
            counts: Dict[str, int] = {rid: 0 for rid in requested_retailers}
            candidates: List[ProductCandidate] = []
            seen: set[str] = set()

            for item in raw_items:
                cand = self._parse_candidate(
                    item=item,
                    allowed_retailers=allowed,
                    effective_category=eff_cat,
                    effective_color=eff_color,
                    effective_min_price=eff_min,
                    effective_max_price=eff_max,
                    now_ts=now_ts,
                )
                if cand is None:
                    continue
                dedupe_key = f"{cand.retailer_id}|{cand.title.lower()}|{cand.price}"
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                candidates.append(cand)
                counts[cand.retailer_id] = counts.get(cand.retailer_id, 0) + 1
                if len(candidates) >= limit:
                    break

            statuses = [
                RetailerSearchStatus(
                    retailer_id=rid,
                    retailer_name=RETAILER_REGISTRY[rid]["name"],
                    status="success" if counts[rid] > 0 else "empty",
                    product_count=counts[rid],
                    error=None,
                    error_category=ERROR_NONE,
                    duration_ms=elapsed_ms,
                    query_mode="failover" if is_failover else "broad",
                )
                for rid in requested_retailers
            ]

            result = ProviderSearchResult(
                candidates=candidates,
                retailer_statuses=statuses,
                cache_hit=False,
                api_calls_made=1,
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error=None,
                error_category=ERROR_NONE,
                fallback_activated=is_failover,
                fallback_provider_id=self.provider_id if is_failover else None,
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
