"""
SerpApi Google Shopping India Provider (Async Multi-Retailer).

Features:
- Loads SERPAPI_API_KEY securely from environment / root .env (never hardcoded or logged).
- Uses httpx.AsyncClient with Google Shopping India (gl=in, hl=en, direct_link=true).
- Broad-first + selective concurrent targeted searches across canonical Indian fashion
  retailers to minimize API credit consumption while maximizing multi-retailer coverage.
- Strict merchant/domain verification via identify_retailer(); never assumes a result
  belongs to the requested retailer without evidence.
- Explicit URL classification, ASIN extraction, per-retailer timeout & partial-failure
  isolation, in-flight request deduplication, query-level TTL caching, and telemetry.
- Never fabricates products, prices, images, availability, or URLs.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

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

logger = logging.getLogger("ai_fashion_stylist.shopping.serpapi")

SERPAPI_ENDPOINT = "https://serpapi.com/search.json"
DEFAULT_PER_REQUEST_TIMEOUT = 18.0
MIN_BROAD_HITS_BEFORE_TARGETED = 2

# Module-level shared TTL cache (cleared in tests via clear_shopping_cache())
_QUERY_CACHE = ShoppingQueryCache(max_entries=256, default_ttl_seconds=get_cache_ttl_seconds())
_SERPAPI_INFLIGHT = AsyncInFlightDeduplicator()


def clear_shopping_cache() -> None:
    """Clear the module-level SerpApi shopping query cache."""
    _QUERY_CACHE.clear()


def _extract_product_url(item: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """
    Prefer direct merchant URL (`link` when not a Google Shopping wrapper),
    falling back to `product_link` only if direct link is unavailable.
    Returns (url, legacy_link_type).
    """
    direct = str(item.get("link") or "").strip()
    product_link = str(item.get("product_link") or "").strip()

    if direct.startswith(("http://", "https://")):
        host = (urlparse(direct).hostname or "").lower()
        if "google." not in host:
            return direct, "direct"

    if product_link.startswith(("http://", "https://")):
        return product_link, "google_shopping"

    if direct.startswith(("http://", "https://")):
        return direct, "google_shopping"

    return None, "none"


def _extract_availability(item: Dict[str, Any]) -> Tuple[Optional[bool], Optional[str]]:
    """Extract verifiable availability signals without fabricating stock status."""
    extensions = item.get("extensions") or []
    ext_text = " ".join(str(x) for x in extensions if x).lower()
    delivery = str(item.get("delivery") or "").strip()
    tag = str(item.get("tag") or "").strip()
    combined = f"{ext_text} {delivery.lower()} {tag.lower()}"

    if any(term in combined for term in ("out of stock", "sold out", "currently unavailable")):
        return False, "Out of stock"
    if delivery:
        return True, delivery
    if "in stock" in combined:
        return True, "In stock"
    return None, None


def _stable_product_id(retailer_id: str, raw_id: Optional[str], url: str, title: str) -> str:
    if raw_id:
        return f"serp_{retailer_id}_{raw_id}"
    digest = hashlib.sha1(f"{retailer_id}|{url}|{title}".encode("utf-8")).hexdigest()[:12]
    return f"serp_{retailer_id}_{digest}"


def _interleave_by_retailer(
    by_retailer: Dict[str, List[ProductCandidate]],
    retailer_order: List[str],
    limit: int,
) -> List[ProductCandidate]:
    """
    Round-robin interleave verified candidates across retailers so no single
    retailer crowds out others when applying the overall result limit.
    """
    result: List[ProductCandidate] = []
    seen_keys: set[str] = set()
    indices = {rid: 0 for rid in retailer_order}

    while len(result) < limit:
        added_any = False
        for rid in retailer_order:
            items = by_retailer.get(rid) or []
            while indices[rid] < len(items):
                cand = items[indices[rid]]
                indices[rid] += 1
                dedupe_key = f"{cand.retailer_id}|{(cand.product_url or '').lower()}|{cand.title.lower()}"
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)
                result.append(cand)
                added_any = True
                break
            if len(result) >= limit:
                break
        if not added_any:
            break

    return result


class SerpApiShoppingProvider(BaseProductSearchProvider):
    """
    Async multi-retailer Google Shopping India provider powered by SerpApi.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout_seconds: float = DEFAULT_PER_REQUEST_TIMEOUT,
        cache: Optional[ShoppingQueryCache] = None,
        cache_ttl_seconds: Optional[int] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        min_broad_hits_per_retailer: int = MIN_BROAD_HITS_BEFORE_TARGETED,
    ):
        load_project_env()
        self._explicit_api_key = api_key
        self._timeout = timeout_seconds
        self._cache = cache if cache is not None else _QUERY_CACHE
        self._cache_ttl = (
            cache_ttl_seconds if cache_ttl_seconds is not None else get_cache_ttl_seconds()
        )
        self._transport = transport
        self._min_broad_hits = max(1, min_broad_hits_per_retailer)
        self._inflight = AsyncInFlightDeduplicator() if transport is not None else _SERPAPI_INFLIGHT

    def _get_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        load_project_env()
        return os.environ.get("SERPAPI_API_KEY", "").strip()

    @property
    def provider_id(self) -> str:
        return "serpapi_google_shopping"

    @property
    def provider_name(self) -> str:
        return "Google Shopping India (SerpApi Live)"

    @property
    def is_configured(self) -> bool:
        key = self._get_api_key()
        return bool(key and len(key) > 5 and not key.lower().startswith("your-"))

    @property
    def is_live(self) -> bool:
        return True

    def _build_cache_key(
        self,
        cleaned_query: str,
        retailers: List[str],
        skip_targeted: Set[str],
        category: str,
        color: Optional[str],
        min_price: Optional[float],
        max_price: Optional[float],
        limit: int,
    ) -> Tuple[Any, ...]:
        return (
            self.provider_id,
            cleaned_query.lower().strip(),
            tuple(sorted(retailers)),
            tuple(sorted(skip_targeted)),
            (category or "all").lower(),
            (color or "").lower().strip(),
            min_price,
            max_price,
            limit,
        )

    def _build_serpapi_params(
        self,
        query: str,
        min_price: Optional[float],
        max_price: Optional[float],
        num: int = 40,
    ) -> Dict[str, Any]:
        # Note: Passing min_price/max_price upstream to Google Shopping India (ibp=oshop)
        # frequently causes empty responses for Amazon/Savana/Max Fashion; strict INR
        # budget bounds are enforced reliably in Python post-filtering after parsing prices.
        return {
            "engine": "google_shopping",
            "q": query,
            "gl": "in",
            "hl": "en",
            "direct_link": "true",
            "num": min(max(num, 10), 60),
            "api_key": self._get_api_key(),
        }

    async def _fetch_serpapi_detailed(
        self,
        client: httpx.AsyncClient,
        query: str,
        min_price: Optional[float],
        max_price: Optional[float],
        num: int = 40,
        search_type: str = "broad",
    ) -> Tuple[List[Dict[str, Any]], Optional[str], str, Optional[int], int, ProviderCallEvent]:
        """
        Execute a single async SerpApi Google Shopping India call with full telemetry.
        Returns (shopping_results, error_message, error_category, http_status, duration_ms, event).
        """
        t0 = time.perf_counter()
        params = self._build_serpapi_params(query, min_price, max_price, num=num)
        http_status: Optional[int] = None
        err_msg: Optional[str] = None
        err_cat: str = ERROR_NONE
        results: List[Dict[str, Any]] = []

        try:
            resp = await client.get(
                SERPAPI_ENDPOINT,
                params=params,
                timeout=self._timeout,
            )
            http_status = resp.status_code
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            if resp.status_code in (401, 403):
                err_msg = "SerpApi authentication failed (invalid SERPAPI_API_KEY)."
                err_cat = ERROR_AUTH
            elif resp.status_code == 429:
                err_msg = "SerpApi rate limit or monthly search quota reached."
                err_cat = ERROR_RATE_LIMIT
            elif resp.status_code >= 500:
                err_msg = f"SerpApi upstream server error (HTTP {resp.status_code})."
                err_cat = ERROR_SERVER
            elif resp.status_code >= 400:
                err_msg = f"SerpApi returned HTTP {resp.status_code}."
                err_cat = ERROR_SERVICE
            else:
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("error"):
                    err_str = str(payload["error"])
                    # SerpApi returns HTTP 200 with this message when Google simply has 0 matches
                    if "hasn't returned any results" in err_str.lower():
                        results = []
                    else:
                        err_msg = err_str
                        err_cat = classify_http_error_category(resp.status_code, err_str)
                else:
                    raw_list = payload.get("shopping_results") if isinstance(payload, dict) else []
                    results = raw_list if isinstance(raw_list, list) else []

        except httpx.TimeoutException:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning("SerpApi request timed out for query=%r (%dms)", query, elapsed_ms)
            err_msg = f"Search timed out after {self._timeout:.0f}s."
            err_cat = ERROR_TIMEOUT
        except httpx.RequestError as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            logger.warning("SerpApi network error for query=%r: %s", query, type(exc).__name__)
            err_msg = f"Network error contacting search provider ({type(exc).__name__})."
            err_cat = ERROR_NETWORK
        except ValueError:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            err_msg = "Invalid JSON response received from search provider."
            err_cat = ERROR_INVALID_RESPONSE

        event = ProviderCallEvent(
            provider_id=self.provider_id,
            provider_name=self.provider_name,
            search_type=search_type,
            http_status=http_status,
            duration_ms=elapsed_ms,
            estimated_requests=1,
            cache_hit=False,
            error_category=err_cat,
        )
        get_usage_tracker().record(event)
        return results, err_msg, err_cat, http_status, elapsed_ms, event

    async def _fetch_serpapi(
        self,
        client: httpx.AsyncClient,
        query: str,
        min_price: Optional[float],
        max_price: Optional[float],
        num: int = 40,
    ) -> Tuple[List[Dict[str, Any]], Optional[str], int]:
        """Backward-compatible helper returning (shopping_results, error_message, duration_ms)."""
        items, err, _, _, elapsed_ms, _ = await self._fetch_serpapi_detailed(
            client, query, min_price, max_price, num=num, search_type="broad"
        )
        return items, err, elapsed_ms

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
        """
        Convert a raw SerpApi google_shopping result into a verified ProductCandidate.
        Returns None if merchant cannot be verified, URL/title missing, or filters exclude it.
        """
        title = str(item.get("title") or "").strip()
        if not title:
            return None

        product_url, link_type = _extract_product_url(item)
        if not product_url:
            return None
        url_type = classify_product_url(product_url)
        if url_type == URL_TYPE_INVALID:
            return None

        source = str(item.get("source") or "").strip()
        retailer_id = identify_retailer(source=source, product_url=product_url)
        if not retailer_id or retailer_id not in allowed_retailers:
            return None

        # Parse numeric INR price from extracted_price first, then formatted price string
        price_val = parse_inr_price(item.get("extracted_price"))
        if price_val is None:
            price_val = parse_inr_price(item.get("price"))

        orig_price_val = parse_inr_price(item.get("extracted_old_price"))
        if orig_price_val is None:
            orig_price_val = parse_inr_price(item.get("old_price"))
        if orig_price_val is not None and price_val is not None and orig_price_val <= price_val:
            orig_price_val = None

        # Enforce strict budget bounds when requested
        if effective_min_price is not None:
            if price_val is None or price_val < effective_min_price:
                return None
        if effective_max_price is not None:
            if price_val is None or price_val > effective_max_price:
                return None

        snippet = str(item.get("snippet") or "").strip() or None
        inferred_color = infer_color_from_text(f"{title} {snippet or ''}")

        # Enforce explicit color filter when provided
        if effective_color:
            if not matches_color_filter(
                effective_color,
                title=title,
                color=inferred_color,
                description=snippet,
            ):
                return None

        # Image URL (never fabricate an image if none returned)
        raw_img = str(item.get("thumbnail") or item.get("serpapi_thumbnail") or "").strip()
        image_url = raw_img if raw_img.startswith(("http://", "https://")) else None

        # Category: prefer explicit selected category, else infer honestly from title/snippet
        category = (
            effective_category
            if effective_category and effective_category != "all"
            else infer_category_from_text(f"{title} {snippet or ''}")
        )

        # Availability: only set when verifiable from response metadata
        in_stock, availability = _extract_availability(item)

        # Rating & reviews (only when genuinely returned)
        rating: Optional[float] = None
        if item.get("rating") is not None:
            try:
                rating = float(item["rating"])
            except (TypeError, ValueError):
                rating = None

        reviews: Optional[int] = None
        if item.get("reviews") is not None:
            try:
                reviews = int(str(item["reviews"]).replace(",", ""))
            except (TypeError, ValueError):
                reviews = None

        raw_brand = item.get("brand")
        brand = str(raw_brand).strip() if raw_brand else None
        asin = extract_asin(product_url)

        retailer_meta = RETAILER_REGISTRY[retailer_id]
        prod_id = _stable_product_id(
            retailer_id=retailer_id,
            raw_id=str(item.get("product_id")) if item.get("product_id") else None,
            url=product_url,
            title=title,
        )

        return ProductCandidate(
            id=prod_id,
            title=title,
            retailer=retailer_meta["name"],
            retailer_id=retailer_id,
            category=category,
            product_url=product_url,
            url_type=url_type,
            image_url=image_url,
            price=price_val,
            original_price=orig_price_val,
            currency="INR",
            color=inferred_color,
            color_hex=None,
            brand=brand,
            description=snippet,
            in_stock=in_stock,
            availability=availability,
            rating=rating,
            reviews=reviews,
            asin=asin,
            has_variations=None,
            retrieval_timestamp=now_ts,
            source_provider=self.provider_id,
            raw_attributes={
                "source": source,
                "link_type": "direct" if url_type == URL_TYPE_DIRECT_PRODUCT else link_type,
                "raw_price": item.get("price"),
                "delivery": item.get("delivery"),
                "extensions": item.get("extensions"),
                "product_id": item.get("product_id"),
            },
        )

    def _build_base_query(
        self,
        cleaned_query: str,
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
        final = " ".join(parts).strip()
        return final or "women fashion clothing India"

    async def asearch_with_metadata(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> ProviderSearchResult:
        requested_retailers = normalize_retailer_list(
            retailers=filter_params.retailers,
            retailer_id=filter_params.retailer_id,
        )
        skip_targeted: Set[str] = set((context_hints or {}).get("skip_targeted_retailers") or [])

        if not self.is_configured:
            statuses = [
                RetailerSearchStatus(
                    retailer_id=rid,
                    retailer_name=RETAILER_REGISTRY[rid]["name"],
                    status="unconfigured",
                    product_count=0,
                    error="SERPAPI_API_KEY is not configured in the backend environment.",
                    error_category=ERROR_UNCONFIGURED,
                    query_mode="broad",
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
                error="Live search requires SERPAPI_API_KEY in root .env.",
                error_category=ERROR_UNCONFIGURED,
            )

        parsed = parse_shopping_query(
            raw_query=filter_params.query,
            explicit_min_price=filter_params.min_price,
            explicit_max_price=filter_params.max_price,
            explicit_color=filter_params.color,
            explicit_category=filter_params.category,
        )

        base_query = self._build_base_query(
            cleaned_query=parsed["cleaned_query"],
            category=parsed["category"],
            color=parsed["color"],
        )
        eff_min = parsed["min_price"]
        eff_max = parsed["max_price"]
        eff_color = parsed["color"]
        eff_cat = parsed["category"]
        limit = max(1, min(int(filter_params.limit or 24), 60))

        cache_key = self._build_cache_key(
            cleaned_query=base_query,
            retailers=requested_retailers,
            skip_targeted=skip_targeted,
            category=eff_cat,
            color=eff_color,
            min_price=eff_min,
            max_price=eff_max,
            limit=limit,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            cached.cache_hit = True
            cached.api_calls_made = 0
            event = ProviderCallEvent(
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                search_type="broad",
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
            now_ts = datetime.now(timezone.utc).isoformat()
            by_retailer: Dict[str, List[ProductCandidate]] = {rid: [] for rid in requested_retailers}
            seen_per_retailer: Dict[str, set[str]] = {rid: set() for rid in requested_retailers}
            retailer_errors: Dict[str, Optional[str]] = {rid: None for rid in requested_retailers}
            retailer_err_cats: Dict[str, str] = {rid: ERROR_NONE for rid in requested_retailers}
            retailer_durations: Dict[str, int] = {rid: 0 for rid in requested_retailers}
            retailer_modes: Dict[str, str] = {rid: "broad" for rid in requested_retailers}
            events: List[Dict[str, Any]] = []
            api_calls_made = 0

            def _ingest_items(raw_items: List[Dict[str, Any]], allowed: set[str]) -> None:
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
                    dedupe_key = f"{cand.product_url.lower()}|{cand.title.lower()}"
                    if dedupe_key in seen_per_retailer[cand.retailer_id]:
                        continue
                    seen_per_retailer[cand.retailer_id].add(dedupe_key)
                    by_retailer[cand.retailer_id].append(cand)

            client_kwargs: Dict[str, Any] = {
                "headers": {"User-Agent": "AI-Fashion-Stylist/2.0"},
                "follow_redirects": True,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport

            async with httpx.AsyncClient(**client_kwargs) as client:
                if len(requested_retailers) == 1:
                    only_rid = requested_retailers[0]
                    retailer_modes[only_rid] = "targeted"
                    targeted_q = build_retailer_query(base_query, only_rid)
                    raw_items, err, err_cat, _, elapsed, ev = await self._fetch_serpapi_detailed(
                        client, targeted_q, eff_min, eff_max, num=min(limit * 2, 40), search_type="targeted"
                    )
                    api_calls_made += 1
                    events.append(ev.to_dict())
                    retailer_durations[only_rid] = elapsed
                    if err:
                        retailer_errors[only_rid] = err
                        retailer_err_cats[only_rid] = err_cat
                    else:
                        _ingest_items(raw_items, {only_rid})
                else:
                    # Stage 1: Single broad Google Shopping India query (1 call)
                    broad_items, broad_err, broad_err_cat, _, broad_ms, broad_ev = (
                        await self._fetch_serpapi_detailed(
                            client, base_query, eff_min, eff_max, num=40, search_type="broad"
                        )
                    )
                    api_calls_made += 1
                    events.append(broad_ev.to_dict())

                    for rid in requested_retailers:
                        retailer_durations[rid] = broad_ms

                    if broad_err:
                        # Hard upstream failure (auth, rate_limit, server, timeout, network) ->
                        # short-circuit cleanly so HybridShoppingRouter can trigger fallback without wasting credits
                        if broad_err_cat in (
                            ERROR_AUTH,
                            ERROR_RATE_LIMIT,
                            ERROR_SERVER,
                            ERROR_TIMEOUT,
                            ERROR_NETWORK,
                        ):
                            for rid in requested_retailers:
                                retailer_errors[rid] = broad_err
                                retailer_err_cats[rid] = broad_err_cat
                            missing_retailers: List[str] = []
                        else:
                            missing_retailers = [
                                rid for rid in requested_retailers if rid not in skip_targeted
                            ]
                    else:
                        _ingest_items(broad_items, set(requested_retailers))
                        missing_retailers = [
                            rid
                            for rid in requested_retailers
                            if rid not in skip_targeted
                            and len(by_retailer[rid]) < self._min_broad_hits
                        ]

                    # Stage 2: Concurrent targeted searches ONLY for uncovered non-skipped retailers
                    if missing_retailers:
                        async def _run_targeted(
                            rid: str,
                        ) -> Tuple[str, List[Dict[str, Any]], Optional[str], str, int, ProviderCallEvent]:
                            q = build_retailer_query(base_query, rid)
                            items, err, err_cat, _, ms, ev = await self._fetch_serpapi_detailed(
                                client, q, eff_min, eff_max, num=20, search_type="targeted"
                            )
                            return rid, items, err, err_cat, ms, ev

                        tasks = [_run_targeted(rid) for rid in missing_retailers]
                        gathered = await asyncio.gather(*tasks, return_exceptions=True)
                        api_calls_made += len(missing_retailers)

                        for idx, outcome in enumerate(gathered):
                            rid = missing_retailers[idx]
                            retailer_modes[rid] = (
                                "targeted" if broad_err else "broad+targeted"
                            )
                            if isinstance(outcome, Exception):
                                retailer_errors[rid] = f"Retailer search failed: {type(outcome).__name__}"
                                retailer_err_cats[rid] = ERROR_SERVICE
                                continue
                            _, items, err, err_cat, ms, ev = outcome
                            events.append(ev.to_dict())
                            retailer_durations[rid] = ms if broad_err else (broad_ms + ms)
                            if err:
                                if not by_retailer[rid]:
                                    retailer_errors[rid] = err
                                    retailer_err_cats[rid] = err_cat
                            else:
                                _ingest_items(items, {rid})

            statuses: List[RetailerSearchStatus] = []
            for rid in requested_retailers:
                count = len(by_retailer[rid])
                err = retailer_errors[rid]
                err_cat = retailer_err_cats[rid]
                if count > 0:
                    status_str = "success"
                elif err:
                    status_str = "timeout" if err_cat == ERROR_TIMEOUT else "error"
                else:
                    status_str = "empty"

                statuses.append(
                    RetailerSearchStatus(
                        retailer_id=rid,
                        retailer_name=RETAILER_REGISTRY[rid]["name"],
                        status=status_str,
                        product_count=count,
                        error=err if count == 0 else None,
                        error_category=err_cat if count == 0 else ERROR_NONE,
                        duration_ms=retailer_durations[rid],
                        query_mode=retailer_modes[rid],
                    )
                )

            merged_candidates = _interleave_by_retailer(by_retailer, requested_retailers, limit)
            all_failed = bool(statuses) and all(
                s.status in ("error", "timeout", "unconfigured") for s in statuses
            )
            global_error = statuses[0].error if (all_failed and statuses) else None
            global_err_cat = (
                statuses[0].error_category
                if (all_failed and statuses and statuses[0].error_category)
                else ERROR_NONE
            )

            result = ProviderSearchResult(
                candidates=merged_candidates,
                retailer_statuses=statuses,
                cache_hit=False,
                api_calls_made=api_calls_made,
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error=global_error,
                error_category=global_err_cat,
                provider_events=events,
            )

            if not all_failed and self._cache_ttl > 0:
                self._cache.set(cache_key, result, ttl_seconds=self._cache_ttl)
            return result

        return await self._inflight.run(cache_key, _execute)

    def search_products(
        self,
        filter_params: ShoppingFilter,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> List[ProductCandidate]:
        """Synchronous wrapper around asearch_with_metadata()."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                res = pool.submit(
                    asyncio.run,
                    self.asearch_with_metadata(filter_params, context_hints),
                ).result()
                return res.candidates

        res = asyncio.run(self.asearch_with_metadata(filter_params, context_hints))
        return res.candidates
