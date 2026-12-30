"""
Hybrid Multi-Provider Shopping Router (Option B Architecture).

Routing policy:
1. All Retailers (or multi-retailer subset including amazon_in):
   - SerpApi Google Shopping runs primary broad multi-retailer search + selective
     targeted fill for non-Amazon retailers (skipping redundant Amazon targeted fan-out).
   - OpenWeb Ninja Real-Time Amazon Data runs concurrently for dedicated Amazon India
     listings with verified ASINs and direct amazon.in/dp/<ASIN> URLs.
   - Combined results are canonically merged & deduplicated (ASIN + URL + title),
     budget-verified, and balanced across requested retailers.
   - If Amazon Data fails, any usable SerpApi Amazon India listings are retained and
     the rest of the All Retailers search succeeds normally.
2. Amazon-only search (retailers == ["amazon_in"]):
   - OpenWeb Ninja Real-Time Amazon Data is the primary provider (0 SerpApi calls).
   - SerpApi is invoked ONLY as a fallback if Amazon Data is unconfigured or fails.
3. Non-Amazon retailer-specific search ("amazon_in" not in retailers):
   - Uses SerpApi ONLY (0 Amazon Data calls).
4. Conditional SerpApi Failover:
   - OpenWeb Ninja Real-Time Product Search v2 is triggered ONLY when SerpApi returns
     a genuine upstream provider failure (HTTP 429, 5xx, timeout, network, or service
     error). Never runs in parallel with or after a healthy SerpApi search.
5. OpenWeb Ninja Real-Time Web Search is intentionally NOT integrated.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..deduplication import merge_and_deduplicate_products
from ..models import (
    ProductCandidate,
    ProviderSearchResult,
    RetailerSearchStatus,
    ShoppingFilter,
)
from ..retailers import (
    RETAILER_REGISTRY,
    normalize_retailer_list,
    parse_shopping_query,
)
from ..telemetry import (
    ERROR_NONE,
    ERROR_TIMEOUT,
    ERROR_UNCONFIGURED,
    FALLBACK_ELIGIBLE_ERRORS,
)
from ..url_utils import URL_TYPE_DIRECT_PRODUCT, URL_TYPE_PRIORITY
from .base import BaseProductSearchProvider
from .openwebninja_amazon_provider import OpenWebNinjaAmazonProvider
from .openwebninja_product_provider import OpenWebNinjaProductSearchProvider
from .serpapi_provider import SerpApiShoppingProvider

logger = logging.getLogger("ai_fashion_stylist.shopping.hybrid_router")


def _is_genuine_provider_failure(res: ProviderSearchResult) -> bool:
    """
    Determine whether a provider result represents a genuine upstream failure
    eligible for conditional failover (429, 5xx, timeout, network, service error).
    Returns False when the provider succeeded (even with 0 matching products).
    """
    if res.error_category in FALLBACK_ELIGIBLE_ERRORS:
        return True
    if res.candidates:
        return False
    if res.retailer_statuses:
        all_errored = all(
            s.status in ("error", "timeout") for s in res.retailer_statuses
        )
        has_eligible = any(
            s.error_category in FALLBACK_ELIGIBLE_ERRORS for s in res.retailer_statuses
        )
        if all_errored and has_eligible:
            return True
    return False


def _enforce_post_merge_budget(
    candidates: List[ProductCandidate],
    min_price: Optional[float],
    max_price: Optional[float],
) -> List[ProductCandidate]:
    """Ensure every merged canonical product still obeys INR min_price / max_price."""
    if min_price is None and max_price is None:
        return candidates
    filtered: List[ProductCandidate] = []
    for cand in candidates:
        if cand.price is None:
            continue
        if min_price is not None and cand.price < min_price:
            continue
        if max_price is not None and cand.price > max_price:
            continue
        filtered.append(cand)
    return filtered


def _balance_candidates(
    candidates: List[ProductCandidate],
    requested_retailers: Sequence[str],
    limit: int,
) -> List[ProductCandidate]:
    """
    Interleave merged candidates across requested retailers so a high-volume
    provider (e.g. Amazon Data returning 24+ items) cannot crowd out other retailers.
    Within each retailer, direct product pages are ordered ahead of intermediate links.
    """
    allowed = set(requested_retailers)
    buckets: Dict[str, List[ProductCandidate]] = {rid: [] for rid in requested_retailers}
    for cand in candidates:
        if cand.retailer_id in allowed:
            buckets[cand.retailer_id].append(cand)

    # Prefer direct product pages first within each retailer while preserving relevance order
    for rid in requested_retailers:
        buckets[rid].sort(
            key=lambda p: (
                0 if p.url_type == URL_TYPE_DIRECT_PRODUCT else 1,
                -URL_TYPE_PRIORITY.get(p.url_type, 0),
            )
        )

    balanced: List[ProductCandidate] = []
    idx = 0
    while len(balanced) < limit:
        added_any = False
        for rid in requested_retailers:
            items = buckets.get(rid) or []
            if idx < len(items):
                balanced.append(items[idx])
                added_any = True
                if len(balanced) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return balanced


class HybridShoppingRouter(BaseProductSearchProvider):
    """
    Option B multi-provider shopping orchestrator:
    - SerpApi Google Shopping (primary broad & non-Amazon multi-retailer)
    - OpenWeb Ninja Real-Time Amazon Data (dedicated Amazon India direct provider)
    - OpenWeb Ninja Real-Time Product Search v2 (conditional SerpApi failure fallback)
    """

    def __init__(
        self,
        serpapi_provider: Optional[SerpApiShoppingProvider] = None,
        amazon_provider: Optional[OpenWebNinjaAmazonProvider] = None,
        product_fallback_provider: Optional[OpenWebNinjaProductSearchProvider] = None,
    ):
        self._serpapi = serpapi_provider or SerpApiShoppingProvider()
        self._amazon = amazon_provider or OpenWebNinjaAmazonProvider()
        self._product_fallback = product_fallback_provider or OpenWebNinjaProductSearchProvider()

    @property
    def provider_id(self) -> str:
        return "hybrid_multi_provider"

    @property
    def provider_name(self) -> str:
        return "Live Multi-Retailer Search (Google Shopping India + Amazon India)"

    @property
    def is_live(self) -> bool:
        return True

    @property
    def is_configured(self) -> bool:
        return bool(
            self._serpapi.is_configured
            or self._amazon.is_configured
            or self._product_fallback.is_configured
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
        parsed = parse_shopping_query(
            raw_query=filter_params.query,
            explicit_min_price=filter_params.min_price,
            explicit_max_price=filter_params.max_price,
            explicit_color=filter_params.color,
            explicit_category=filter_params.category,
        )
        eff_min = parsed["min_price"]
        eff_max = parsed["max_price"]
        limit = max(1, min(int(filter_params.limit or 24), 60))

        # Unconfigured guard: never silently substitute offline catalog
        if not self.is_configured:
            statuses = [
                RetailerSearchStatus(
                    retailer_id=rid,
                    retailer_name=RETAILER_REGISTRY[rid]["name"],
                    status="unconfigured",
                    product_count=0,
                    error="Live search requires SERPAPI_API_KEY (and optionally OPENWEBNINJA_API_KEY) in root .env.",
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
                error="Live search requires SERPAPI_API_KEY (and optionally OPENWEBNINJA_API_KEY) in root .env.",
                error_category=ERROR_UNCONFIGURED,
            )

        # Route B: Amazon-only search -> Dedicated OpenWeb Ninja Amazon Data primary (0 SerpApi calls)
        if requested_retailers == ["amazon_in"]:
            return await self._route_amazon_only(filter_params, eff_min, eff_max, limit)

        # Route C: Non-Amazon retailer-specific search -> SerpApi ONLY (0 Amazon Data calls)
        if "amazon_in" not in requested_retailers:
            return await self._route_non_amazon(
                filter_params, requested_retailers, eff_min, eff_max, limit
            )

        # Route A: All Retailers or multi-retailer subset including amazon_in
        return await self._route_all_retailers(
            filter_params, requested_retailers, eff_min, eff_max, limit
        )

    async def _route_amazon_only(
        self,
        filter_params: ShoppingFilter,
        eff_min: Optional[float],
        eff_max: Optional[float],
        limit: int,
    ) -> ProviderSearchResult:
        events: List[Dict[str, Any]] = []
        api_calls = 0
        fallback_activated = False
        fallback_provider_id: Optional[str] = None
        cache_hits: List[bool] = []

        amz_res: Optional[ProviderSearchResult] = None
        if self._amazon.is_configured:
            amz_res = await self._amazon.asearch_with_metadata(filter_params)
            api_calls += amz_res.api_calls_made
            events.extend(amz_res.provider_events)
            cache_hits.append(amz_res.cache_hit)

            amz_failed = bool(amz_res.error) or (
                amz_res.error_category not in (None, ERROR_NONE)
            )
            if not amz_failed:
                merged, dedupe_stats = merge_and_deduplicate_products(amz_res.candidates)
                merged = _enforce_post_merge_budget(merged, eff_min, eff_max)
                final = merged[:limit]
                statuses = list(amz_res.retailer_statuses)
                if statuses:
                    statuses[0].product_count = len(final)
                    statuses[0].status = "success" if final else "empty"
                return ProviderSearchResult(
                    candidates=final,
                    retailer_statuses=statuses,
                    cache_hit=amz_res.cache_hit,
                    api_calls_made=api_calls,
                    provider_id=self.provider_id,
                    provider_name=self.provider_name,
                    error=None,
                    error_category=ERROR_NONE,
                    fallback_activated=False,
                    fallback_provider_id=None,
                    provider_events=events,
                    dedupe_stats=dedupe_stats,
                )

        # Amazon Data unconfigured or failed -> fallback to SerpApi (if configured)
        if self._serpapi.is_configured:
            if amz_res is not None:
                fallback_activated = True
                fallback_provider_id = self._serpapi.provider_id
            serp_res = await self._serpapi.asearch_with_metadata(filter_params)
            api_calls += serp_res.api_calls_made
            events.extend(serp_res.provider_events)
            cache_hits.append(serp_res.cache_hit)

            if _is_genuine_provider_failure(serp_res) and self._product_fallback.is_configured:
                fb_res = await self._product_fallback.asearch_with_metadata(
                    filter_params, context_hints={"is_failover": True}
                )
                api_calls += fb_res.api_calls_made
                events.extend(fb_res.provider_events)
                cache_hits.append(fb_res.cache_hit)
                fallback_activated = True
                fallback_provider_id = self._product_fallback.provider_id
                active_res = fb_res
            else:
                active_res = serp_res

            merged, dedupe_stats = merge_and_deduplicate_products(active_res.candidates)
            merged = _enforce_post_merge_budget(merged, eff_min, eff_max)
            final = merged[:limit]
            statuses = list(active_res.retailer_statuses)
            if statuses and final:
                statuses[0].product_count = len(final)
                statuses[0].status = "success"
                statuses[0].error = None
                statuses[0].error_category = ERROR_NONE

            return ProviderSearchResult(
                candidates=final,
                retailer_statuses=statuses,
                cache_hit=bool(cache_hits) and all(cache_hits) and api_calls == 0,
                api_calls_made=api_calls,
                provider_id=self.provider_id,
                provider_name=self.provider_name,
                error=active_res.error if not final else None,
                error_category=active_res.error_category if not final else ERROR_NONE,
                fallback_activated=fallback_activated,
                fallback_provider_id=fallback_provider_id,
                provider_events=events,
                dedupe_stats=dedupe_stats,
            )

        # Only Amazon was configured and it failed -> return honest failure
        assert amz_res is not None
        return ProviderSearchResult(
            candidates=[],
            retailer_statuses=amz_res.retailer_statuses,
            cache_hit=False,
            api_calls_made=api_calls,
            provider_id=self.provider_id,
            provider_name=self.provider_name,
            error=amz_res.error,
            error_category=amz_res.error_category,
            fallback_activated=False,
            fallback_provider_id=None,
            provider_events=events,
            dedupe_stats={"input_count": 0, "output_count": 0, "merged_duplicates": 0},
        )

    async def _route_non_amazon(
        self,
        filter_params: ShoppingFilter,
        requested_retailers: List[str],
        eff_min: Optional[float],
        eff_max: Optional[float],
        limit: int,
    ) -> ProviderSearchResult:
        events: List[Dict[str, Any]] = []
        api_calls = 0
        fallback_activated = False
        fallback_provider_id: Optional[str] = None

        if not self._serpapi.is_configured:
            statuses = [
                RetailerSearchStatus(
                    retailer_id=rid,
                    retailer_name=RETAILER_REGISTRY[rid]["name"],
                    status="unconfigured",
                    product_count=0,
                    error="SERPAPI_API_KEY is required for non-Amazon Indian retailers.",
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
                error="SERPAPI_API_KEY is required for non-Amazon Indian retailers.",
                error_category=ERROR_UNCONFIGURED,
            )

        serp_res = await self._serpapi.asearch_with_metadata(filter_params)
        api_calls += serp_res.api_calls_made
        events.extend(serp_res.provider_events)

        active_res = serp_res
        if _is_genuine_provider_failure(serp_res) and self._product_fallback.is_configured:
            logger.info(
                "SerpApi failed with category=%s; activating OpenWeb Ninja Product Search v2 failover.",
                serp_res.error_category,
            )
            fb_res = await self._product_fallback.asearch_with_metadata(
                filter_params, context_hints={"is_failover": True}
            )
            api_calls += fb_res.api_calls_made
            events.extend(fb_res.provider_events)
            fallback_activated = True
            fallback_provider_id = self._product_fallback.provider_id
            active_res = fb_res

        merged, dedupe_stats = merge_and_deduplicate_products(active_res.candidates)
        merged = _enforce_post_merge_budget(merged, eff_min, eff_max)
        final = _balance_candidates(merged, requested_retailers, limit)

        # Sync final counts onto retailer statuses
        counts: Dict[str, int] = {rid: 0 for rid in requested_retailers}
        for p in final:
            if p.retailer_id in counts:
                counts[p.retailer_id] += 1

        statuses: List[RetailerSearchStatus] = []
        status_by_id = {s.retailer_id: s for s in active_res.retailer_statuses}
        for rid in requested_retailers:
            st = status_by_id.get(rid)
            cnt = counts[rid]
            if st is not None:
                statuses.append(
                    RetailerSearchStatus(
                        retailer_id=rid,
                        retailer_name=st.retailer_name,
                        status="success" if cnt > 0 else st.status,
                        product_count=cnt,
                        error=None if cnt > 0 else st.error,
                        error_category=ERROR_NONE if cnt > 0 else st.error_category,
                        duration_ms=st.duration_ms,
                        query_mode=st.query_mode,
                    )
                )
            else:
                statuses.append(
                    RetailerSearchStatus(
                        retailer_id=rid,
                        retailer_name=RETAILER_REGISTRY[rid]["name"],
                        status="success" if cnt > 0 else "empty",
                        product_count=cnt,
                        query_mode="failover" if fallback_activated else "broad",
                    )
                )

        all_failed = bool(statuses) and all(
            s.status in ("error", "timeout", "unconfigured") for s in statuses
        )
        return ProviderSearchResult(
            candidates=final,
            retailer_statuses=statuses,
            cache_hit=(not fallback_activated) and active_res.cache_hit and api_calls == 0,
            api_calls_made=api_calls,
            provider_id=self.provider_id,
            provider_name=self.provider_name,
            error=active_res.error if all_failed else None,
            error_category=active_res.error_category if all_failed else ERROR_NONE,
            fallback_activated=fallback_activated,
            fallback_provider_id=fallback_provider_id,
            provider_events=events,
            dedupe_stats=dedupe_stats,
        )

    async def _route_all_retailers(
        self,
        filter_params: ShoppingFilter,
        requested_retailers: List[str],
        eff_min: Optional[float],
        eff_max: Optional[float],
        limit: int,
    ) -> ProviderSearchResult:
        events: List[Dict[str, Any]] = []
        api_calls = 0
        fallback_activated = False
        fallback_provider_id: Optional[str] = None
        cache_hits: List[bool] = []

        # Build dedicated Amazon India filter (only when Amazon Data is configured)
        amazon_filter = ShoppingFilter(
            query=filter_params.query,
            category=filter_params.category,
            retailer_id="amazon_in",
            retailers=["amazon_in"],
            color=filter_params.color,
            min_price=filter_params.min_price,
            max_price=filter_params.max_price,
            limit=max(12, limit),
        )

        # Run SerpApi (skipping targeted amazon_in fan-out when Amazon Data is configured)
        # concurrently with OpenWeb Ninja Amazon Data
        serp_hints: Dict[str, Any] = {
            "skip_targeted_retailers": {"amazon_in"} if self._amazon.is_configured else set()
        }

        tasks: List[Tuple[str, Any]] = []
        if self._serpapi.is_configured:
            tasks.append(("serpapi", self._serpapi.asearch_with_metadata(filter_params, serp_hints)))
        if self._amazon.is_configured:
            tasks.append(("amazon", self._amazon.asearch_with_metadata(amazon_filter)))

        gathered = await asyncio.gather(*(t[1] for t in tasks), return_exceptions=True)

        serp_res: Optional[ProviderSearchResult] = None
        amz_res: Optional[ProviderSearchResult] = None

        for idx, (label, _) in enumerate(tasks):
            outcome = gathered[idx]
            if isinstance(outcome, Exception):
                logger.warning("Hybrid router task %s raised %s", label, type(outcome).__name__)
                continue
            if label == "serpapi":
                serp_res = outcome
            elif label == "amazon":
                amz_res = outcome

        if serp_res is not None:
            api_calls += serp_res.api_calls_made
            events.extend(serp_res.provider_events)
            cache_hits.append(serp_res.cache_hit)

        if amz_res is not None:
            api_calls += amz_res.api_calls_made
            events.extend(amz_res.provider_events)
            cache_hits.append(amz_res.cache_hit)

        # Conditional failover ONLY if SerpApi suffered a genuine provider failure
        multi_res = serp_res
        if (
            serp_res is not None
            and _is_genuine_provider_failure(serp_res)
            and self._product_fallback.is_configured
        ):
            logger.info(
                "SerpApi multi-retailer failed (category=%s); activating Product Search v2 failover.",
                serp_res.error_category,
            )
            fb_res = await self._product_fallback.asearch_with_metadata(
                filter_params, context_hints={"is_failover": True}
            )
            api_calls += fb_res.api_calls_made
            events.extend(fb_res.provider_events)
            cache_hits.append(fb_res.cache_hit)
            fallback_activated = True
            fallback_provider_id = self._product_fallback.provider_id
            multi_res = fb_res

        # Combine candidates (Amazon Data first for direct URL richness, then SerpApi/failover)
        combined_raw: List[ProductCandidate] = []
        if amz_res is not None and amz_res.candidates:
            combined_raw.extend(amz_res.candidates)
        if multi_res is not None and multi_res.candidates:
            combined_raw.extend(multi_res.candidates)

        merged, dedupe_stats = merge_and_deduplicate_products(combined_raw)
        merged = _enforce_post_merge_budget(merged, eff_min, eff_max)
        final = _balance_candidates(merged, requested_retailers, limit)

        # Count final items per retailer
        final_counts: Dict[str, int] = {rid: 0 for rid in requested_retailers}
        for p in final:
            if p.retailer_id in final_counts:
                final_counts[p.retailer_id] += 1

        multi_status_map = (
            {s.retailer_id: s for s in multi_res.retailer_statuses}
            if multi_res is not None
            else {}
        )
        amz_status = amz_res.retailer_statuses[0] if (amz_res and amz_res.retailer_statuses) else None

        statuses: List[RetailerSearchStatus] = []
        for rid in requested_retailers:
            cnt = final_counts[rid]
            if rid == "amazon_in":
                serp_amz_st = multi_status_map.get("amazon_in")
                if cnt > 0:
                    has_amz_direct = bool(amz_res and amz_res.candidates)
                    has_serp_amz = bool(
                        multi_res and any(c.retailer_id == "amazon_in" for c in multi_res.candidates)
                    )
                    if has_amz_direct and has_serp_amz:
                        q_mode = "amazon_direct+broad"
                    elif has_amz_direct:
                        q_mode = "amazon_direct"
                    else:
                        q_mode = serp_amz_st.query_mode if serp_amz_st else "broad"
                    statuses.append(
                        RetailerSearchStatus(
                            retailer_id="amazon_in",
                            retailer_name=RETAILER_REGISTRY["amazon_in"]["name"],
                            status="success",
                            product_count=cnt,
                            error=None,
                            error_category=ERROR_NONE,
                            duration_ms=(
                                amz_status.duration_ms
                                if (amz_status and amz_status.duration_ms is not None)
                                else (serp_amz_st.duration_ms if serp_amz_st else None)
                            ),
                            query_mode=q_mode,
                        )
                    )
                else:
                    # 0 Amazon results: report genuine error if Amazon Data failed and SerpApi had none
                    if amz_status and amz_status.status in ("error", "timeout", "unconfigured"):
                        statuses.append(
                            RetailerSearchStatus(
                                retailer_id="amazon_in",
                                retailer_name=RETAILER_REGISTRY["amazon_in"]["name"],
                                status=amz_status.status,
                                product_count=0,
                                error=amz_status.error,
                                error_category=amz_status.error_category,
                                duration_ms=amz_status.duration_ms,
                                query_mode="amazon_direct",
                            )
                        )
                    elif serp_amz_st is not None:
                        statuses.append(serp_amz_st)
                    else:
                        statuses.append(
                            RetailerSearchStatus(
                                retailer_id="amazon_in",
                                retailer_name=RETAILER_REGISTRY["amazon_in"]["name"],
                                status="empty",
                                product_count=0,
                                error_category=ERROR_NONE,
                                query_mode="amazon_direct",
                            )
                        )
            else:
                st = multi_status_map.get(rid)
                if st is not None:
                    statuses.append(
                        RetailerSearchStatus(
                            retailer_id=rid,
                            retailer_name=st.retailer_name,
                            status="success" if cnt > 0 else st.status,
                            product_count=cnt,
                            error=None if cnt > 0 else st.error,
                            error_category=ERROR_NONE if cnt > 0 else st.error_category,
                            duration_ms=st.duration_ms,
                            query_mode=st.query_mode,
                        )
                    )
                else:
                    statuses.append(
                        RetailerSearchStatus(
                            retailer_id=rid,
                            retailer_name=RETAILER_REGISTRY[rid]["name"],
                            status="unconfigured" if not self._serpapi.is_configured else "empty",
                            product_count=cnt,
                            error=(
                                "SERPAPI_API_KEY is not configured."
                                if not self._serpapi.is_configured
                                else None
                            ),
                            error_category=(
                                ERROR_UNCONFIGURED
                                if not self._serpapi.is_configured
                                else ERROR_NONE
                            ),
                            query_mode="broad",
                        )
                    )

        all_failed = bool(statuses) and all(
            s.status in ("error", "timeout", "unconfigured") for s in statuses
        )
        global_error = statuses[0].error if (all_failed and statuses) else None
        global_err_cat = (
            statuses[0].error_category
            if (all_failed and statuses and statuses[0].error_category)
            else ERROR_NONE
        )

        return ProviderSearchResult(
            candidates=final,
            retailer_statuses=statuses,
            cache_hit=bool(cache_hits) and all(cache_hits) and api_calls == 0,
            api_calls_made=api_calls,
            provider_id=self.provider_id,
            provider_name=self.provider_name,
            error=global_error,
            error_category=global_err_cat,
            fallback_activated=fallback_activated,
            fallback_provider_id=fallback_provider_id,
            provider_events=events,
            dedupe_stats=dedupe_stats,
        )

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
