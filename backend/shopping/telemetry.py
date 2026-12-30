"""
Provider Usage Tracking, Error Categorization, Rate-Limit Spacing,
and Concurrent In-Flight Request Deduplication.

Security note: Never logs API keys, authorization headers, or secrets.
Distinguishes local estimated request counts from confirmed provider dashboard credits.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple, TypeVar

logger = logging.getLogger("ai_fashion_stylist.shopping.telemetry")

T = TypeVar("T")

ERROR_NONE = "none"
ERROR_AUTH = "auth"
ERROR_RATE_LIMIT = "rate_limit"
ERROR_TIMEOUT = "timeout"
ERROR_SERVER = "server_error"
ERROR_NETWORK = "network"
ERROR_INVALID_RESPONSE = "invalid_response"
ERROR_UNCONFIGURED = "unconfigured"
ERROR_SERVICE = "service_error"

# Error categories that represent genuine upstream provider failures eligible for fallback
FALLBACK_ELIGIBLE_ERRORS = frozenset(
    {
        ERROR_RATE_LIMIT,
        ERROR_TIMEOUT,
        ERROR_SERVER,
        ERROR_NETWORK,
        ERROR_SERVICE,
        ERROR_INVALID_RESPONSE,
    }
)


def classify_http_error_category(status_code: int, error_msg: Optional[str] = None) -> str:
    """Map HTTP status code / error string to a standardized error category."""
    if status_code in (401, 403):
        return ERROR_AUTH
    if status_code == 429:
        return ERROR_RATE_LIMIT
    if status_code >= 500:
        return ERROR_SERVER
    if status_code >= 400:
        return ERROR_SERVICE
    if error_msg:
        low = error_msg.lower()
        if "timed out" in low or "timeout" in low:
            return ERROR_TIMEOUT
        if "rate limit" in low or "quota" in low or "429" in low:
            return ERROR_RATE_LIMIT
        if "auth" in low or "401" in low or "403" in low or "subscribed" in low:
            return ERROR_AUTH
        if "network" in low or "connect" in low:
            return ERROR_NETWORK
        if "json" in low or "invalid response" in low:
            return ERROR_INVALID_RESPONSE
        return ERROR_SERVICE
    return ERROR_NONE


@dataclass
class ProviderCallEvent:
    provider_id: str
    provider_name: str
    search_type: str  # "broad" | "targeted" | "amazon_direct" | "failover" | "catalog"
    http_status: Optional[int]
    duration_ms: int
    estimated_requests: int = 1
    cache_hit: bool = False
    fallback_activated: bool = False
    error_category: str = ERROR_NONE
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProviderUsageTracker:
    """
    Thread-safe rolling in-memory tracker for provider calls, cache hits,
    fallback activations, and local estimated request counts.
    """

    def __init__(self, max_events: int = 500):
        self._lock = threading.Lock()
        self._events: Deque[ProviderCallEvent] = deque(maxlen=max_events)
        self._totals: Dict[str, Dict[str, int]] = {}

    def record(self, event: ProviderCallEvent) -> None:
        with self._lock:
            self._events.append(event)
            bucket = self._totals.setdefault(
                event.provider_id,
                {
                    "estimated_requests": 0,
                    "cache_hits": 0,
                    "cache_misses": 0,
                    "fallback_activations": 0,
                    "errors": 0,
                },
            )
            bucket["estimated_requests"] += event.estimated_requests
            if event.cache_hit:
                bucket["cache_hits"] += 1
            else:
                bucket["cache_misses"] += 1
            if event.fallback_activated:
                bucket["fallback_activations"] += 1
            if event.error_category != ERROR_NONE:
                bucket["errors"] += 1

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "note": "Local estimated request counters only; refer to provider dashboards for confirmed credit consumption.",
                "by_provider": {pid: dict(stats) for pid, stats in self._totals.items()},
                "recent_event_count": len(self._events),
            }

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._totals.clear()


class AsyncMinIntervalLimiter:
    """
    Lightweight per-provider async rate limiter enforcing minimum spacing between
    outbound requests (e.g., 1.05s for OpenWeb Ninja free-plan 1 req/s ceiling).
    """

    def __init__(self, min_interval_seconds: float = 0.0):
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._last_ts: float = 0.0
        self._lock = threading.Lock()

    async def acquire(self) -> None:
        if self._min_interval <= 0.0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                wait = self._min_interval - (now - self._last_ts)
                if wait <= 0.0:
                    self._last_ts = now
                    return
            await asyncio.sleep(min(wait, self._min_interval))


class AsyncInFlightDeduplicator:
    """
    Coalesces identical concurrent async searches within the same event loop
    so simultaneous duplicate user requests only execute one upstream API call.
    """

    def __init__(self) -> None:
        self._in_flight: Dict[Tuple[Any, ...], asyncio.Future[Any]] = {}

    async def run(self, key: Tuple[Any, ...], factory: Callable[[], Awaitable[T]]) -> T:
        loop = asyncio.get_running_loop()
        existing = self._in_flight.get(key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)

        fut: asyncio.Future[Any] = loop.create_future()
        self._in_flight[key] = fut
        try:
            result = await factory()
            if not fut.done():
                fut.set_result(result)
            return result
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            if self._in_flight.get(key) is fut:
                del self._in_flight[key]


# Shared module-level tracker instance
_USAGE_TRACKER = ProviderUsageTracker()


def get_usage_tracker() -> ProviderUsageTracker:
    return _USAGE_TRACKER
