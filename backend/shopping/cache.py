"""
Thread-Safe In-Memory Query-Level TTL Cache for Shopping Search Results.
Reduces external API credit consumption and improves repeat query latency.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple


class ShoppingQueryCache:
    """Bounded LRU + TTL cache keyed by normalized search parameters."""

    def __init__(self, max_entries: int = 256, default_ttl_seconds: int = 900):
        self._max_entries = max(1, max_entries)
        self._default_ttl = max(0, default_ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[Tuple[Any, ...], Tuple[float, Any]] = OrderedDict()

    def get(self, key: Tuple[Any, ...]) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key: Tuple[Any, ...], value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = self._default_ttl if ttl_seconds is None else max(0, ttl_seconds)
        if ttl <= 0:
            return
        expires_at = time.monotonic() + ttl
        with self._lock:
            self._store[key] = (expires_at, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _) in self._store.items() if now >= exp]
            for k in expired:
                del self._store[k]
            return len(self._store)
