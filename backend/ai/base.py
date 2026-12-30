"""
Provider-Independent AI Abstractions for AI Fashion Stylist.

Defines:
- AIErrorCategory & AIProviderError
- AIRequest & AIResponse (consistent response contract across Gemini and Ollama)
- AIProvider abstract base class
- AIUsageTracker for local provider usage, fallback, and latency tracking
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from backend.core.config import redact_secrets


class AIErrorCategory(str, Enum):
    """Normalized AI error taxonomy for routing and failover decisions."""

    AUTH_ERROR = "auth_error"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    SERVER_ERROR = "server_error"
    UNAVAILABLE = "unavailable"
    USER_ERROR = "user_error"
    EMPTY_RESPONSE = "empty_response"
    UNKNOWN_ERROR = "unknown_error"


# Error categories that trigger automatic provider failover when fallback is enabled
FALLBACK_ELIGIBLE_CATEGORIES = frozenset(
    {
        AIErrorCategory.CONNECTION_ERROR,
        AIErrorCategory.TIMEOUT,
        AIErrorCategory.SERVER_ERROR,
        AIErrorCategory.RATE_LIMIT,
        AIErrorCategory.UNAVAILABLE,
    }
)

# Error categories that may be retried briefly on transient glitches (NEVER auth or user errors)
RETRYABLE_CATEGORIES = frozenset(
    {
        AIErrorCategory.SERVER_ERROR,
        AIErrorCategory.CONNECTION_ERROR,
    }
)


class AIProviderError(Exception):
    """Structured, secret-safe exception raised by an AIProvider implementation."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        category: AIErrorCategory,
        error_code: str,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(safe_msg)
        self.message = safe_msg
        self.provider = provider
        self.category = category
        self.error_code = error_code
        self.status_code = status_code
        self.retryable = (
            retryable if retryable is not None else category in RETRYABLE_CATEGORIES
        )

    @property
    def should_fallback(self) -> bool:
        return self.category in FALLBACK_ELIGIBLE_CATEGORIES


@dataclass
class AIRequest:
    """Normalized input payload accepted by all AIProvider implementations."""

    feature: str = "general"
    messages: list[dict[str, str]] = field(default_factory=list)
    prompt: str | None = None
    system_instruction: str | None = None
    response_mime_type: str | None = None
    response_schema: dict[str, Any] | None = None
    image_bytes: bytes | None = None
    image_mime_type: str = "image/jpeg"
    temperature: float = 0.65
    max_output_tokens: int = 800
    model_override: str | None = None
    timeout_seconds: float | None = None

    def normalized_messages(self) -> list[dict[str, str]]:
        """Return non-empty normalized conversation turns."""
        turns: list[dict[str, str]] = []
        for m in self.messages:
            role = (m.get("role") or m.get("sender") or "user").strip().lower()
            if role in ("assistant", "stylist", "model"):
                norm_role = "assistant"
            else:
                norm_role = "user"
            content = str(m.get("content") or "").strip()
            if content:
                turns.append({"role": norm_role, "content": content})
        if not turns and self.prompt and self.prompt.strip():
            turns.append({"role": "user", "content": self.prompt.strip()})
        return turns

    @property
    def expects_json(self) -> bool:
        return (
            self.response_mime_type == "application/json"
            or self.response_schema is not None
        )

    @property
    def has_image(self) -> bool:
        return bool(self.image_bytes)


@dataclass
class AIResponse:
    """Consistent AI response format across Gemini, Ollama, and error paths."""

    ok: bool
    content: str = ""
    provider: str = "none"
    model: str = ""
    fallback_used: bool = False
    fallback_reason: str | None = None
    primary_provider: str | None = None
    latency_ms: int = 0
    error: str | None = None
    error_code: str | None = None
    error_category: str | None = None
    parsed_json: dict[str, Any] | list[Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "content": self.content,
            "provider": self.provider,
            "model": self.model,
            "fallback_used": self.fallback_used,
            "latency_ms": self.latency_ms,
        }
        if self.fallback_reason:
            payload["fallback_reason"] = redact_secrets(self.fallback_reason)
        if self.primary_provider:
            payload["primary_provider"] = self.primary_provider
        if self.parsed_json is not None:
            payload["parsed_json"] = self.parsed_json
        if self.usage:
            payload["usage"] = dict(self.usage)
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        if self.error:
            payload["error"] = redact_secrets(self.error)
        if self.error_code:
            payload["error_code"] = self.error_code
        if self.error_category:
            payload["error_category"] = self.error_category
        return payload


class AIProvider(ABC):
    """Common interface implemented by GeminiProvider and OllamaProvider."""

    provider_name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if the provider has minimal configuration required to attempt calls."""

    @abstractmethod
    def supports_images(self) -> bool:
        """Return True if the configured model/provider supports image understanding."""

    @abstractmethod
    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        """Return the model identifier used for this request."""

    @abstractmethod
    def generate(self, request: AIRequest) -> AIResponse:
        """Execute a synchronous AI generation call and return AIResponse or raise AIProviderError."""

    @abstractmethod
    def check_status(self) -> dict[str, Any]:
        """Return safe readiness and capability diagnostics without exposing secrets."""

    def close(self) -> None:
        """Release any held client connections during application shutdown."""
        return None


class AIUsageTracker:
    """Thread-safe local tracker for AI provider usage, failover events, and latency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: dict[str, dict[str, Any]] = {}
        self._features: dict[str, int] = {}
        self._fallbacks_triggered: int = 0
        self._total_requests: int = 0
        self._last_event: dict[str, Any] | None = None

    def _ensure_provider(self, provider: str) -> dict[str, Any]:
        if provider not in self._stats:
            self._stats[provider] = {
                "requests": 0,
                "successes": 0,
                "failures": 0,
                "timeouts": 0,
                "rate_limits": 0,
                "auth_errors": 0,
                "total_latency_ms": 0,
                "last_latency_ms": None,
                "last_model": None,
                "last_error_code": None,
            }
        return self._stats[provider]

    def record_attempt(
        self,
        *,
        provider: str,
        model: str,
        feature: str,
        ok: bool,
        latency_ms: int,
        error_category: AIErrorCategory | None = None,
        error_code: str | None = None,
        fallback_used: bool = False,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._features[feature] = self._features.get(feature, 0) + 1
            if fallback_used:
                self._fallbacks_triggered += 1

            p = self._ensure_provider(provider)
            p["requests"] += 1
            p["total_latency_ms"] += max(0, int(latency_ms))
            p["last_latency_ms"] = max(0, int(latency_ms))
            if model:
                p["last_model"] = model

            if ok:
                p["successes"] += 1
            else:
                p["failures"] += 1
                p["last_error_code"] = error_code
                if error_category == AIErrorCategory.TIMEOUT:
                    p["timeouts"] += 1
                elif error_category == AIErrorCategory.RATE_LIMIT:
                    p["rate_limits"] += 1
                elif error_category == AIErrorCategory.AUTH_ERROR:
                    p["auth_errors"] += 1

            self._last_event = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "provider": provider,
                "model": model,
                "feature": feature,
                "ok": ok,
                "fallback_used": fallback_used,
                "latency_ms": max(0, int(latency_ms)),
                "error_code": error_code,
            }

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            providers_summary: dict[str, Any] = {}
            for name, p in self._stats.items():
                reqs = p["requests"]
                avg_ms = round(p["total_latency_ms"] / reqs, 1) if reqs > 0 else 0.0
                providers_summary[name] = {
                    "requests": reqs,
                    "successes": p["successes"],
                    "failures": p["failures"],
                    "timeouts": p["timeouts"],
                    "rate_limits": p["rate_limits"],
                    "auth_errors": p["auth_errors"],
                    "avg_latency_ms": avg_ms,
                    "last_latency_ms": p["last_latency_ms"],
                    "last_model": p["last_model"],
                    "last_error_code": p["last_error_code"],
                }
            return {
                "total_provider_calls": self._total_requests,
                "fallbacks_triggered": self._fallbacks_triggered,
                "by_feature": dict(self._features),
                "by_provider": providers_summary,
                "last_event": dict(self._last_event) if self._last_event else None,
            }

    def reset(self) -> None:
        with self._lock:
            self._stats.clear()
            self._features.clear()
            self._fallbacks_triggered = 0
            self._total_requests = 0
            self._last_event = None
