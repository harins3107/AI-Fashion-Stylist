"""
Central AI Model Manager.

Provides provider-independent AI execution with:
- Configurable primary and fallback providers (default: Gemini -> Ollama)
- Automatic failover on connection errors, timeouts, rate limits, 5xx errors, and unavailability
- Clear error reporting for invalid API keys / authentication failures (no repeated retries)
- Strict non-fallback for normal user/prompt validation errors
- Local usage and latency tracking via AIUsageTracker
- Clean async execution wrapper for FastAPI endpoints
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from backend.ai.base import (
    AIErrorCategory,
    AIProvider,
    AIProviderError,
    AIRequest,
    AIResponse,
    AIUsageTracker,
)
from backend.ai.gemini_provider import GeminiProvider
from backend.ai.ollama_provider import OllamaProvider
from backend.core.config import Settings, get_settings, redact_secrets

logger = logging.getLogger("ai_fashion_stylist.ai.manager")


class AIModelManager:
    """Orchestrates primary/fallback routing, retries, failover, and telemetry across AI providers."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        providers: dict[str, AIProvider] | None = None,
        usage_tracker: AIUsageTracker | None = None,
    ) -> None:
        self._explicit_settings = settings
        self.usage_tracker = usage_tracker or AIUsageTracker()
        if providers is not None:
            self._providers = dict(providers)
        else:
            self._providers = {
                "gemini": GeminiProvider(settings=settings),
                "ollama": OllamaProvider(settings=settings),
            }

    @property
    def settings(self) -> Settings:
        return self._explicit_settings or get_settings()

    def get_provider(self, name: str | None) -> AIProvider | None:
        if not name:
            return None
        return self._providers.get(name.strip().lower())

    def _run_provider_with_policy(
        self,
        provider: AIProvider,
        request: AIRequest,
        *,
        max_retries: int,
    ) -> AIResponse:
        """
        Execute a provider call respecting retry policy:
        - NEVER retry auth errors, user errors, rate limits, or timeouts.
        - Retry only transient server/connection errors up to `max_retries`.
        """
        attempts = 0
        last_err: AIProviderError | None = None
        while attempts <= max_retries:
            attempts += 1
            t0 = time.perf_counter()
            try:
                resp = provider.generate(request)
                if resp.latency_ms <= 0:
                    resp.latency_ms = int((time.perf_counter() - t0) * 1000)
                return resp
            except AIProviderError as err:
                last_err = err
                if not err.retryable or attempts > max_retries:
                    raise
                logger.warning(
                    "Transient AI error on %s (%s), retry %d/%d",
                    provider.provider_name,
                    err.error_code,
                    attempts,
                    max_retries,
                )
            except Exception as exc:
                last_err = AIProviderError(
                    f"Unexpected error from {provider.provider_name}: {exc}",
                    provider=provider.provider_name,
                    category=AIErrorCategory.UNKNOWN_ERROR,
                    error_code="AI_UNEXPECTED_ERROR",
                )
                raise last_err from exc
        assert last_err is not None
        raise last_err

    def generate(self, request: AIRequest) -> AIResponse:
        """Route an AIRequest through primary provider with controlled failover to fallback."""
        t_start = time.perf_counter()
        s = self.settings
        primary_name = s.ai_primary_provider
        fallback_name = s.ai_fallback_provider
        fallback_enabled = s.ai_fallback_enabled
        max_retries = s.ai_max_retries

        # Input validation: never trigger provider failover for empty user input
        if not request.normalized_messages():
            return AIResponse(
                ok=False,
                provider=primary_name,
                primary_provider=primary_name,
                model="",
                fallback_used=False,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                error="Please provide a non-empty prompt or conversation message.",
                error_code="AI_INVALID_REQUEST",
                error_category=AIErrorCategory.USER_ERROR.value,
            )

        primary = self.get_provider(primary_name)
        fallback = (
            self.get_provider(fallback_name)
            if fallback_enabled and fallback_name and fallback_name != primary_name
            else None
        )

        primary_err: AIProviderError | None = None
        primary_model = primary.get_model_name(
            has_image=request.has_image, override=request.model_override
        ) if primary else ""

        if primary is None:
            primary_err = AIProviderError(
                f"Configured primary AI provider '{primary_name}' is not available.",
                provider=primary_name,
                category=AIErrorCategory.UNAVAILABLE,
                error_code="PROVIDER_NOT_FOUND",
            )
        elif not primary.is_configured():
            primary_err = AIProviderError(
                f"Primary AI provider '{primary_name}' is not configured.",
                provider=primary_name,
                category=AIErrorCategory.UNAVAILABLE,
                error_code="PROVIDER_UNCONFIGURED",
            )
        elif request.has_image and not primary.supports_images():
            primary_err = AIProviderError(
                f"Primary AI provider '{primary_name}' model '{primary_model}' does not support image input.",
                provider=primary_name,
                category=AIErrorCategory.UNAVAILABLE,
                error_code="VISION_UNSUPPORTED",
            )
        else:
            p_t0 = time.perf_counter()
            try:
                response = self._run_provider_with_policy(
                    primary,
                    request,
                    max_retries=max_retries,
                )
                response.primary_provider = primary_name
                response.fallback_used = False
                self.usage_tracker.record_attempt(
                    provider=primary.provider_name,
                    model=response.model,
                    feature=request.feature,
                    ok=True,
                    latency_ms=response.latency_ms,
                    fallback_used=False,
                )
                return response
            except AIProviderError as err:
                primary_err = err
                p_ms = int((time.perf_counter() - p_t0) * 1000)
                self.usage_tracker.record_attempt(
                    provider=primary.provider_name,
                    model=primary_model,
                    feature=request.feature,
                    ok=False,
                    latency_ms=p_ms,
                    error_category=err.category,
                    error_code=err.error_code,
                    fallback_used=False,
                )

        assert primary_err is not None

        # 1. Authentication / Invalid API key errors: report clearly, NEVER silently hide
        if primary_err.category == AIErrorCategory.AUTH_ERROR:
            return AIResponse(
                ok=False,
                provider=primary_name,
                primary_provider=primary_name,
                model=primary_model,
                fallback_used=False,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                error=redact_secrets(primary_err.message),
                error_code=primary_err.error_code or "AI_AUTH_ERROR",
                error_category=AIErrorCategory.AUTH_ERROR.value,
            )

        # 2. Normal user/prompt errors: never silently switch providers
        if primary_err.category == AIErrorCategory.USER_ERROR:
            return AIResponse(
                ok=False,
                provider=primary_name,
                primary_provider=primary_name,
                model=primary_model,
                fallback_used=False,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                error=redact_secrets(primary_err.message),
                error_code=primary_err.error_code or "AI_INVALID_REQUEST",
                error_category=AIErrorCategory.USER_ERROR.value,
            )

        # 3. Fallback disabled or error not eligible for fallback
        if not fallback_enabled or fallback is None or not primary_err.should_fallback:
            return AIResponse(
                ok=False,
                provider=primary_name,
                primary_provider=primary_name,
                model=primary_model,
                fallback_used=False,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                error=redact_secrets(primary_err.message),
                error_code=primary_err.error_code,
                error_category=primary_err.category.value,
                metadata={"fallback_enabled": fallback_enabled},
            )

        # 4. Activate fallback provider
        fallback_reason = (
            f"{primary_name} failed ({primary_err.error_code}): "
            f"{redact_secrets(primary_err.message)}"
        )
        logger.warning(
            "AI failover activated: %s -> %s (%s)",
            primary_name,
            fallback.provider_name,
            primary_err.error_code,
        )

        # Do not pass a Gemini-specific model override into Ollama (or vice-versa)
        fallback_request = AIRequest(
            feature=request.feature,
            messages=request.messages,
            prompt=request.prompt,
            system_instruction=request.system_instruction,
            response_mime_type=request.response_mime_type,
            response_schema=request.response_schema,
            image_bytes=request.image_bytes,
            image_mime_type=request.image_mime_type,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            model_override=None,
            timeout_seconds=request.timeout_seconds,
        )

        fb_model = fallback.get_model_name(has_image=request.has_image)
        fb_t0 = time.perf_counter()
        try:
            fb_response = self._run_provider_with_policy(
                fallback,
                fallback_request,
                max_retries=0,
            )
            fb_ms = int((time.perf_counter() - fb_t0) * 1000)
            fb_response.primary_provider = primary_name
            fb_response.fallback_used = True
            fb_response.fallback_reason = fallback_reason
            fb_response.latency_ms = int((time.perf_counter() - t_start) * 1000)
            self.usage_tracker.record_attempt(
                provider=fallback.provider_name,
                model=fb_response.model,
                feature=request.feature,
                ok=True,
                latency_ms=fb_ms,
                fallback_used=True,
            )
            return fb_response
        except AIProviderError as fb_err:
            fb_ms = int((time.perf_counter() - fb_t0) * 1000)
            self.usage_tracker.record_attempt(
                provider=fallback.provider_name,
                model=fb_model,
                feature=request.feature,
                ok=False,
                latency_ms=fb_ms,
                error_category=fb_err.category,
                error_code=fb_err.error_code,
                fallback_used=True,
            )
            return AIResponse(
                ok=False,
                provider=fallback.provider_name,
                primary_provider=primary_name,
                model=fb_model,
                fallback_used=True,
                fallback_reason=fallback_reason,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                error=(
                    f"AI service is currently unavailable. Primary provider ({primary_name}) "
                    f"failed and backup provider ({fallback.provider_name}) could not respond. "
                    "Please check your API configuration or ensure local Ollama is running."
                ),
                error_code="AI_ALL_PROVIDERS_FAILED",
                error_category=AIErrorCategory.UNAVAILABLE.value,
                metadata={
                    "primary_provider": primary_name,
                    "primary_error_code": primary_err.error_code,
                    "fallback_provider": fallback.provider_name,
                    "fallback_error_code": fb_err.error_code,
                },
            )

    async def agenerate(self, request: AIRequest) -> AIResponse:
        """Async wrapper for FastAPI endpoints so provider I/O never blocks the event loop."""
        return await asyncio.to_thread(self.generate, request)

    def get_status(self) -> dict[str, Any]:
        """
        Return unified AI provider status preserving backward-compatible keys
        expected by existing frontend `AiModelStatus.tsx` and legacy tests.
        """
        s = self.settings
        gemini = self.get_provider("gemini")
        ollama = self.get_provider("ollama")

        gemini_status = gemini.check_status() if gemini else {"ready": False, "configured": False}
        ollama_status = ollama.check_status() if ollama else {"ready": False, "reachable": False}

        primary_name = s.ai_primary_provider
        fallback_name = s.ai_fallback_provider
        primary_status = gemini_status if primary_name == "gemini" else ollama_status
        fallback_status = ollama_status if fallback_name == "ollama" else gemini_status

        if primary_status.get("ready"):
            active_provider = primary_name
            active_model = (
                gemini_status.get("model")
                if primary_name == "gemini"
                else ollama_status.get("chat_model")
            )
            vision_supported = bool(primary_status.get("vision_supported"))
            ready = True
            status_code = "AI_SERVICE_READY"
            message = primary_status.get("message") or f"{primary_name} AI provider ready."
        elif s.ai_fallback_enabled and fallback_status.get("ready"):
            active_provider = fallback_name
            active_model = (
                ollama_status.get("chat_model")
                if fallback_name == "ollama"
                else gemini_status.get("model")
            )
            vision_supported = bool(fallback_status.get("vision_supported"))
            ready = True
            status_code = "AI_FALLBACK_ACTIVE"
            message = (
                f"Primary provider ({primary_name}) unavailable; "
                f"backup provider ({fallback_name}: {active_model}) is ready."
            )
        else:
            active_provider = primary_name
            active_model = (
                gemini_status.get("model")
                if primary_name == "gemini"
                else ollama_status.get("chat_model")
            )
            vision_supported = False
            ready = False
            status_code = (
                primary_status.get("status_code")
                or ollama_status.get("status_code")
                or "AI_UNAVAILABLE"
            )
            message = (
                primary_status.get("message")
                or ollama_status.get("message")
                or "No AI provider is currently ready."
            )

        # Preserve top-level fields expected by frontend-v2 AiModelStatus.tsx
        return {
            "ok": True,
            "ready": ready,
            "reachable": ready or bool(ollama_status.get("reachable")),
            "status_code": status_code,
            "message": message,
            "active_provider": active_provider,
            "active_model": active_model,
            "primary_provider": primary_name,
            "fallback_provider": fallback_name,
            "fallback_enabled": s.ai_fallback_enabled,
            # Backward-compatible Ollama/UI fields
            "base_url": ollama_status.get("base_url", s.ollama_base_url),
            "installed_models": ollama_status.get("installed_models", []),
            "chat_model": active_model or s.ollama_chat_model,
            "chat_model_available": ready,
            "vision_model": (
                gemini_status.get("model")
                if active_provider == "gemini"
                else ollama_status.get("vision_model", s.ollama_vision_model)
            ),
            "vision_model_available": vision_supported,
            "vision_supported": vision_supported,
            "backup_model": ollama_status.get("chat_model", s.ollama_chat_model),
            "backup_model_available": bool(ollama_status.get("ready")),
            # Structured multi-provider breakdown
            "providers": {
                "gemini": gemini_status,
                "ollama": ollama_status,
            },
            "usage": self.usage_tracker.get_summary(),
        }

    def close(self) -> None:
        """Close underlying provider HTTP/SDK clients cleanly on app shutdown."""
        for provider in self._providers.values():
            try:
                provider.close()
            except Exception as exc:
                logger.debug("Error closing provider %s: %s", provider.provider_name, exc)


_DEFAULT_MANAGER: AIModelManager | None = None


def get_ai_manager() -> AIModelManager:
    """Return the process-wide shared AIModelManager instance."""
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = AIModelManager()
    return _DEFAULT_MANAGER


def reset_ai_manager() -> None:
    """Close and clear the shared AIModelManager (used in lifespan shutdown & tests)."""
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is not None:
        _DEFAULT_MANAGER.close()
        _DEFAULT_MANAGER = None
