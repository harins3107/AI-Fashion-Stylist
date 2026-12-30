"""
Google Gemini AI Provider Implementation (Official `google-genai` SDK).

Uses the modern `google.genai` Interactions API (`client.interactions.create`) with:
- Shared thread-safe `genai.Client`
- Configurable `GEMINI_API_KEY`, `GEMINI_MODEL`, and request timeouts
- Multi-turn stateless conversation steps (`user_input` / `model_output`)
- Structured JSON output (`response_format`)
- Multimodal image understanding for supported Gemini models
- Invalid-key circuit breaker so an invalid API key is never repeatedly retried
- Strict secret redaction on all errors and diagnostics
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from typing import Any

from backend.ai.base import (
    AIErrorCategory,
    AIProvider,
    AIProviderError,
    AIRequest,
    AIResponse,
)
from backend.ai.ollama_service import _clean_and_parse_garment_json
from backend.core.config import Settings, get_settings, redact_secrets

# Models that explicitly do NOT accept image understanding inputs
_NON_VISION_MODEL_TOKENS = ("embedding", "-tts", "transcribe")


def _key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    raw_resp = getattr(exc, "raw_response", None)
    if raw_resp is not None:
        sc = getattr(raw_resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    return None


def _extract_error_message(exc: Exception) -> str:
    for attr in ("message", "body"):
        val = getattr(exc, attr, None)
        if isinstance(val, str) and val.strip():
            return redact_secrets(val.strip())
    data = getattr(exc, "data", None)
    if data is not None:
        err_obj = getattr(data, "error", None)
        if err_obj is not None:
            msg = getattr(err_obj, "message", None)
            if isinstance(msg, str) and msg.strip():
                return redact_secrets(msg.strip())
    return redact_secrets(str(exc) or exc.__class__.__name__)


class GeminiProvider(AIProvider):
    """Primary AI provider backed by Google's official `google-genai` Python SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self._explicit_settings = settings
        self._injected_client = client
        self._client: Any | None = None
        self._client_key_fp: str | None = None
        self._client_timeout_ms: int | None = None
        self._invalid_key_fp: str | None = None
        self._lock = threading.Lock()

    @property
    def settings(self) -> Settings:
        return self._explicit_settings or get_settings()

    def is_configured(self) -> bool:
        return self.settings.gemini_configured

    def supports_images(self) -> bool:
        model = (self.settings.gemini_model or "").lower()
        if not model:
            return False
        if any(tok in model for tok in _NON_VISION_MODEL_TOKENS):
            return False
        return "gemini" in model or "gemma-4" in model

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        if override and override.strip():
            return override.strip()
        return self.settings.gemini_model

    def reset_auth_state(self) -> None:
        """Clear any cached invalid-key circuit-breaker state (e.g. for tests)."""
        with self._lock:
            self._invalid_key_fp = None

    def _is_sdk_installed(self) -> bool:
        try:
            from google import genai  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_client(self, timeout_seconds: float) -> Any:
        if self._injected_client is not None:
            return self._injected_client

        s = self.settings
        api_key = s.gemini_api_key.strip()
        if not s.gemini_configured:
            raise AIProviderError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in the root .env file.",
                provider=self.provider_name,
                category=AIErrorCategory.UNAVAILABLE,
                error_code="GEMINI_UNCONFIGURED",
            )

        key_fp = _key_fingerprint(api_key)
        timeout_ms = max(1000, int(timeout_seconds * 1000))

        with self._lock:
            if self._invalid_key_fp == key_fp:
                raise AIProviderError(
                    "Gemini authentication failed earlier with the configured API key. "
                    "Update GEMINI_API_KEY in .env with a valid Google AI Studio key.",
                    provider=self.provider_name,
                    category=AIErrorCategory.AUTH_ERROR,
                    error_code="GEMINI_AUTH_ERROR",
                    status_code=401,
                    retryable=False,
                )

            if (
                self._client is not None
                and self._client_key_fp == key_fp
                and self._client_timeout_ms == timeout_ms
            ):
                return self._client

            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise AIProviderError(
                    "The official `google-genai` Python SDK is not installed.",
                    provider=self.provider_name,
                    category=AIErrorCategory.UNAVAILABLE,
                    error_code="GEMINI_SDK_MISSING",
                ) from exc

            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass

            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            self._client_key_fp = key_fp
            self._client_timeout_ms = timeout_ms
            return self._client

    def _mark_invalid_key(self) -> None:
        api_key = self.settings.gemini_api_key.strip()
        if api_key:
            with self._lock:
                self._invalid_key_fp = _key_fingerprint(api_key)

    def _classify_exception(self, exc: Exception) -> AIProviderError:
        if isinstance(exc, AIProviderError):
            return exc

        status_code = _extract_status_code(exc)
        raw_msg = _extract_error_message(exc)
        msg_lower = raw_msg.lower()
        exc_name = exc.__class__.__name__.lower()

        # 1. Authentication / invalid API key (NEVER retry, record circuit breaker)
        if status_code in (401, 403) or any(
            token in msg_lower
            for token in (
                "api_key_invalid",
                "api key not valid",
                "invalid api key",
                "unauthenticated",
                "permission_denied",
                "permission denied",
                "unauthorized",
            )
        ):
            self._mark_invalid_key()
            return AIProviderError(
                "Gemini API authentication failed. Please verify that GEMINI_API_KEY in .env is valid and authorized.",
                provider=self.provider_name,
                category=AIErrorCategory.AUTH_ERROR,
                error_code="GEMINI_AUTH_ERROR",
                status_code=status_code or 401,
                retryable=False,
            )

        # 2. Rate limits / quota exhaustion -> activate fallback
        if status_code == 429 or any(
            token in msg_lower
            for token in (
                "rate limit",
                "ratelimit",
                "quota",
                "resource_exhausted",
                "too many requests",
            )
        ):
            return AIProviderError(
                f"Gemini API rate limit or quota reached: {raw_msg}",
                provider=self.provider_name,
                category=AIErrorCategory.RATE_LIMIT,
                error_code="GEMINI_RATE_LIMIT",
                status_code=status_code or 429,
                retryable=False,
            )

        # 3. Timeouts -> activate fallback
        if (
            isinstance(exc, TimeoutError)
            or "timeout" in exc_name
            or status_code in (408, 504)
            or any(token in msg_lower for token in ("timed out", "timeout", "deadline_exceeded"))
        ):
            return AIProviderError(
                f"Gemini request timed out: {raw_msg}",
                provider=self.provider_name,
                category=AIErrorCategory.TIMEOUT,
                error_code="GEMINI_TIMEOUT",
                status_code=status_code or 504,
                retryable=False,
            )

        # 4. Connection / DNS / transport failures -> activate fallback
        if (
            isinstance(exc, (ConnectionError, OSError))
            or any(token in exc_name for token in ("connect", "network", "transport", "noresponse"))
            or any(
                token in msg_lower
                for token in (
                    "connection refused",
                    "connection error",
                    "getaddrinfo",
                    "name or service not known",
                    "failed to establish",
                    "network is unreachable",
                )
            )
        ):
            return AIProviderError(
                f"Could not connect to Gemini API: {raw_msg}",
                provider=self.provider_name,
                category=AIErrorCategory.CONNECTION_ERROR,
                error_code="GEMINI_CONNECTION_ERROR",
                status_code=status_code,
                retryable=True,
            )

        # 5. Server errors (5xx) -> activate fallback
        if (status_code is not None and status_code >= 500) or any(
            token in msg_lower for token in ("service unavailable", "internal error", "overloaded", "bad gateway")
        ):
            return AIProviderError(
                f"Gemini service encountered a temporary server error: {raw_msg}",
                provider=self.provider_name,
                category=AIErrorCategory.SERVER_ERROR,
                error_code="GEMINI_SERVER_ERROR",
                status_code=status_code or 503,
                retryable=True,
            )

        # 6. Model not found / unavailable -> activate fallback
        if status_code == 404 or "not found" in msg_lower:
            return AIProviderError(
                f"Configured Gemini model is unavailable: {raw_msg}",
                provider=self.provider_name,
                category=AIErrorCategory.UNAVAILABLE,
                error_code="GEMINI_MODEL_NOT_FOUND",
                status_code=404,
                retryable=False,
            )

        # 7. Normal user / prompt validation errors (400) -> do NOT silently switch providers
        if status_code == 400 or "invalid_argument" in msg_lower or "invalid argument" in msg_lower:
            return AIProviderError(
                f"Invalid request for Gemini: {raw_msg}",
                provider=self.provider_name,
                category=AIErrorCategory.USER_ERROR,
                error_code="GEMINI_INVALID_REQUEST",
                status_code=400,
                retryable=False,
            )

        return AIProviderError(
            f"Gemini generation error: {raw_msg}",
            provider=self.provider_name,
            category=AIErrorCategory.UNKNOWN_ERROR,
            error_code="GEMINI_REQUEST_FAILED",
            status_code=status_code,
            retryable=False,
        )

    def _build_interactions_input(self, request: AIRequest) -> Any:
        """Convert normalized AIRequest turns + optional image into Interactions API input."""
        turns = request.normalized_messages()
        if not turns:
            raise AIProviderError(
                "Prompt or messages must not be empty.",
                provider=self.provider_name,
                category=AIErrorCategory.USER_ERROR,
                error_code="AI_INVALID_REQUEST",
                status_code=400,
            )

        image_content: dict[str, Any] | None = None
        if request.has_image and request.image_bytes is not None:
            if not self.supports_images():
                raise AIProviderError(
                    f"Configured Gemini model '{self.settings.gemini_model}' does not support image input.",
                    provider=self.provider_name,
                    category=AIErrorCategory.UNAVAILABLE,
                    error_code="VISION_UNSUPPORTED",
                )
            b64_data = base64.b64encode(request.image_bytes).decode("ascii")
            image_content = {
                "type": "image",
                "data": b64_data,
                "mime_type": request.image_mime_type or "image/jpeg",
            }

        # Single-turn input: pass text string or [text, image] content list
        if len(turns) == 1 and turns[0]["role"] == "user":
            if image_content is not None:
                return [
                    {"type": "text", "text": turns[0]["content"]},
                    image_content,
                ]
            return turns[0]["content"]

        # Multi-turn stateless conversation using Interactions steps schema
        steps: list[dict[str, Any]] = []
        last_user_idx = max(
            (i for i, t in enumerate(turns) if t["role"] == "user"),
            default=len(turns) - 1,
        )
        for idx, turn in enumerate(turns):
            content_parts: list[dict[str, Any]] = [
                {"type": "text", "text": turn["content"]}
            ]
            if image_content is not None and idx == last_user_idx:
                content_parts.append(image_content)

            step_type = "model_output" if turn["role"] == "assistant" else "user_input"
            steps.append({"type": step_type, "content": content_parts})
        return steps

    def generate(self, request: AIRequest) -> AIResponse:
        t0 = time.perf_counter()
        s = self.settings
        timeout_seconds = float(request.timeout_seconds or s.ai_request_timeout)
        target_model = self.get_model_name(
            has_image=request.has_image,
            override=request.model_override,
        )

        client = self._get_client(timeout_seconds)
        input_payload = self._build_interactions_input(request)

        kwargs: dict[str, Any] = {
            "model": target_model,
            "input": input_payload,
            "store": False,
            "timeout": timeout_seconds,
            "generation_config": {
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
            },
        }
        if request.system_instruction:
            kwargs["system_instruction"] = request.system_instruction

        if request.expects_json:
            resp_fmt: dict[str, Any] = {
                "type": "text",
                "mime_type": "application/json",
            }
            if request.response_schema:
                resp_fmt["schema"] = request.response_schema
            kwargs["response_format"] = resp_fmt

        try:
            interaction = client.interactions.create(**kwargs)
        except Exception as exc:
            raise self._classify_exception(exc) from exc

        content = (getattr(interaction, "output_text", None) or "").strip()
        if not content:
            raise AIProviderError(
                "Gemini returned an empty response. Please rephrase or try again.",
                provider=self.provider_name,
                category=AIErrorCategory.EMPTY_RESPONSE,
                error_code="EMPTY_RESPONSE",
            )

        parsed_json = None
        if request.expects_json:
            try:
                parsed_json = json.loads(content)
            except Exception:
                parsed, _ = _clean_and_parse_garment_json(content)
                parsed_json = parsed

        usage: dict[str, Any] = {}
        raw_usage = getattr(interaction, "usage", None)
        if raw_usage is not None:
            for src_key, dst_key in (
                ("total_input_tokens", "input_tokens"),
                ("total_output_tokens", "output_tokens"),
                ("total_tokens", "total_tokens"),
            ):
                val = getattr(raw_usage, src_key, None)
                if isinstance(val, int):
                    usage[dst_key] = val

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return AIResponse(
            ok=True,
            content=content,
            parsed_json=parsed_json,
            provider=self.provider_name,
            model=target_model,
            fallback_used=False,
            latency_ms=latency_ms,
            usage=usage,
        )

    def check_status(self) -> dict[str, Any]:
        """Return safe non-secret readiness info without consuming API credits."""
        s = self.settings
        sdk_installed = self._is_sdk_installed()
        configured = self.is_configured()
        key_fp = _key_fingerprint(s.gemini_api_key.strip()) if configured else None
        auth_failed = bool(key_fp and self._invalid_key_fp == key_fp)
        vision_supported = self.supports_images()

        if not sdk_installed:
            status_code = "GEMINI_SDK_MISSING"
            ready = False
            message = "google-genai Python SDK is not installed."
        elif not configured:
            status_code = "GEMINI_UNCONFIGURED"
            ready = False
            message = "GEMINI_API_KEY is not configured in .env."
        elif auth_failed:
            status_code = "GEMINI_AUTH_ERROR"
            ready = False
            message = "Configured GEMINI_API_KEY was rejected by Google Gemini API."
        else:
            status_code = "AI_SERVICE_READY"
            ready = True
            message = (
                f"Google Gemini ({s.gemini_model}) is configured and ready "
                f"(Vision: {'Enabled' if vision_supported else 'Text-only'})."
            )

        return {
            "provider": self.provider_name,
            "sdk_installed": sdk_installed,
            "configured": configured,
            "auth_error": auth_failed,
            "model": s.gemini_model,
            "vision_supported": vision_supported,
            "timeout_seconds": s.ai_request_timeout,
            "ready": ready,
            "status_code": status_code,
            "message": message,
        }

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
                self._client_key_fp = None
                self._client_timeout_ms = None
