"""
Ollama Local AI Provider Implementation.

Wraps and reuses the existing Ollama integration (`backend.ai.ollama_service`)
behind the provider-independent `AIProvider` interface.
Preserves local `qwen3.5:4b` compatibility, VLM image preprocessing, context sizing,
and independent offline operation without removing or altering the installed model.
"""

from __future__ import annotations

import json
import time
from typing import Any

from backend.ai.base import (
    AIErrorCategory,
    AIProvider,
    AIProviderError,
    AIRequest,
    AIResponse,
)
from backend.ai.ollama_service import (
    _clean_and_parse_garment_json,
    _make_http_request,
    _prepare_vlm_image,
)
from backend.core.config import Settings, get_settings


class OllamaProvider(AIProvider):
    """Local Ollama provider implementing text, chat, JSON, and VLM image understanding."""

    provider_name = "ollama"

    def __init__(self, settings: Settings | None = None) -> None:
        self._explicit_settings = settings

    @property
    def settings(self) -> Settings:
        return self._explicit_settings or get_settings()

    def is_configured(self) -> bool:
        s = self.settings
        return bool(s.ollama_base_url and (s.ollama_chat_model or s.ollama_model))

    def supports_images(self) -> bool:
        model = (self.settings.ollama_vision_model or "").lower()
        return any(
            family in model
            for family in ("qwen3.5", "qwen2.5vl", "qwen2-vl", "llava", "moondream", "minicpm-v", "gemma3", "vision")
        )

    def get_model_name(self, *, has_image: bool = False, override: str | None = None) -> str:
        if override and override.strip():
            return override.strip()
        s = self.settings
        if has_image:
            return s.ollama_vision_model or s.ollama_model
        return s.ollama_chat_model or s.ollama_model

    def check_status(self) -> dict[str, Any]:
        """Check local Ollama reachability, installed models, and vision capability."""
        s = self.settings
        base_url = s.ollama_base_url
        chat_model = s.ollama_chat_model
        vision_model = s.ollama_vision_model
        backup_model = s.ollama_backup_model

        status_code, data, err = _make_http_request(
            f"{base_url}/api/tags", method="GET", timeout=6
        )

        if err or status_code != 200 or not data:
            return {
                "provider": self.provider_name,
                "configured": self.is_configured(),
                "reachable": False,
                "base_url": base_url,
                "installed_models": [],
                "chat_model": chat_model,
                "chat_model_available": False,
                "vision_model": vision_model,
                "vision_model_available": False,
                "vision_supported": False,
                "backup_model": backup_model,
                "backup_model_available": False,
                "ready": False,
                "status_code": "OLLAMA_UNREACHABLE",
                "message": err or "Ollama service is unreachable.",
            }

        raw_models = data.get("models", [])
        installed_names: list[str] = [m.get("name", "") for m in raw_models]

        def has_model(target: str | None) -> bool:
            if not target:
                return False
            target_clean = target.lower()
            return any(
                m.lower() == target_clean
                or m.lower().startswith(f"{target_clean}:")
                or f"{m.lower()}:latest" == target_clean
                for m in installed_names
            )

        chat_avail = has_model(chat_model)
        vision_avail = has_model(vision_model)
        backup_avail = has_model(backup_model) if backup_model else False

        vision_supported = False
        for m in raw_models:
            if m.get("name", "").lower() == vision_model.lower():
                caps = m.get("capabilities", [])
                if "vision" in caps:
                    vision_supported = True
                    break

        if not vision_supported and vision_avail and self.supports_images():
            vision_supported = True

        if not chat_avail:
            code = "MODEL_NOT_FOUND"
            msg = f"Ollama is running, but configured model '{chat_model}' is not installed."
            ready = False
        else:
            code = "AI_SERVICE_READY"
            ready = True
            msg = (
                f"Ollama is running with {chat_model} ready "
                f"(Vision: {'Enabled' if vision_supported else 'Text-only'})."
            )

        return {
            "provider": self.provider_name,
            "configured": self.is_configured(),
            "reachable": True,
            "base_url": base_url,
            "installed_models": installed_names,
            "chat_model": chat_model,
            "chat_model_available": chat_avail,
            "vision_model": vision_model,
            "vision_model_available": vision_avail,
            "vision_supported": vision_supported,
            "backup_model": backup_model,
            "backup_model_available": backup_avail,
            "ready": ready,
            "status_code": code,
            "message": msg,
        }

    def _classify_http_error(self, status_code: int, err: str) -> AIProviderError:
        err_lower = (err or "").lower()
        if "timed out" in err_lower or "timeout" in err_lower:
            return AIProviderError(
                err or "Ollama request timed out.",
                provider=self.provider_name,
                category=AIErrorCategory.TIMEOUT,
                error_code="OLLAMA_TIMEOUT",
                status_code=status_code or None,
            )
        if status_code == 0 or "cannot connect" in err_lower or "connection refused" in err_lower:
            return AIProviderError(
                err or f"Cannot connect to Ollama at {self.settings.ollama_base_url}.",
                provider=self.provider_name,
                category=AIErrorCategory.CONNECTION_ERROR,
                error_code="OLLAMA_UNREACHABLE",
                status_code=None,
            )
        if status_code == 404 or "not found" in err_lower:
            return AIProviderError(
                err or "Configured Ollama model was not found.",
                provider=self.provider_name,
                category=AIErrorCategory.UNAVAILABLE,
                error_code="MODEL_NOT_FOUND",
                status_code=status_code or 404,
            )
        if status_code == 429:
            return AIProviderError(
                err or "Ollama rate limit exceeded.",
                provider=self.provider_name,
                category=AIErrorCategory.RATE_LIMIT,
                error_code="OLLAMA_RATE_LIMIT",
                status_code=429,
            )
        if status_code >= 500:
            return AIProviderError(
                err or f"Ollama server error (HTTP {status_code}).",
                provider=self.provider_name,
                category=AIErrorCategory.SERVER_ERROR,
                error_code="OLLAMA_SERVER_ERROR",
                status_code=status_code,
            )
        if any(term in err_lower for term in ("context size", "exceeds", "tokens", "num_ctx")):
            return AIProviderError(
                f"Image or prompt context limit exceeded in Ollama ({err}).",
                provider=self.provider_name,
                category=AIErrorCategory.USER_ERROR,
                error_code="CONTEXT_LENGTH_EXCEEDED",
                status_code=status_code or 400,
            )
        return AIProviderError(
            err or "Ollama generation failed.",
            provider=self.provider_name,
            category=AIErrorCategory.UNKNOWN_ERROR,
            error_code="LLM_REQUEST_FAILED",
            status_code=status_code or None,
        )

    def generate(self, request: AIRequest) -> AIResponse:
        t0 = time.perf_counter()
        s = self.settings
        target_model = self.get_model_name(
            has_image=request.has_image,
            override=request.model_override,
        )
        timeout_sec = int(max(5, request.timeout_seconds or s.ollama_timeout))

        turns = request.normalized_messages()
        if not turns:
            raise AIProviderError(
                "Prompt or messages must not be empty.",
                provider=self.provider_name,
                category=AIErrorCategory.USER_ERROR,
                error_code="AI_INVALID_REQUEST",
                status_code=400,
            )

        ollama_messages: list[dict[str, Any]] = []
        if request.system_instruction:
            ollama_messages.append({"role": "system", "content": request.system_instruction})

        image_meta: dict[str, Any] = {}
        img_b64: str | None = None
        if request.has_image and request.image_bytes is not None:
            img_b64, orig_dims, new_dims, prep_err = _prepare_vlm_image(
                request.image_bytes,
                max_dimension=s.ollama_vlm_max_image_dim,
                quality=85,
            )
            if prep_err or not img_b64:
                raise AIProviderError(
                    prep_err or "Could not process image for Ollama vision model.",
                    provider=self.provider_name,
                    category=AIErrorCategory.USER_ERROR,
                    error_code="INVALID_IMAGE_FORMAT",
                    status_code=400,
                )
            image_meta = {
                "original_dimensions": orig_dims,
                "processed_dimensions": new_dims,
            }

        for idx, turn in enumerate(turns):
            msg_obj: dict[str, Any] = {"role": turn["role"], "content": turn["content"]}
            if img_b64 is not None and idx == len(turns) - 1 and turn["role"] == "user":
                msg_obj["images"] = [img_b64]
            ollama_messages.append(msg_obj)

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": ollama_messages,
            "think": False,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
                "num_ctx": s.ollama_num_ctx,
            },
        }
        if request.expects_json:
            payload["format"] = "json"

        status_code, resp_data, err = _make_http_request(
            f"{s.ollama_base_url}/api/chat",
            method="POST",
            data=payload,
            timeout=timeout_sec,
        )

        # Safe one-shot downscaled retry for VLM context-size overflow (preserves existing behavior)
        if (
            err
            and request.has_image
            and request.image_bytes is not None
            and any(term in err.lower() for term in ("context size", "exceeds", "tokens", "num_ctx"))
        ):
            retry_b64, _, retry_dims, retry_err = _prepare_vlm_image(
                request.image_bytes,
                max_dimension=512,
                quality=80,
            )
            if retry_b64 and not retry_err:
                image_meta["processed_dimensions"] = retry_dims
                ollama_messages[-1]["images"] = [retry_b64]
                payload["messages"] = ollama_messages
                payload["options"]["num_predict"] = min(request.max_output_tokens, 250)
                status_code, resp_data, err = _make_http_request(
                    f"{s.ollama_base_url}/api/chat",
                    method="POST",
                    data=payload,
                    timeout=min(timeout_sec, 90),
                )

        # Optional local backup model fallback if configured in Ollama
        if err and s.ollama_backup_model and s.ollama_backup_model != target_model:
            backup_payload = dict(payload)
            backup_payload["model"] = s.ollama_backup_model
            b_status, b_data, b_err = _make_http_request(
                f"{s.ollama_base_url}/api/chat",
                method="POST",
                data=backup_payload,
                timeout=timeout_sec,
            )
            if not b_err and b_data:
                status_code, resp_data, err = b_status, b_data, None
                target_model = s.ollama_backup_model

        if err or not resp_data:
            raise self._classify_http_error(status_code, err or "Empty Ollama response")

        msg = resp_data.get("message", {}) if isinstance(resp_data, dict) else {}
        content = str(msg.get("content") or "").strip()
        if not content and msg.get("thinking"):
            content = str(msg["thinking"]).strip()

        if not content:
            raise AIProviderError(
                "Ollama returned an empty response. Please rephrase or try again.",
                provider=self.provider_name,
                category=AIErrorCategory.EMPTY_RESPONSE,
                error_code="EMPTY_RESPONSE",
            )

        parsed_json = None
        if request.expects_json:
            parsed, _ = _clean_and_parse_garment_json(content)
            if parsed is not None:
                parsed_json = parsed
            else:
                try:
                    parsed_json = json.loads(content)
                except Exception:
                    parsed_json = None

        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage: dict[str, Any] = {}
        if isinstance(resp_data, dict):
            if "prompt_eval_count" in resp_data:
                usage["input_tokens"] = resp_data["prompt_eval_count"]
            if "eval_count" in resp_data:
                usage["output_tokens"] = resp_data["eval_count"]

        metadata: dict[str, Any] = {}
        if image_meta:
            metadata["image_metadata"] = image_meta

        return AIResponse(
            ok=True,
            content=content,
            parsed_json=parsed_json,
            provider=self.provider_name,
            model=target_model,
            fallback_used=False,
            latency_ms=latency_ms,
            usage=usage,
            metadata=metadata,
        )
