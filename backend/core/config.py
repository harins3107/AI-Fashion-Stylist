"""
Centralized Configuration & Environment Management for AI Fashion Stylist.

Reads configuration from process environment and repository root `.env`.
Never logs, serializes, or exposes API keys or secrets.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.shopping.env import get_project_root, load_project_env

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5000",
    "http://127.0.0.1:5000",
]

_SECRET_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "SERPAPI_API_KEY",
    "OPENWEBNINJA_API_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "DATABASE_URL",
)

_KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(api[_-]?key|x-goog-api-key|authorization|token)\s*[:=]\s*[^\s,;\"']+", re.IGNORECASE),
    re.compile(r"([?&](?:key|api_key)=)[^&\s]+", re.IGNORECASE),
)


def load_env(force: bool = False) -> bool:
    """Load root `.env` safely without overriding process environment variables."""
    return load_project_env(force=force)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int(raw: str | None, default: int, min_val: int = 0) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, int(raw.strip()))
    except ValueError:
        return default


def _parse_float(raw: str | None, default: float, min_val: float = 0.1) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, float(raw.strip()))
    except ValueError:
        return default


def redact_secrets(text: str | None) -> str:
    """Scrub API keys, tokens, and configured secret values from strings before logging or returning."""
    if not text:
        return ""
    scrubbed = str(text)
    for key in _SECRET_ENV_KEYS:
        secret = os.environ.get(key, "").strip()
        if secret and len(secret) >= 6 and secret in scrubbed:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")
    for pattern in _KEY_PATTERNS:
        if pattern.groups >= 1 and "key|api_key" in pattern.pattern:
            scrubbed = pattern.sub(r"\1[REDACTED]", scrubbed)
        else:
            scrubbed = pattern.sub("[REDACTED]", scrubbed)
    return scrubbed


@dataclass(frozen=True)
class Settings:
    """Typed application settings loaded from environment variables."""

    # Server & CORS
    backend_host: str = "127.0.0.1"
    backend_port: int = 5000
    cors_origins: list[str] = field(default_factory=lambda: list(DEFAULT_CORS_ORIGINS))
    app_title: str = "AI Fashion Stylist API"
    app_version: str = "2.0.0"

    # AI Provider Routing
    ai_primary_provider: str = "gemini"
    ai_fallback_provider: str = "ollama"
    ai_fallback_enabled: bool = True
    ai_request_timeout: float = 30.0
    ai_max_retries: int = 1

    # Google Gemini Configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"

    # Local Ollama Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    ollama_chat_model: str = "qwen3.5:4b"
    ollama_vision_model: str = "qwen3.5:4b"
    ollama_backup_model: str | None = None
    ollama_num_ctx: int = 8192
    ollama_vlm_max_image_dim: int = 896
    ollama_timeout: float = 120.0

    # Supabase Configuration (supplied via environment / .env)
    supabase_url: str = ""
    supabase_publishable_key: str = ""

    # Paths
    project_root: Path = field(default_factory=get_project_root)

    @property
    def backend_root(self) -> Path:
        return self.project_root / "backend"

    @property
    def gemini_configured(self) -> bool:
        key = self.gemini_api_key.strip()
        if not key:
            return False
        placeholder_tokens = ("your-", "replace", "changeme", "placeholder", "example")
        if any(tok in key.lower() for tok in placeholder_tokens):
            return False
        return True

    def to_safe_dict(self) -> dict[str, Any]:
        """Return safe non-secret diagnostic configuration."""
        return {
            "app_title": self.app_title,
            "app_version": self.app_version,
            "ai_primary_provider": self.ai_primary_provider,
            "ai_fallback_provider": self.ai_fallback_provider,
            "ai_fallback_enabled": self.ai_fallback_enabled,
            "ai_request_timeout": self.ai_request_timeout,
            "ai_max_retries": self.ai_max_retries,
            "gemini_configured": self.gemini_configured,
            "gemini_model": self.gemini_model,
            "ollama_base_url": self.ollama_base_url,
            "ollama_chat_model": self.ollama_chat_model,
            "ollama_vision_model": self.ollama_vision_model,
            "ollama_backup_model": self.ollama_backup_model,
            "ollama_num_ctx": self.ollama_num_ctx,
            "cors_origins": list(self.cors_origins),
        }

    @classmethod
    def from_env(cls) -> "Settings":
        """Build a fresh Settings instance from current environment variables."""
        load_env()

        raw_cors = os.environ.get("CORS_ORIGINS", "").strip()
        if raw_cors:
            cors_origins = [o.strip() for o in raw_cors.split(",") if o.strip()]
        else:
            cors_origins = list(DEFAULT_CORS_ORIGINS)

        primary = os.environ.get("AI_PRIMARY_PROVIDER", "gemini").strip().lower() or "gemini"
        fallback = os.environ.get("AI_FALLBACK_PROVIDER", "ollama").strip().lower() or "ollama"
        fallback_enabled = _parse_bool(os.environ.get("AI_FALLBACK_ENABLED"), default=True)
        timeout = _parse_float(os.environ.get("AI_REQUEST_TIMEOUT"), default=30.0, min_val=1.0)
        max_retries = _parse_int(os.environ.get("AI_MAX_RETRIES"), default=1, min_val=0)

        gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"

        ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
        ollama_model_env = os.environ.get("OLLAMA_MODEL", "").strip()
        ollama_chat_model = (
            os.environ.get("OLLAMA_CHAT_MODEL", "").strip()
            or ollama_model_env
            or "qwen3.5:4b"
        )
        ollama_vision_model = (
            os.environ.get("OLLAMA_VISION_MODEL", "").strip()
            or ollama_model_env
            or ollama_chat_model
        )
        ollama_backup_model = os.environ.get("OLLAMA_BACKUP_MODEL", "").strip() or None
        ollama_num_ctx = _parse_int(os.environ.get("OLLAMA_NUM_CTX"), default=8192, min_val=1024)
        ollama_vlm_max_dim = _parse_int(os.environ.get("OLLAMA_VLM_MAX_IMAGE_DIM"), default=896, min_val=256)
        ollama_timeout = _parse_float(os.environ.get("OLLAMA_TIMEOUT"), default=max(timeout, 120.0), min_val=5.0)

        supabase_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        supabase_key = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()

        return cls(
            backend_host=os.environ.get("BACKEND_HOST", "127.0.0.1").strip() or "127.0.0.1",
            backend_port=_parse_int(os.environ.get("BACKEND_PORT"), default=5000, min_val=1),
            cors_origins=cors_origins,
            ai_primary_provider=primary,
            ai_fallback_provider=fallback,
            ai_fallback_enabled=fallback_enabled,
            ai_request_timeout=timeout,
            ai_max_retries=max_retries,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            ollama_base_url=ollama_base_url,
            ollama_model=ollama_model_env or ollama_chat_model,
            ollama_chat_model=ollama_chat_model,
            ollama_vision_model=ollama_vision_model,
            ollama_backup_model=ollama_backup_model,
            ollama_num_ctx=ollama_num_ctx,
            ollama_vlm_max_image_dim=ollama_vlm_max_dim,
            ollama_timeout=ollama_timeout,
            supabase_url=supabase_url,
            supabase_publishable_key=supabase_key,
        )


def get_settings() -> Settings:
    """Return current Settings resolved from environment variables."""
    return Settings.from_env()
