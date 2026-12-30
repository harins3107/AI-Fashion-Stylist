"""
Authentication utilities for validating Supabase JWT access tokens on the server side.
"""

from __future__ import annotations

from typing import Any

from backend.ai.ollama_service import validate_supabase_token as _validate_token


def validate_supabase_token(auth_header: str | None) -> dict[str, Any] | None:
    """Validate a Bearer JWT token against Supabase Auth. Never trusts client user IDs."""
    return _validate_token(auth_header)
