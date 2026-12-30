"""
Environment Configuration Loader for Shopping Services.
Safely loads variables from the repository root .env file without overriding
already-exported process environment variables and without logging secrets.
"""

from __future__ import annotations

import os
from pathlib import Path

_ENV_LOADED = False


def get_project_root() -> Path:
    """Return the repository root directory (parent of backend/)."""
    return Path(__file__).resolve().parents[2]


def load_project_env(force: bool = False) -> bool:
    """
    Load environment variables from the root .env file into os.environ
    using setdefault (existing process env vars always take precedence).
    Returns True if a .env file was found and processed.
    """
    global _ENV_LOADED
    if _ENV_LOADED and not force:
        return True

    env_path = get_project_root() / ".env"
    if not env_path.is_file():
        return False

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        _ENV_LOADED = True
        return True
    except ImportError:
        pass

    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                os.environ.setdefault(key, value)
        _ENV_LOADED = True
        return True
    except OSError:
        return False


def get_cache_ttl_seconds(default: int = 900) -> int:
    """Return configured shopping cache TTL in seconds."""
    load_project_env()
    raw = os.environ.get("SHOPPING_CACHE_TTL_SECONDS", "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(0, val)
    except ValueError:
        return default
