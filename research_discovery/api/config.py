"""
config.py
─────────
API-layer settings read from environment variables (research_discovery/.env).

Only transport/limit settings live here. Research parameters (weights,
thresholds, top-k values) stay inside the existing services.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _list_env(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Same limits the Streamlit uploader enforced.
    min_papers: int = 5
    max_papers: int = 10
    # Same bounds as the Streamlit year number_input.
    min_year: int = 1950
    max_year: int = 2030
    # Default shown when no year can be detected (Streamlit used 2024).
    default_year: int = 2024
    # Matches run_pipeline(top_candidates=3) as called by app.py.
    top_candidates: int = 3
    max_file_mb: int = field(default_factory=lambda: _int_env("PAPERGRAPH_MAX_FILE_MB", 50))
    upload_ttl_minutes: int = field(default_factory=lambda: _int_env("PAPERGRAPH_UPLOAD_TTL_MINUTES", 120))
    cors_origins: list[str] = field(
        default_factory=lambda: _list_env(
            "PAPERGRAPH_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        )
    )

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
