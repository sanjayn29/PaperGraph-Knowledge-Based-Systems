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
    # Per-file upload limits.
    min_papers: int = 5
    max_papers: int = 10
    # Accepted publication-year range.
    min_year: int = 1950
    max_year: int = 2030
    # Legacy default year (unused when the year is unknown).
    default_year: int = 2024
    # Matches run_pipeline(top_candidates=3) as called by app.py.
    top_candidates: int = 3
    max_file_mb: int = field(default_factory=lambda: _int_env("PAPERGRAPH_MAX_FILE_MB", 50))
    upload_ttl_minutes: int = field(default_factory=lambda: _int_env("PAPERGRAPH_UPLOAD_TTL_MINUTES", 120))
    # PDFs with more pages are rejected at upload; text extraction itself is
    # further bounded by PAPERGRAPH_MAX_PDF_PAGES / PAPERGRAPH_PDF_TIMEOUT_SECONDS.
    max_pdf_pages_hard: int = field(default_factory=lambda: _int_env("PAPERGRAPH_MAX_PDF_PAGES_HARD", 300))
    # Queued + running analyses allowed at once (one worker; the rest wait).
    max_queued_jobs: int = field(default_factory=lambda: _int_env("PAPERGRAPH_MAX_QUEUED_JOBS", 3))
    # Optional shared secret. When set, every /api request except /api/health
    # must send "Authorization: Bearer <token>" (SEC-01). Empty = no auth, which
    # is only appropriate when the server is bound to localhost.
    api_token: str = field(default_factory=lambda: os.getenv("PAPERGRAPH_API_TOKEN", "").strip())
    # Request-body ceiling (bytes) checked before the body is read.
    max_request_mb: int = field(default_factory=lambda: _int_env("PAPERGRAPH_MAX_REQUEST_MB", 520))
    # Simple per-client limit on state-changing requests (POST/PATCH/DELETE).
    rate_limit_per_minute: int = field(default_factory=lambda: _int_env("PAPERGRAPH_RATE_LIMIT_PER_MINUTE", 120))
    # 0 = keep history forever (default). >0 = delete analyses older than N days at startup.
    history_retention_days: int = field(default_factory=lambda: _int_env("PAPERGRAPH_HISTORY_RETENTION_DAYS", 0))
    warm_up_models: bool = field(default_factory=lambda: os.getenv("PAPERGRAPH_WARM_UP", "1") != "0")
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
