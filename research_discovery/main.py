"""
main.py — PaperGraph FastAPI backend
────────────────────────────────────
REST API that exposes the existing PaperGraph research services to the
React frontend.

Run (from research_discovery/):
    uvicorn main:app --reload --host 127.0.0.1 --port 8000

Interactive API docs: http://localhost:8000/docs

Security (audit SEC-01..10): the server is meant to run on localhost. If it is
exposed on a network, set PAPERGRAPH_API_TOKEN so every request must carry
"Authorization: Bearer <token>". Request bodies are size-limited, state-changing
requests are rate-limited per client, and every response carries X-Request-ID.
"""

from __future__ import annotations

import hmac
import logging
import re
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

# Load research_discovery/.env before any service reads GEMINI_API_KEY / GEMINI_MODEL.
load_dotenv(_PROJECT_ROOT / ".env")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from api.config import get_settings  # noqa: E402
from api.routes import analysis, history, papers, system  # noqa: E402
from api.state import ApiError, AppState  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("papergraph.api")


class _QuietJobPolling(logging.Filter):
    """Drop successful job-status polls from the access log (the UI polls every
    second during an analysis). Failed polls and every other request still log."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            method, path, status = args[1], str(args[2]), args[4]
            if method == "GET" and path.startswith("/api/analysis/jobs/") and status == 200:
                return False
        return True


logging.getLogger("uvicorn.access").addFilter(_QuietJobPolling())


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MUTATING = {"POST", "PATCH", "PUT", "DELETE"}


class _RateLimiter:
    """Sliding one-minute window per client for state-changing requests."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # bound memory
                self._hits = defaultdict(deque, {client: hits})
            return True


def _startup_tasks(settings) -> None:
    """Optional history retention and model warm-up (never blocks startup)."""
    if settings.history_retention_days > 0:
        from services.history_service import purge_expired_analyses

        removed = purge_expired_analyses(settings.history_retention_days)
        if removed:
            logger.info("History retention: removed %d analyses older than %d days.",
                        len(removed), settings.history_retention_days)
    if settings.warm_up_models:
        from services.embeddings import warm_up

        threading.Thread(target=warm_up, name="papergraph-warmup", daemon=True).start()


def create_app(state: AppState | None = None) -> FastAPI:
    settings = get_settings()
    limiter = _RateLimiter(settings.rate_limit_per_minute)
    max_request_bytes = settings.max_request_mb * 1024 * 1024

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.papergraph = state or AppState(settings)
        if not settings.api_token:
            logger.info("PAPERGRAPH_API_TOKEN not set — API is unauthenticated; bind to 127.0.0.1 only.")
        try:
            _startup_tasks(settings)
        except Exception as exc:  # pragma: no cover - never block startup
            logger.warning("Startup task failed: %s", exc)
        yield
        app.state.papergraph.shutdown()

    app = FastAPI(
        title="PaperGraph API",
        version=system.API_VERSION,
        description=(
            "REST interface to the PaperGraph research discovery pipeline "
            "(PDF ingestion → concepts → co-occurrence graph → SE-TGN → candidates → "
            "research gaps, cross-domain discovery, provenance → CREF/GIC → evaluation). "
            "Results are exploratory candidate directions, not validated scientific findings."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if _REQUEST_ID_RE.fullmatch(incoming) else uuid.uuid4().hex[:16]
        path = request.url.path

        def reject(status: int, detail: str) -> JSONResponse:
            logger.info("request %s rejected %d: %s %s", request_id, status, request.method, path)
            return JSONResponse(status_code=status, content={"detail": detail},
                                headers={"X-Request-ID": request_id})

        if request.method != "OPTIONS" and path.startswith("/api/"):
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > max_request_bytes:
                return reject(413, f"Request body exceeds {settings.max_request_mb} MB.")
            if settings.api_token and path != "/api/health":
                expected = f"Bearer {settings.api_token}"
                if not hmac.compare_digest(request.headers.get("authorization", ""), expected):
                    return reject(401, "Missing or invalid API token.")
            if request.method in _MUTATING:
                client = request.client.host if request.client else "unknown"
                if not limiter.allow(client):
                    return reject(429, "Too many requests. Please wait a minute and try again.")

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        messages = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []) if p != "body")
            messages.append(f"{loc}: {err.get('msg')}" if loc else err.get("msg", "Invalid request"))
        return JSONResponse(status_code=422, content={"detail": "; ".join(messages) or "Invalid request"})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        request_id = uuid.uuid4().hex[:16]
        logger.exception("Unhandled API error (error id %s) on %s %s", request_id,
                         request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error (error id {request_id}). Check the server logs."},
        )

    for router in (system.router, papers.router, analysis.router, history.router):
        app.include_router(router, prefix="/api")

    return app


app = create_app()
