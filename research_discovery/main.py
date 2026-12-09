"""
main.py — PaperGraph FastAPI backend
────────────────────────────────────
REST API that exposes the existing PaperGraph research services to the
React frontend.

Run (from research_discovery/):
    uvicorn main:app --reload --port 8000

Interactive API docs: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import sys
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


def create_app(state: AppState | None = None) -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.papergraph = state or AppState(settings)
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
        allow_headers=["Content-Type"],
    )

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
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error")
        return JSONResponse(status_code=500, content={"detail": "Internal server error. Check the server logs."})

    for router in (system.router, papers.router, analysis.router, history.router):
        app.include_router(router, prefix="/api")

    return app


app = create_app()
