"""FastAPI dependencies: access to the shared application state."""

from __future__ import annotations

from fastapi import Request

from api.state import AppState


def get_state(request: Request) -> AppState:
    return request.app.state.papergraph


def get_record(analysis_id: str, request: Request) -> dict:
    """Resolve an analysis_id path parameter to its stored result."""
    return get_state(request).results.get(analysis_id)
