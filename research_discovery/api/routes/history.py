"""Saved analysis history (data/history/*.json)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from api import views
from api.dependencies import get_record, get_state
from api.schemas import JsonObject
from api.state import AppState

router = APIRouter(prefix="/history", tags=["history"])


@router.get("", response_model=JsonObject)
def list_history() -> dict:
    """All saved analyses (newest first) plus aggregate statistics."""
    return views.history_list()


@router.get("/{analysis_id}", response_model=JsonObject)
def history_item(record: dict = Depends(get_record)) -> dict:
    """Overview of a saved analysis; section data is under /api/analysis/{id}/…"""
    return views.overview(record)


@router.delete("/{analysis_id}", status_code=204, response_class=Response)
def delete_history_item(analysis_id: str, state: AppState = Depends(get_state)) -> Response:
    """Delete one saved analysis (explicit user action; cannot be undone)."""
    views.history_delete(analysis_id)
    state.results.forget(analysis_id)
    return Response(status_code=204)
