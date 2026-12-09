"""Saved analysis history (data/history/*.json)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api import views
from api.dependencies import get_record
from api.schemas import JsonObject

router = APIRouter(prefix="/history", tags=["history"])


@router.get("", response_model=JsonObject)
def list_history() -> dict:
    """All saved analyses (newest first) plus aggregate statistics."""
    return views.history_list()


@router.get("/{analysis_id}", response_model=JsonObject)
def history_item(record: dict = Depends(get_record)) -> dict:
    """Overview of a saved analysis; section data is under /api/analysis/{id}/…"""
    return views.overview(record)
