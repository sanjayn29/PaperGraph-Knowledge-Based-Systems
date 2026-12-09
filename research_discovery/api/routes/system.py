"""Health, configuration and component status."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api import views
from api.dependencies import get_state
from api.schemas import HealthResponse, JsonObject
from api.state import AppState

router = APIRouter(tags=["system"])

API_VERSION = "1.0.0"


@router.get("/health", response_model=HealthResponse)
def health() -> dict:
    return {"status": "ok", "version": API_VERSION}


@router.get("/config", response_model=JsonObject)
def config(state: AppState = Depends(get_state)) -> dict:
    """Component availability, upload limits, feedback options, assistant presets."""
    return views.config_payload(state.settings)
