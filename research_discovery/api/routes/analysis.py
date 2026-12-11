"""Analysis execution, progress and per-section results."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response

from api import views
from api.dependencies import get_record, get_state
from api.schemas import (
    AssistantRequest,
    AssistantResponse,
    FeedbackRemoveRequest,
    FeedbackRequest,
    JobStatus,
    JsonObject,
    StartAnalysisRequest,
)
from api.state import AppState

router = APIRouter(prefix="/analysis", tags=["analysis"])


# ── Execution ────────────────────────────────────────────────


@router.post("/start", response_model=JobStatus, status_code=202)
def start_analysis(body: StartAnalysisRequest, response: Response, state: AppState = Depends(get_state)) -> dict:
    """
    Queue the full pipeline for an upload session. Repeated requests for the
    same session return the existing job instead of starting a second run.
    """
    session = state.uploads.get(body.session_id)
    job, created = state.jobs.start(session)
    if not created:
        response.status_code = 200
    return {**job.public(), "created": created}


@router.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str, state: AppState = Depends(get_state)) -> dict:
    """Real pipeline progress (step, total, message) and the resulting analysis_id."""
    return state.jobs.get(job_id).public()


# ── Results ──────────────────────────────────────────────────


@router.get("/{analysis_id}/results", response_model=JsonObject)
def full_results(record: dict = Depends(get_record)) -> dict:
    """The complete stored result record (large — prefer the section endpoints)."""
    return record


@router.get("/{analysis_id}/overview", response_model=JsonObject)
def overview(record: dict = Depends(get_record)) -> dict:
    return views.overview(record)


@router.get("/{analysis_id}/insights", response_model=JsonObject)
def insights(record: dict = Depends(get_record)) -> dict:
    """CREF scores and GIC insight for the top candidate."""
    return views.insights(record)


@router.get("/{analysis_id}/predictions", response_model=JsonObject)
def predictions(record: dict = Depends(get_record)) -> dict:
    """Original ranking of candidate connections."""
    return views.candidates_view(record)


@router.get("/{analysis_id}/personalized-ranking", response_model=JsonObject)
def personalized_ranking(record: dict = Depends(get_record), state: AppState = Depends(get_state)) -> dict:
    """Human-in-the-loop re-ranking with the current feedback profile."""
    return views.personalized_view(record, state)


@router.post("/{analysis_id}/feedback", response_model=JsonObject)
def feedback(body: FeedbackRequest, record: dict = Depends(get_record), state: AppState = Depends(get_state)) -> dict:
    """Record feedback (no model retraining) and return the updated personalized ranking."""
    return views.record_feedback(record, state, body)


@router.post("/{analysis_id}/feedback/remove", response_model=JsonObject)
def feedback_remove(
    body: FeedbackRemoveRequest, record: dict = Depends(get_record), state: AppState = Depends(get_state),
) -> dict:
    """Undo the feedback recorded for one candidate pair."""
    return views.remove_feedback(record, state, body)


@router.get("/{analysis_id}/research-gaps", response_model=JsonObject)
def research_gaps(record: dict = Depends(get_record)) -> dict:
    return views.research_gaps_view(record)


@router.get("/{analysis_id}/cross-domain", response_model=JsonObject)
def cross_domain(record: dict = Depends(get_record)) -> dict:
    return views.cross_domain_view(record)


@router.get("/{analysis_id}/provenance", response_model=JsonObject)
def provenance(record: dict = Depends(get_record)) -> dict:
    return views.provenance_view(record)


@router.get("/{analysis_id}/graph", response_model=JsonObject)
def graph(
    record: dict = Depends(get_record),
    max_nodes: int = Query(60, ge=5, le=1000),
    min_weight: int = Query(1, ge=1, le=100),
    focus: Optional[str] = Query(None, max_length=300),
) -> dict:
    """Concept co-occurrence graph (NetworkX) as nodes and links."""
    return views.graph_view(record, max_nodes=max_nodes, min_weight=min_weight, focus=focus)


@router.get("/{analysis_id}/temporal", response_model=JsonObject)
def temporal(record: dict = Depends(get_record)) -> dict:
    return views.temporal_view(record)


@router.get("/{analysis_id}/evaluation", response_model=JsonObject)
def evaluation(record: dict = Depends(get_record)) -> dict:
    """Chronological-split baseline comparison computed during the analysis run."""
    return views.evaluation_view(record)


@router.get("/{analysis_id}/papers", response_model=JsonObject)
def papers(record: dict = Depends(get_record)) -> dict:
    return views.papers_view(record)


@router.get("/{analysis_id}/concepts", response_model=JsonObject)
def concepts(record: dict = Depends(get_record)) -> dict:
    return {
        "concept_count": record.get("concept_count", 0),
        "concept_domains": record.get("concept_domains", {}) or {},
        "papers": [
            {"paper_id": p.get("paper_id"), "title": p.get("title"), "concepts": p.get("concepts", [])}
            for p in record.get("papers", []) or []
        ],
    }


@router.get("/{analysis_id}/technical", response_model=JsonObject)
def technical(record: dict = Depends(get_record)) -> dict:
    return views.technical_view(record)


@router.post("/{analysis_id}/assistant", response_model=AssistantResponse)
def assistant(body: AssistantRequest, record: dict = Depends(get_record)) -> dict:
    """Corpus-grounded research assistant (Gemini when configured, rule-based fallback otherwise)."""
    history = [m.model_dump() for m in body.history]
    return views.assistant_reply(record, body.query, history)
