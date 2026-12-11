"""Pydantic request/response schemas for the PaperGraph API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


# ── Uploads ──────────────────────────────────────────────────


class PaperPreview(BaseModel):
    model_config = ConfigDict(extra="allow")
    title: Optional[str] = None
    authors: list[str] = []
    abstract: Optional[str] = None
    parse_error: Optional[str] = None


class UploadedFileInfo(BaseModel):
    file_id: str
    filename: str
    size: int
    detected_year: Optional[int]
    year_source: str
    year_confidence: str = "none"
    year_edited: bool = False
    year: Optional[int]
    page_count: int = 0
    looks_like_research: bool = True
    research_signals: list[str] = []
    preview: PaperPreview


class UploadSessionResponse(BaseModel):
    session_id: str
    files: list[UploadedFileInfo]
    file_count: int
    total_size: int
    ready: bool
    job_id: Optional[str] = None
    rejected: list[dict[str, str]] = []


class MetadataUpdate(BaseModel):
    """Manual publication-year corrections: {file_id: year}."""

    years: dict[str, int] = Field(..., description="Map of file_id to corrected publication year")


# ── Analysis jobs ────────────────────────────────────────────


class StartAnalysisRequest(BaseModel):
    session_id: str = Field(..., min_length=32, max_length=32)


class JobStatus(BaseModel):
    job_id: str
    session_id: str
    status: Literal["queued", "running", "completed", "failed"]
    step: int
    total: int
    progress: int
    message: str
    analysis_id: Optional[str]
    saved_to_history: bool
    error: Optional[str]
    warnings: list[str]
    file_count: int
    created_at: str
    started_at: Optional[str]
    finished_at: Optional[str]
    created: Optional[bool] = None


# ── Feedback ─────────────────────────────────────────────────


class FeedbackRequest(BaseModel):
    candidate_id: str = Field(..., max_length=64)
    concept_a: str = Field(..., max_length=300)
    concept_b: str = Field(..., max_length=300)
    # The four options exposed by the original interface.
    feedback_type: Literal["interesting", "highly_relevant", "not_relevant", "saved"]


class FeedbackRemoveRequest(BaseModel):
    candidate_id: str = Field(..., max_length=64)
    concept_a: str = Field(..., max_length=300)
    concept_b: str = Field(..., max_length=300)


# ── Assistant ────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=20000)


class AssistantRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=200)


class AssistantResponse(BaseModel):
    reply: str
    source: str = "rule_based"  # gemini | rule_based | insufficient_evidence
    model: Optional[str] = None
    llm_used: bool = False
    llm_available: bool
    evidence_paper_ids: list[str] = Field(default_factory=list)


# Results are deeply nested, versioned history records; their sections are
# returned as validated JSON objects rather than fixed models so that older
# history files (which lack newer keys) remain loadable.
JsonObject = dict[str, Any]
