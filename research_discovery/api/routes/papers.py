"""PDF upload sessions and publication-year correction."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from api.dependencies import get_state
from api.schemas import MetadataUpdate, UploadSessionResponse
from api.state import ApiError, AppState

router = APIRouter(prefix="/papers", tags=["papers"])


async def _ingest(state: AppState, session, files: list[UploadFile]) -> list[dict]:
    rejected: list[dict] = []
    for upload in files:
        try:
            data = await upload.read(state.settings.max_file_bytes + 1)
            await run_in_threadpool(state.uploads.add_file, session, upload.filename, data)
        except ApiError as exc:
            rejected.append({"filename": upload.filename or "", "reason": exc.message})
        finally:
            await upload.close()
    return rejected


@router.post("/upload", response_model=UploadSessionResponse, status_code=201)
async def upload_papers(
    files: list[UploadFile] = File(..., description="One or more research PDFs"),
    session_id: Optional[str] = Form(None, description="Add to an existing upload session"),
    state: AppState = Depends(get_state),
) -> dict:
    """
    Upload PDFs (multipart). Creates a new upload session, or adds to
    ``session_id`` when given. Invalid files are reported in ``rejected``.
    """
    session = state.uploads.get(session_id) if session_id else state.uploads.create_session()
    rejected = await _ingest(state, session, files)
    if not session.files and rejected and not session_id:
        state.uploads.delete_session(session.session_id)
        raise ApiError(400, "; ".join(r["reason"] for r in rejected))
    return {**state.uploads.public(session), "rejected": rejected}


@router.get("/{session_id}", response_model=UploadSessionResponse)
def get_session(session_id: str, state: AppState = Depends(get_state)) -> dict:
    return state.uploads.public(state.uploads.get(session_id))


@router.patch("/{session_id}/metadata", response_model=UploadSessionResponse)
def update_metadata(session_id: str, body: MetadataUpdate, state: AppState = Depends(get_state)) -> dict:
    """Manual publication-year correction used for SE-TGN temporal ordering."""
    session = state.uploads.get(session_id)
    state.uploads.set_years(session, body.years)
    return state.uploads.public(session)


@router.delete("/{session_id}/files/{file_id}", response_model=UploadSessionResponse)
def remove_file(session_id: str, file_id: str, state: AppState = Depends(get_state)) -> dict:
    session = state.uploads.get(session_id)
    state.uploads.remove_file(session, file_id)
    return state.uploads.public(session)


@router.delete("/{session_id}", status_code=204, response_class=Response)
def discard_session(session_id: str, state: AppState = Depends(get_state)) -> Response:
    session = state.uploads.get(session_id)
    if session.running:
        raise ApiError(409, "This upload is being analyzed and cannot be discarded yet.")
    state.uploads.delete_session(session_id)
    return Response(status_code=204)
