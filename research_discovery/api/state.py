"""
state.py
────────
Server-side replacements for Streamlit session state.

UploadStore  — per-upload-session PDF storage (st.file_uploader + year inputs)
JobManager   — background pipeline execution with real progress
               (st.progress / progress_callback), duplicate-run protection
ResultStore  — analysis results by analysis_id (st.session_state.analysis_result
               and the History "View" action), backed by data/history/

Each upload session and each analysis is addressed by its own ID, so concurrent
users/tabs never share files, progress, or results.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from api.config import Settings, get_settings
from api.serialization import to_jsonable

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SESSION_ID_RE = re.compile(r"^[a-f0-9]{32}$")


class ApiError(Exception):
    """An error with an HTTP status and a user-facing message."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def sanitize_filename(raw: str | None) -> str:
    """Keep only the base name, drop control characters, bound the length."""
    name = (raw or "").replace("\\", "/").split("/")[-1]
    name = _CONTROL_CHARS_RE.sub("", name).strip()
    if not name:
        name = "upload.pdf"
    if len(name) > 200:
        stem, dot, ext = name.rpartition(".")
        name = (stem[:190] + dot + ext) if dot else name[:200]
    return name


# ─────────────────────────────────────────────────────────────
# Uploads
# ─────────────────────────────────────────────────────────────


@dataclass
class UploadedPaper:
    file_id: str
    filename: str
    size: int
    path: Path
    detected_year: Optional[int]
    year_source: str
    year: int
    preview: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "size": self.size,
            "detected_year": self.detected_year,
            "year_source": self.year_source,
            "year": self.year,
            "preview": self.preview,
        }


@dataclass
class UploadSession:
    session_id: str
    directory: Path
    created_at: float = field(default_factory=time.time)
    files: "OrderedDict[str, UploadedPaper]" = field(default_factory=OrderedDict)
    job_id: Optional[str] = None
    consumed: bool = False
    running: bool = False  # True while the pipeline reads this session's files


class _PipelineFile:
    """
    Minimal stand-in for the Streamlit UploadedFile object that
    services.pdf_processor.process_pdfs() expects (``.name`` + ``.read()``).
    """

    def __init__(self, name: str, path: Path):
        self.name = name
        self._path = path

    def read(self) -> bytes:
        return self._path.read_bytes()


def _preview_pdf(data: bytes, filename: str) -> dict:
    """Metadata preview using the existing PDF processor (no full text kept)."""
    from services.pdf_processor import process_pdf

    paper = process_pdf(data, filename, 0)
    if "parse_error" in paper:
        return {"parse_error": paper["parse_error"]}
    abstract = paper.get("abstract", "") or ""
    return {
        "title": paper.get("title", ""),
        "authors": paper.get("authors", [])[:10],
        "abstract": abstract[:600] + ("…" if len(abstract) > 600 else ""),
    }


class UploadStore:
    def __init__(self, settings: Settings, root: Optional[Path] = None):
        self.settings = settings
        self.root = root or Path(tempfile.mkdtemp(prefix="papergraph_uploads_"))
        self.root.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, UploadSession] = {}
        self._lock = threading.RLock()

    # -- session lifecycle -------------------------------------------------
    def create_session(self) -> UploadSession:
        self.sweep()
        session_id = uuid.uuid4().hex
        directory = self.root / session_id
        directory.mkdir(parents=True, exist_ok=False)
        session = UploadSession(session_id=session_id, directory=directory)
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> UploadSession:
        if not _SESSION_ID_RE.fullmatch(session_id or ""):
            raise ApiError(404, "Upload session not found.")
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise ApiError(404, "Upload session not found or expired. Please upload the PDFs again.")
        return session

    def discard_files(self, session: UploadSession) -> None:
        shutil.rmtree(session.directory, ignore_errors=True)

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session:
            self.discard_files(session)

    def sweep(self) -> None:
        """Remove upload sessions older than the TTL (temporary file cleanup)."""
        cutoff = time.time() - self.settings.upload_ttl_minutes * 60
        with self._lock:
            expired = [
                sid for sid, s in self._sessions.items()
                if s.created_at < cutoff and not s.running
            ]
        for sid in expired:
            self.delete_session(sid)

    def shutdown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    # -- files -------------------------------------------------------------
    def add_file(self, session: UploadSession, raw_name: str | None, data: bytes) -> UploadedPaper:
        from services.pdf_processor import peek_pdf_year

        filename = sanitize_filename(raw_name)
        if not filename.lower().endswith(".pdf"):
            raise ApiError(400, f"'{filename}' is not a PDF file.")
        if not data:
            raise ApiError(400, f"'{filename}' is empty.")
        if len(data) > self.settings.max_file_bytes:
            raise ApiError(413, f"'{filename}' exceeds the {self.settings.max_file_mb} MB limit.")
        if not data.lstrip()[:5].startswith(b"%PDF-"):
            raise ApiError(400, f"'{filename}' does not look like a valid PDF document.")

        with self._lock:
            if session.consumed or session.running:
                raise ApiError(409, "This upload session is already being analyzed. Start a new upload.")
            if len(session.files) >= self.settings.max_papers:
                raise ApiError(400, f"At most {self.settings.max_papers} PDFs can be analyzed together.")
            if any(f.filename == filename for f in session.files.values()):
                # process_pdfs() keys manual years by filename, so names must be unique.
                raise ApiError(409, f"A file named '{filename}' is already in this upload.")

        file_id = uuid.uuid4().hex[:12]
        path = session.directory / f"{file_id}.pdf"
        path.write_bytes(data)

        detected_year, source = peek_pdf_year(data, filename)
        paper = UploadedPaper(
            file_id=file_id,
            filename=filename,
            size=len(data),
            path=path,
            detected_year=detected_year,
            year_source=source,
            year=int(detected_year) if detected_year else self.settings.default_year,
            preview=_preview_pdf(data, filename),
        )
        with self._lock:
            session.files[file_id] = paper
        return paper

    def remove_file(self, session: UploadSession, file_id: str) -> None:
        with self._lock:
            if session.consumed or session.running:
                raise ApiError(409, "Files cannot be removed after analysis has started.")
            paper = session.files.pop(file_id, None)
        if paper is None:
            raise ApiError(404, "File not found in this upload session.")
        paper.path.unlink(missing_ok=True)

    def set_years(self, session: UploadSession, years: dict[str, int]) -> None:
        with self._lock:
            if session.consumed or session.running:
                raise ApiError(409, "Metadata cannot be changed after analysis has started.")
            for file_id, year in years.items():
                paper = session.files.get(file_id)
                if paper is None:
                    raise ApiError(404, f"Unknown file id '{file_id}'.")
                if not (self.settings.min_year <= int(year) <= self.settings.max_year):
                    raise ApiError(
                        422,
                        f"Year must be between {self.settings.min_year} and {self.settings.max_year}.",
                    )
            for file_id, year in years.items():
                session.files[file_id].year = int(year)

    def public(self, session: UploadSession) -> dict:
        n = len(session.files)
        return {
            "session_id": session.session_id,
            "files": [f.public() for f in session.files.values()],
            "file_count": n,
            "total_size": sum(f.size for f in session.files.values()),
            "ready": self.settings.min_papers <= n <= self.settings.max_papers,
            "job_id": session.job_id,
        }


# ─────────────────────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────────────────────


class ResultStore:
    """
    Analysis results by ID. History files are the source of truth; a small
    LRU cache avoids re-reading/re-serializing on every request. Results that
    could not be persisted are kept in memory only (``analysis_unsaved_*``).
    """

    def __init__(self, capacity: int = 8):
        self.capacity = capacity
        self._cache: "OrderedDict[str, dict]" = OrderedDict()
        self._unsaved: dict[str, dict] = {}
        self._lock = threading.Lock()

    def put_unsaved(self, result: dict) -> str:
        analysis_id = f"analysis_unsaved_{uuid.uuid4().hex[:12]}"
        record = {k: v for k, v in result.items()}
        record["papers"] = [
            {k: v for k, v in p.items() if k != "full_text"} for p in result.get("papers", [])
        ]
        record["analysis_id"] = analysis_id
        with self._lock:
            self._unsaved[analysis_id] = to_jsonable(record)
        return analysis_id

    def get(self, analysis_id: str) -> dict:
        from services.history_service import _ANALYSIS_ID_RE, load_analysis

        if not _ANALYSIS_ID_RE.fullmatch(analysis_id or ""):
            raise ApiError(404, "Analysis not found.")
        with self._lock:
            if analysis_id in self._unsaved:
                return self._unsaved[analysis_id]
            cached = self._cache.get(analysis_id)
            if cached is not None:
                self._cache.move_to_end(analysis_id)
                return cached

        record = load_analysis(analysis_id)
        if not isinstance(record, dict):
            raise ApiError(404, f"Analysis '{analysis_id}' was not found in history.")
        record = to_jsonable(record)
        record.setdefault("analysis_id", analysis_id)
        with self._lock:
            self._cache[analysis_id] = record
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        return record


# ─────────────────────────────────────────────────────────────
# Jobs
# ─────────────────────────────────────────────────────────────


@dataclass
class Job:
    job_id: str
    session_id: str
    file_count: int
    status: str = "queued"  # queued | running | completed | failed
    step: int = 0
    total: int = 9
    message: str = "Queued — waiting for the analysis worker…"
    analysis_id: Optional[str] = None
    saved_to_history: bool = False
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

    def public(self) -> dict:
        progress = 100 if self.status == "completed" else int(self.step / self.total * 100) if self.total else 0
        return {
            "job_id": self.job_id,
            "session_id": self.session_id,
            "status": self.status,
            "step": self.step,
            "total": self.total,
            "progress": progress,
            "message": self.message,
            "analysis_id": self.analysis_id,
            "saved_to_history": self.saved_to_history,
            "error": self.error,
            "warnings": list(self.warnings),
            "file_count": self.file_count,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobManager:
    """
    Runs the pipeline in a single background worker. SE-TGN seeds the global
    torch/numpy/random generators, so analyses are executed one at a time to
    keep results reproducible; additional requests wait in the queue while
    all other API endpoints stay responsive.
    """

    def __init__(self, uploads: UploadStore, results: ResultStore, settings: Settings):
        self.uploads = uploads
        self.results = results
        self.settings = settings
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="papergraph-pipeline")

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, "Analysis job not found.")
        return job

    def start(self, session: UploadSession) -> tuple[Job, bool]:
        """Start (or return the existing) job for an upload session."""
        with self._lock:
            if session.job_id:
                existing = self._jobs.get(session.job_id)
                if existing and existing.status != "failed":
                    return existing, False  # duplicate request → same job
            n = len(session.files)
            if n < self.settings.min_papers:
                raise ApiError(
                    400,
                    f"Please upload at least {self.settings.min_papers} PDFs (you have {n}). "
                    "A minimum of 5 papers is required for meaningful co-occurrence analysis.",
                )
            if n > self.settings.max_papers:
                raise ApiError(400, f"Please upload at most {self.settings.max_papers} PDFs (you have {n}).")

            job = Job(job_id=uuid.uuid4().hex, session_id=session.session_id, file_count=n)
            self._jobs[job.job_id] = job
            session.job_id = job.job_id
            session.running = True

            # Snapshot inputs now so later session changes cannot leak in.
            files = [_PipelineFile(f.filename, f.path) for f in session.files.values()]
            # app.py sent a year for every file (detected, default, or corrected).
            year_overrides = {f.filename: int(f.year) for f in session.files.values()}

        self._executor.submit(self._run, job, session, files, year_overrides)
        return job, True

    def _run(self, job: Job, session: UploadSession, files: list, year_overrides: dict) -> None:
        from services.analysis_pipeline import run_pipeline

        def progress(step: int, total: int, message: str) -> None:
            with self._lock:
                job.step, job.total, job.message = step, total, message

        with self._lock:
            job.status = "running"
            job.started_at = datetime.now().isoformat()
            job.message = "Starting analysis…"

        try:
            result = run_pipeline(
                uploaded_files=files,
                progress_callback=progress,
                top_candidates=self.settings.top_candidates,
                save_history=True,
                year_overrides=year_overrides,
            )
        except Exception as exc:  # run_pipeline already catches, this is a guard
            logger.exception("Pipeline crashed")
            result = {"success": False, "error": f"An unexpected error occurred: {exc}", "warnings": []}

        with self._lock:
            session.running = False
            job.warnings = [str(w) for w in result.get("warnings", [])]
            job.finished_at = datetime.now().isoformat()
            if not result.get("success"):
                job.status = "failed"
                job.error = result.get("error") or "Unknown error"
                job.message = "Analysis failed"
                return

            analysis_id = result.get("analysis_id")
            if analysis_id:
                job.saved_to_history = True
            else:
                analysis_id = self.results.put_unsaved(result)
                job.warnings.append(
                    "⚠️ The analysis could not be saved to history; it is available until the server restarts."
                )
            job.analysis_id = analysis_id
            job.status = "completed"
            job.step = job.total
            job.message = "Analysis complete"
            session.consumed = True

        # Uploaded PDFs are no longer needed once the analysis succeeded.
        self.uploads.discard_files(session)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


# ─────────────────────────────────────────────────────────────
# Application-wide singletons
# ─────────────────────────────────────────────────────────────


class AppState:
    def __init__(self, settings: Optional[Settings] = None, upload_root: Optional[Path] = None):
        self.settings = settings or get_settings()
        self.uploads = UploadStore(self.settings, upload_root)
        self.results = ResultStore()
        self.jobs = JobManager(self.uploads, self.results, self.settings)
        # Serializes read-modify-write cycles on data/user_feedback.json.
        self.feedback_lock = threading.Lock()
        # Concept embedding cache for personalized re-ranking.
        self.embedding_cache: dict[str, Any] = {}
        self.embedding_lock = threading.Lock()

    def shutdown(self) -> None:
        self.jobs.shutdown()
        self.uploads.shutdown()
