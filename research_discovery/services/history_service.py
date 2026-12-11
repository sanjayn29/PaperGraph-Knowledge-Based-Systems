"""
history_service.py
──────────────────
Persist and retrieve analysis results as JSON files.

Storage location: ``<PAPERGRAPH_DATA_DIR>/history/analysis_<timestamp>.json``
(default data dir: ``research_discovery/data``).

What is stored: paper metadata (title, year, year source, authors, a short
abstract), extracted concepts, candidate scores, the scoring configuration, the
generated insight and short evidence excerpts (at most 300 characters each,
taken verbatim from the extracted text). Full PDF text and PDF bytes are not
stored. Excerpts can be disabled with ``PAPERGRAPH_STORE_EXCERPTS=0``.

Retention: ``PAPERGRAPH_HISTORY_RETENTION_DAYS`` (default 0 = keep forever).
Expired records are only removed when ``purge_expired_analyses()`` is called.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from utils.json_utils import safe_json_dump, safe_json_load

logger = logging.getLogger(__name__)

_DATA_DIR = Path(
    os.getenv("PAPERGRAPH_DATA_DIR") or Path(__file__).resolve().parent.parent / "data"
)
_HISTORY_DIR = _DATA_DIR / "history"
_ANALYSIS_ID_RE = re.compile(r"^analysis_[A-Za-z0-9_-]{1,80}$")

# Summary cache keyed by (path, mtime_ns, size) so unchanged files are parsed once.
_SUMMARY_CACHE: dict[str, tuple[int, int, dict]] = {}
_CACHE_LOCK = threading.Lock()


def _history_dir() -> Path:
    return Path(_HISTORY_DIR)


def _ensure_history_dir() -> Path:
    """Create the history directory if it doesn't already exist."""
    directory = _history_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_valid_analysis_id(analysis_id: str) -> bool:
    return bool(_ANALYSIS_ID_RE.fullmatch(analysis_id or ""))


def save_analysis(result: dict) -> Optional[str]:
    """
    Save a completed analysis result. Returns the analysis_id or None.

    ``created_at`` is taken from the result (the time the analysis started),
    so it matches the feedback context used during the run.
    """
    history_dir = _ensure_history_dir()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    analysis_id = f"analysis_{timestamp}"
    filepath = history_dir / f"{analysis_id}.json"
    suffix = 1
    while filepath.exists():
        analysis_id = f"analysis_{timestamp}_{suffix}"
        filepath = history_dir / f"{analysis_id}.json"
        suffix += 1

    clean_papers = [
        {k: v for k, v in paper.items() if k != "full_text"}
        for paper in result.get("papers", [])
    ]

    history_record = {
        "analysis_id": analysis_id,
        "created_at": result.get("created_at") or datetime.now().isoformat(),
        "saved_at": datetime.now().isoformat(),
        "schema_version": result.get("schema_version", 1),
        "paper_count": result.get("paper_count", len(clean_papers)),
        "papers": clean_papers,
        "concept_count": result.get("concept_count", 0),
        "relationship_count": result.get("relationship_count", 0),
        "graph_summary": result.get("graph_summary", {}),
        "temporal_summary": result.get("temporal_summary", {}),
        "analysis_mode": result.get("analysis_mode", "Lightweight Graph Analysis"),
        "scoring": result.get("scoring", {}),
        "model_status": result.get("model_status", {}),
        "candidates": result.get("candidates", []),
        "excluded_pairs": result.get("excluded_pairs", {}),
        "concept_domains": result.get("concept_domains", {}),
        "research_gaps": result.get("research_gaps", []),
        "cross_domain_discoveries": result.get("cross_domain_discoveries", []),
        "provenance": result.get("provenance", {}),
        "final_result": result.get("final_result", {}),
        "llm_available": result.get("llm_available", False),
        "llm_used": result.get("llm_used", False),
        "stage_status": result.get("stage_status", {}),
        "evaluation": result.get("evaluation", {}),
        "warnings": result.get("warnings", []),
        "diagnostics": result.get("diagnostics", {}),
    }

    if safe_json_dump(history_record, filepath):
        logger.info("Analysis saved: %s", filepath)
        return analysis_id
    logger.error("Failed to save analysis to %s", filepath)
    return None


def _summarize(record: dict, filepath: Path) -> dict:
    top_connection = (record.get("final_result") or {}).get("connection", "")
    if not top_connection and record.get("candidates"):
        top_connection = record["candidates"][0].get("connection", "")
    return {
        "analysis_id": record.get("analysis_id", filepath.stem),
        "created_at": record.get("created_at", ""),
        "paper_count": record.get("paper_count", 0),
        "concept_count": record.get("concept_count", 0),
        "relationship_count": record.get("relationship_count", 0),
        "top_connection": top_connection,
        "analysis_mode": record.get("analysis_mode", ""),
        "llm_available": record.get("llm_available", False),
        "llm_used": record.get("llm_used"),
        "filepath": str(filepath),
    }


def list_analyses() -> list[dict]:
    """Summaries of all stored analyses, newest first (unchanged files parsed once)."""
    history_dir = _ensure_history_dir()
    summaries: list[dict] = []
    seen: set[str] = set()

    for filepath in sorted(history_dir.glob("analysis_*.json"), reverse=True):
        key = str(filepath)
        seen.add(key)
        try:
            stat = filepath.stat()
        except OSError:
            continue
        with _CACHE_LOCK:
            cached = _SUMMARY_CACHE.get(key)
        if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            summaries.append(dict(cached[2]))
            continue

        record = safe_json_load(filepath)
        if not isinstance(record, dict):
            logger.warning("Skipping unreadable history file: %s", filepath)
            continue
        summary = _summarize(record, filepath)
        with _CACHE_LOCK:
            _SUMMARY_CACHE[key] = (stat.st_mtime_ns, stat.st_size, summary)
        summaries.append(dict(summary))

    with _CACHE_LOCK:
        for key in [k for k in _SUMMARY_CACHE if k not in seen]:
            _SUMMARY_CACHE.pop(key, None)
    return summaries


def load_analysis(analysis_id: str) -> Optional[dict]:
    """Load a complete analysis record by its exact analysis_id."""
    if not is_valid_analysis_id(analysis_id):
        logger.warning("Invalid history analysis id: %s", analysis_id)
        return None

    filepath = _ensure_history_dir() / f"{analysis_id}.json"
    if not filepath.is_file():
        logger.info("History file not found for id: %s", analysis_id)
        return None
    return safe_json_load(filepath)


def delete_analysis(analysis_id: str) -> bool:
    """Delete one history file by exact analysis_id. Returns True if deleted."""
    if not is_valid_analysis_id(analysis_id):
        logger.warning("Invalid history analysis id for deletion: %s", analysis_id)
        return False

    filepath = _ensure_history_dir() / f"{analysis_id}.json"
    try:
        filepath.unlink()
        logger.info("Deleted history file: %s", filepath)
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.error("Failed to delete history file %s: %s", filepath, exc)
        return False


def purge_expired_analyses(retention_days: Optional[int] = None) -> list[str]:
    """
    Delete history records older than ``retention_days`` (by ``created_at``).
    ``retention_days`` defaults to PAPERGRAPH_HISTORY_RETENTION_DAYS; 0 or
    unset disables purging. Returns the deleted analysis ids.
    """
    if retention_days is None:
        try:
            retention_days = int(os.getenv("PAPERGRAPH_HISTORY_RETENTION_DAYS", "0"))
        except ValueError:
            retention_days = 0
    if retention_days <= 0:
        return []

    cutoff = datetime.now() - timedelta(days=retention_days)
    deleted: list[str] = []
    for summary in list_analyses():
        try:
            created = datetime.fromisoformat(str(summary.get("created_at")))
        except ValueError:
            continue
        if created < cutoff and delete_analysis(summary["analysis_id"]):
            deleted.append(summary["analysis_id"])
    return deleted


def get_history_stats(analyses: Optional[list[dict]] = None) -> dict:
    """Aggregate stats over history (pass ``analyses`` to avoid a second scan)."""
    analyses = list_analyses() if analyses is None else analyses
    return {
        "total_analyses": len(analyses),
        "total_papers_analyzed": sum(a.get("paper_count", 0) for a in analyses),
        "total_concepts_found": sum(a.get("concept_count", 0) for a in analyses),
    }
