"""
Shared test fixtures.

Every test runs with the feedback store and history directory redirected to a
per-test temporary directory, so the suite can never read or modify the
developer's real ``research_discovery/data`` files (audit finding TEST-01).

A session-level guard also fingerprints the real data directory before and
after the run and fails the session if anything in it changed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

_REAL_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _fingerprint(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            result[str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


@pytest.fixture(autouse=True)
def isolated_data_dirs(tmp_path, monkeypatch):
    """Redirect all persistent stores to a temporary directory."""
    import services.history_service as history_service
    import services.user_feedback as user_feedback

    data_dir = tmp_path / "papergraph_data"
    (data_dir / "history").mkdir(parents=True)
    monkeypatch.setattr(user_feedback, "_DATA_DIR", data_dir)
    monkeypatch.setattr(user_feedback, "_FEEDBACK_FILE", data_dir / "user_feedback.json")
    monkeypatch.setattr(history_service, "_DATA_DIR", data_dir)
    monkeypatch.setattr(history_service, "_HISTORY_DIR", data_dir / "history")
    history_service._SUMMARY_CACHE.clear()
    yield data_dir


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Tests must never call Gemini: blank the key unless a test sets its own."""
    import services.llm_service as llm_service

    monkeypatch.setattr(llm_service, "_GEMINI_API_KEY", "")


def pytest_sessionstart(session):
    session.config._papergraph_data_fingerprint = _fingerprint(_REAL_DATA_DIR)


def pytest_sessionfinish(session, exitstatus):
    before = getattr(session.config, "_papergraph_data_fingerprint", None)
    if before is None:
        return
    after = _fingerprint(_REAL_DATA_DIR)
    if before != after:
        changed = sorted(
            set(before) ^ set(after)
            | {k for k in set(before) & set(after) if before[k] != after[k]}
        )
        print(f"\nERROR: the test run modified real user data in {_REAL_DATA_DIR}: {changed}")
        session.exitstatus = 1
