"""
Mocked tests for Gemini response parsing and validation.

No network access: the google-genai client is replaced by fakes, and
conftest.py blanks GEMINI_API_KEY for every test.
"""

from __future__ import annotations

import json

import pytest

import services.llm_service as llm
from services.llm_service import (
    LLMService,
    LLMValidationError,
    parse_score,
    validate_cref,
    validate_gic,
)
from utils.json_utils import extract_json_from_llm_response

VALID_IDS = {"paper_001", "paper_002"}
PAPERS = [
    {"paper_id": "paper_001", "title": "A", "abstract": "alpha", "concepts": ["X", "Y"]},
    {"paper_id": "paper_002", "title": "B", "abstract": "beta", "concepts": ["Y"]},
]
CANDIDATE = {"connection": "X + Y", "concept_a": "X", "concept_b": "Y"}

GOOD_CREF = {"candidate": "X + Y", "novelty": 3, "impact": 4, "plausibility": 4,
             "interdisciplinarity": 2, "reasoning": "X and Y may be related per [paper_001]."}
GOOD_GIC = {
    "connection": "X + Y",
    "research_direction": "Study X for Y.",
    "explanation": "Paper [paper_001] discusses X and Y together in one setting.",
    "research_questions": ["How could X improve Y outcomes?", "What limits X in Y settings?"],
    "hypothesis": "Speculation: X may improve Y under constraint Z.",
    "supporting_papers": ["paper_001"],
    "limitations": "Based on two papers only; not validated.",
}


# ── parse_score ───────────────────────────────────────────────

@pytest.mark.parametrize("value,expected", [(3, 3), (4.0, 4), ("5", 5), (" 2 ", 2), ("1.0", 1)])
def test_parse_score_accepts_integral_values(value, expected):
    assert parse_score(value, "novelty") == expected


@pytest.mark.parametrize("value", [None, True, 0, 6, 3.5, "high", "", "3/5", [3], {"v": 3}])
def test_parse_score_rejects_invalid_values(value):
    with pytest.raises(LLMValidationError):
        parse_score(value, "novelty")


# ── CREF validation ───────────────────────────────────────────

def test_validate_cref_accepts_string_scores_and_reports_unknown_citations():
    parsed = dict(GOOD_CREF, novelty="3", reasoning="Possibly related, see [paper_001] and [paper_999].")
    out = validate_cref(parsed, "X + Y", VALID_IDS)
    assert out["novelty"] == 3
    assert out["unverified_citations"] == ["paper_999"]


@pytest.mark.parametrize("mutation", [
    {"impact": None},
    {"plausibility": "very"},
    {"reasoning": ""},
    {"novelty": 9},
])
def test_validate_cref_rejects_missing_or_invalid_fields(mutation):
    with pytest.raises(LLMValidationError):
        validate_cref(dict(GOOD_CREF, **mutation), "X + Y", VALID_IDS)


def test_validate_cref_rejects_non_object():
    with pytest.raises(LLMValidationError):
        validate_cref(["not", "an", "object"], "X + Y", VALID_IDS)


# ── GIC validation ────────────────────────────────────────────

def test_validate_gic_removes_hallucinated_supporting_papers():
    parsed = dict(GOOD_GIC, supporting_papers=["paper_001", "paper_777", "Smith et al. 2021", 5])
    out = validate_gic(parsed, "X + Y", VALID_IDS)
    assert out["supporting_papers"] == ["paper_001"]
    assert set(out["rejected_supporting_papers"]) == {"paper_777", "Smith et al. 2021", "5"}


def test_validate_gic_flags_invented_ids_in_text():
    parsed = dict(GOOD_GIC, explanation="Shown in [paper_042] and [paper_001] for several datasets.")
    out = validate_gic(parsed, "X + Y", VALID_IDS)
    assert out["unverified_citations"] == ["paper_042"]


def test_validate_gic_accepts_newline_separated_questions():
    parsed = dict(GOOD_GIC, research_questions="1. How could X improve Y?\n2. What limits X in Y?")
    out = validate_gic(parsed, "X + Y", VALID_IDS)
    assert out["research_questions"] == ["How could X improve Y?", "What limits X in Y?"]


@pytest.mark.parametrize("field", ["explanation", "hypothesis", "limitations", "research_direction"])
def test_validate_gic_rejects_missing_text(field):
    parsed = dict(GOOD_GIC)
    parsed.pop(field)
    with pytest.raises(LLMValidationError):
        validate_gic(parsed, "X + Y", VALID_IDS)


def test_validate_gic_rejects_bad_question_types():
    with pytest.raises(LLMValidationError):
        validate_gic(dict(GOOD_GIC, research_questions=[1, 2]), "X + Y", VALID_IDS)


# ── JSON extraction ───────────────────────────────────────────

def test_json_extraction_handles_fences_prose_and_nested_braces():
    payload = {"a": {"b": "has } brace"}, "c": [1, 2]}
    text = f"Sure! Here you go:\n```json\n{json.dumps(payload)}\n```\nThanks."
    assert extract_json_from_llm_response(text) == payload
    prose = f'Result: {json.dumps(payload)} and also {{"other": 1}}'
    assert extract_json_from_llm_response(prose) == payload
    assert extract_json_from_llm_response("no json here") is None


# ── LLMService with a fake client ─────────────────────────────

class _Resp:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Resp(outcome)


def _service(outcomes) -> tuple[LLMService, _FakeModels]:
    service = LLMService()
    models = _FakeModels(outcomes)
    service._client = type("FakeClient", (), {"models": models})()
    service.model_name = "primary-model"
    service.fallback_models = ["fallback-model"]
    return service, models


def test_evaluate_candidate_returns_validated_result_and_model():
    service, models = _service([json.dumps(GOOD_CREF)])
    out = service.evaluate_candidate(CANDIDATE, "ctx", PAPERS)
    assert out["impact"] == 4 and out["source"] == "gemini" and out["model"] == "primary-model"
    config = models.calls[0]["config"]
    assert config["system_instruction"].startswith("You are a research methodology assistant")
    assert config["http_options"]["timeout"] == llm.REQUEST_TIMEOUT_SECONDS * 1000
    assert config["response_mime_type"] == "application/json"
    assert "<documents>" in models.calls[0]["contents"]


def test_evaluate_candidate_rejects_invalid_json_and_records_reason():
    service, _ = _service(['{"novelty": "high", "reasoning": "x"}'])
    assert service.evaluate_candidate(CANDIDATE, "ctx", PAPERS) is None
    assert "CREF response rejected" in service.last_error


def test_unknown_model_falls_back_to_next_model():
    service, models = _service([RuntimeError("404 NOT_FOUND model"), json.dumps(GOOD_CREF)])
    out = service.evaluate_candidate(CANDIDATE, "ctx", PAPERS)
    assert [c["model"] for c in models.calls] == ["primary-model", "fallback-model"]
    assert out["model"] == "fallback-model"


def test_call_attempts_are_bounded(monkeypatch):
    monkeypatch.setattr(llm, "MAX_ATTEMPTS", 3)
    service, models = _service([TimeoutError("t")] * 10)
    assert service._call_llm("sys", "user", max_retries=5, retry_delay=0) is None
    assert len(models.calls) == 3
    assert service.last_call["ok"] is False


def test_generate_insight_drops_hallucinated_papers():
    bad = dict(GOOD_GIC, supporting_papers=["paper_001", "paper_404"])
    service, _ = _service([json.dumps(bad)])
    out = service.generate_insight(CANDIDATE, GOOD_CREF, "ctx", PAPERS)
    assert out["supporting_papers"] == ["paper_001"]
    assert out["rejected_supporting_papers"] == ["paper_404"]


def test_service_unavailable_without_key():
    assert LLMService().is_available is False  # conftest blanks the key
