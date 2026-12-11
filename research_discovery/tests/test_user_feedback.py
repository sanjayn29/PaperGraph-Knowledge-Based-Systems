"""
test_user_feedback.py
──────────────────────
Unit tests for human-in-the-loop feedback and personalised re-ranking.

All tests use the isolated data directory from conftest.py; none of them can
touch research_discovery/data/user_feedback.json.
"""

import json

import pytest

import services.user_feedback as uf
from services.user_feedback import (
    FeedbackStoreError,
    WEIGHT_ORIGINAL,
    WEIGHT_PREFERENCE,
    WEIGHT_SIMILARITY,
    clear_user_profile,
    compute_personalized_rankings,
    get_user_profile_summary,
    record_feedback,
    remove_feedback,
)

CANDIDATES = [
    {"candidate_id": "c1", "concept_a": "GNN", "concept_b": "NLP", "candidate_score": 0.85},
    {"candidate_id": "c2", "concept_a": "GNN", "concept_b": "Drug Discovery", "candidate_score": 0.80},
    {"candidate_id": "c3", "concept_a": "CNN", "concept_b": "Vision", "candidate_score": 0.75},
]
DOMAINS = {
    "GNN": {"domain": "Artificial Intelligence"},
    "NLP": {"domain": "Computer Science"},
    "Drug Discovery": {"domain": "Chemistry & Materials"},
    "CNN": {"domain": "Artificial Intelligence"},
    "Vision": {"domain": "Artificial Intelligence"},
}


def test_store_path_is_isolated(isolated_data_dirs):
    assert uf._feedback_path().parent == isolated_data_dirs


def test_user_feedback_and_personalization():
    ranked_initial = compute_personalized_rankings(CANDIDATES, DOMAINS)
    assert [c["candidate_id"] for c in ranked_initial] == ["c1", "c2", "c3"]

    custom_profile = {
        "preferred_concepts": {"Drug Discovery": 2.0},
        "preferred_domains": {"Chemistry & Materials": 1.0},
        "disliked_concepts": {"NLP": 1.5},
        "feedback_history": [],
    }
    ranked = compute_personalized_rankings(CANDIDATES, DOMAINS, custom_profile=custom_profile)
    assert ranked[0]["candidate_id"] == "c2"
    assert ranked[0]["personalized_rank"] == 1
    assert ranked[0]["rank_delta"] > 0


def test_feedback_isolated_between_contexts_and_persisted():
    clear_user_profile("context_a")
    clear_user_profile("context_b")
    record_feedback(
        "c2", "GNN", "Drug Discovery", "highly_relevant",
        "Artificial Intelligence", "Chemistry & Materials", context_id="context_a",
    )
    # c1 shares no concept with the rated pair (same fixture as the original test).
    candidates = [
        {"candidate_id": "c1", "concept_a": "Vision", "concept_b": "NLP", "candidate_score": 0.85},
        CANDIDATES[1],
    ]
    ranked_a = compute_personalized_rankings(candidates, DOMAINS, context_id="context_a")
    ranked_b = compute_personalized_rankings(candidates, DOMAINS, context_id="context_b")
    assert ranked_a[0]["candidate_id"] == "c2"
    assert [c["candidate_id"] for c in ranked_b] == ["c1", "c2"]
    assert get_user_profile_summary("context_a")["total_feedbacks"] == 1
    assert get_user_profile_summary("context_b")["total_feedbacks"] == 0


def test_repeated_identical_feedback_is_idempotent():
    for _ in range(5):
        record_feedback("c2", "GNN", "Drug Discovery", "highly_relevant", context_id="ctx")
    summary = get_user_profile_summary("ctx")
    assert summary["total_feedbacks"] == 1
    assert summary["preferred_concepts"] == {"GNN": 1.0, "Drug Discovery": 1.0}


def test_changed_feedback_replaces_previous_entry():
    record_feedback("c2", "GNN", "Drug Discovery", "highly_relevant", context_id="ctx")
    record_feedback("c2", "GNN", "Drug Discovery", "not_relevant", context_id="ctx")
    summary = get_user_profile_summary("ctx")
    assert summary["total_feedbacks"] == 1
    assert summary["preferred_concepts"] == {}
    assert summary["disliked_concepts"] == {"GNN": 0.8, "Drug Discovery": 0.8}


def test_remove_feedback_undoes_it():
    record_feedback("c2", "GNN", "Drug Discovery", "saved", context_id="ctx")
    remove_feedback("Drug Discovery", "GNN", context_id="ctx")
    summary = get_user_profile_summary("ctx")
    assert summary["total_feedbacks"] == 0
    assert summary["preferred_concepts"] == {}


def test_unknown_feedback_type_is_rejected():
    with pytest.raises(ValueError):
        record_feedback("c1", "A", "B", "made_up", context_id="ctx")


def test_corrupt_store_is_backed_up_and_never_overwritten(isolated_data_dirs):
    path = uf._feedback_path()
    path.write_text('{"contexts": {"keep": {"feedback_history": [', encoding="utf-8")
    original = path.read_bytes()

    with pytest.raises(FeedbackStoreError):
        record_feedback("c1", "A", "B", "interesting", context_id="ctx")

    assert path.read_bytes() == original  # untouched
    backups = list(isolated_data_dirs.glob("user_feedback.corrupt-*.json"))
    assert len(backups) == 1 and backups[0].read_bytes() == original
    # Ranking still works (without personalisation) instead of crashing.
    ranked = compute_personalized_rankings(CANDIDATES, DOMAINS, context_id="ctx")
    assert [c["candidate_id"] for c in ranked] == ["c1", "c2", "c3"]


def test_clear_without_context_preserves_other_contexts():
    record_feedback("c1", "GNN", "NLP", "interesting", context_id="ctx")
    clear_user_profile()
    assert get_user_profile_summary("ctx")["total_feedbacks"] == 1


def test_writes_are_atomic_and_valid_json(isolated_data_dirs):
    record_feedback("c1", "GNN", "NLP", "interesting", context_id="ctx")
    data = json.loads(uf._feedback_path().read_text(encoding="utf-8"))
    assert "ctx" in data["contexts"]
    assert not list(isolated_data_dirs.glob(".tmp_*"))


def test_feedback_weights_remain_unchanged():
    assert WEIGHT_ORIGINAL == 0.70
    assert WEIGHT_PREFERENCE == 0.15
    assert WEIGHT_SIMILARITY == 0.15
