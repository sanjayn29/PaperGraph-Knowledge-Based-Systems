"""Tests for chronological, leakage-free evaluation and pipeline helpers."""

from __future__ import annotations

from unittest.mock import patch

import networkx as nx
import numpy as np

from services.analysis_pipeline import _build_fallback_result, _run_evaluation
from services.temporal_graph import TemporalEvent, TemporalGraph


def _graph(pairs_by_year: dict[int, list[tuple[str, str]]]) -> TemporalGraph:
    tg = TemporalGraph()
    for year, pairs in pairs_by_year.items():
        for i, (a, b) in enumerate(pairs):
            tg.add_event(TemporalEvent(a, b, f"p{year}_{i}", year, np.zeros(384)))
    tg.sort()
    return tg


# 4 years → train {2020, 2021}, val {2022}, test {2023}
PAIRS = {
    2020: [("A", "B"), ("A", "C"), ("B", "C"), ("D", "E")],
    2021: [("A", "B"), ("C", "D"), ("E", "F")],
    2022: [("B", "D"), ("A", "B")],
    # A-B recurs (must NOT be a positive), A-D / B-E / C-F are new, X is unseen in training
    2023: [("A", "B"), ("A", "D"), ("B", "E"), ("C", "F"), ("A", "X")],
}


def _fake_setgn(captured):
    def fake(train_events, val_events, vocabulary, pairs, query_time, embeddings, seed=42):
        captured.update(train=train_events, val=val_events, vocab=vocabulary,
                        pairs=pairs, query_time=query_time)
        return {"scores": {p: 0.5 for p in pairs}, "logits": {p: 0.0 for p in pairs},
                "training_history": {}, "early_stopping": False}
    return fake


def test_evaluation_has_no_leakage():
    tg = _graph(PAIRS)
    captured: dict = {}
    with patch("services.se_tgn.score_setgn_for_evaluation", side_effect=_fake_setgn(captured)):
        result = _run_evaluation(tg, concept_embeddings={})

    # Model sees training years only; validation precedes the test period.
    assert {e.timestamp for e in captured["train"]} == {2020, 2021}
    assert {e.timestamp for e in captured["val"]} == {2022}
    assert captured["query_time"] == 2023.0
    # Vocabulary comes from the training period only (no X).
    assert captured["vocab"] == ["A", "B", "C", "D", "E", "F"]
    # Pairs seen before the test period are not in the universe.
    universe = set(captured["pairs"])
    for seen in [("A", "B"), ("A", "C"), ("B", "C"), ("D", "E"), ("C", "D"), ("E", "F"), ("B", "D")]:
        assert seen not in universe
    assert ("A", "X") not in universe
    # 15 vocabulary pairs − 7 seen = 8; new positives are A-D, B-E, C-F.
    assert result["test_positives"] == 3
    assert result["test_negatives"] == 5
    assert result["diagnostics"]["test_pairs_with_unseen_concepts"] == 1


def test_evaluation_reports_baselines_and_renamed_ablation_on_same_pairs():
    tg = _graph(PAIRS)
    emb = {c: np.array([float(i + 1), 1.0]) for i, c in enumerate("ABCDEF")}
    with patch("services.se_tgn.score_setgn_for_evaluation", side_effect=_fake_setgn({})):
        result = _run_evaluation(tg, concept_embeddings=emb,
                                 scoring={"weights": {"graph": 0.57, "semantic": 0.43}})

    assert set(result["ablations"]) == {"se_tgn_only", "graph_only", "semantic_only"}
    for name in ("Random", "Common Neighbours", "Static Graph", "Semantic-only",
                 "SE-TGN", "PaperGraph Ranking"):
        assert name in result["baselines"]
    totals = {m["n_total"] for m in result["baselines"].values() if m.get("sufficient_data")}
    assert totals == {8}
    # SE-TGN scores were constant in this fake → flagged, not presented as meaningful.
    assert result["baselines"]["SE-TGN"]["constant_scores"] is True


def test_evaluation_requires_four_years():
    tg = _graph({2020: [("A", "B")], 2021: [("A", "C")]})
    result = _run_evaluation(tg, concept_embeddings={})
    assert result["sufficient_data"] is False
    assert "4 distinct publication years" in result["message"]


def test_fallback_result_makes_no_unsupported_claims():
    papers = [
        {"paper_id": "p1", "filename": "a.pdf", "title": "Paper One", "concepts": ["X", "Y"]},
        {"paper_id": "p2", "filename": "b.pdf", "title": "Paper Two", "concepts": ["X"]},
    ]
    G = nx.Graph()
    G.add_edge("X", "Y", weight=1)
    cand = {"concept_a": "X", "concept_b": "Y", "connection": "X + Y", "rank": 1,
            "graph_score": 0.4, "semantic_similarity": 0.3, "setgn_score": 0.9,
            "setgn_active": False, "gnn_active": False}
    out = _build_fallback_result(cand, G, papers)
    text = " ".join(str(v) for v in out.values()).lower()
    assert out["source"] == "template"
    assert "se-tgn" not in text          # SE-TGN not validated → not mentioned
    assert "emerging" not in text
    assert "probability" not in text
    assert out["hypothesis"] is None
    assert out["supporting_papers"] == ["p1"]
