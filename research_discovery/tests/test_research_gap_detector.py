"""
test_research_gap_detector.py
─────────────────────────────
Unit tests for Research Gap Detection scoring and heuristics.
"""

import networkx as nx
import numpy as np
import pytest
from services.research_gap_detector import (
    compute_temporal_emergence,
    compute_structural_opportunity,
    compute_research_gap_score,
    detect_research_gaps,
)
from services.temporal_graph import TemporalEvent, TemporalGraph


def test_compute_structural_opportunity():
    G = nx.Graph()
    G.add_edge("A", "B", weight=10)  # Saturated edge
    G.add_edge("A", "C", weight=1)
    G.add_edge("B", "D", weight=1)
    # C and D are unconnected, but central through A and B

    # Directly connected with heavy weight has lower gap opportunity than missing edge
    opp_ab = compute_structural_opportunity("A", "B", G)
    opp_cd = compute_structural_opportunity("C", "D", G)

    assert 0.0 <= opp_ab <= 1.0
    assert 0.0 <= opp_cd <= 1.0


def test_compute_research_gap_score():
    score = compute_research_gap_score(
        semantic_compatibility=0.90,
        temporal_emergence=0.80,
        structural_opportunity=0.85,
        cross_domain_potential=0.70,
        novelty_potential=0.90,
    )
    assert 0.0 <= score <= 1.0
    assert score > 0.75


def test_compute_temporal_emergence_uses_temporal_graph_api():
    empty_graph = TemporalGraph()
    assert compute_temporal_emergence("A", "B", empty_graph) is None

    temporal_graph = TemporalGraph()
    temporal_graph.add_event(
        TemporalEvent("A", "C", "paper_001", 2020, np.zeros(384))
    )
    temporal_graph.add_event(
        TemporalEvent("B", "C", "paper_002", 2024, np.zeros(384))
    )
    temporal_graph.sort()

    assert compute_temporal_emergence("A", "B", temporal_graph) == 0.5


def test_detect_research_gaps():
    G = nx.Graph()
    G.add_nodes_from(["GNN", "Bioactivity", "Transformer"])
    G.add_edge("GNN", "Transformer", weight=5)

    candidates = [
        {
            "concept_a": "GNN",
            "concept_b": "Bioactivity",
            "semantic_similarity": 0.88,
        },
        {
            "concept_a": "GNN",
            "concept_b": "Transformer",
            "semantic_similarity": 0.95,
        },
    ]

    concept_domains = {
        "GNN": {"domain": "Artificial Intelligence"},
        "Bioactivity": {"domain": "Biology & Bioinformatics"},
        "Transformer": {"domain": "Artificial Intelligence"},
    }

    papers = [
        {"paper_id": "p1", "title": "GNN Paper", "year": 2024, "concepts": ["GNN"]},
        {"paper_id": "p2", "title": "Bio Paper", "year": 2025, "concepts": ["Bioactivity"]},
    ]

    gaps = detect_research_gaps(
        candidates=candidates,
        G=G,
        concept_domains=concept_domains,
        papers=papers,
        min_gap_score=0.30,
    )

    assert len(gaps) >= 1
    top_gap = gaps[0]
    assert "gap_score" in top_gap
    assert "explanation" in top_gap
    assert top_gap["concept_a"] == "GNN"


def test_single_year_corpus_has_no_temporal_component():
    tg = TemporalGraph()
    tg.add_event(TemporalEvent("A", "B", "p1", 2024, np.zeros(384)))
    tg.sort()
    assert compute_temporal_emergence("A", "B", tg) is None


def test_gap_score_renormalises_over_available_components():
    only_novelty = compute_research_gap_score(None, None, None, None, 0.8)
    assert only_novelty == 0.8
    assert compute_research_gap_score(None, None, None, None, None) is None


def test_explanation_wording_follows_the_score():
    G = nx.Graph()
    G.add_nodes_from(["A", "B"])
    gaps = detect_research_gaps(
        candidates=[{"concept_a": "A", "concept_b": "B", "semantic_similarity": 0.2}],
        G=G, min_gap_score=0.0,
    )
    text = gaps[0]["explanation"]
    assert "low semantic similarity" in text and "high semantic" not in text
    assert gaps[0]["scope"] == "corpus"
    assert "temporal" not in gaps[0]["components_used"]
