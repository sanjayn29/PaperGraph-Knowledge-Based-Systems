"""Tests for the GCN link-prediction gate (services/gnn_model.py)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from services.gnn_model import GNN_AVAILABLE, MIN_VALIDATION_AUC, validate_and_score_gcn

pytestmark = pytest.mark.skipif(not GNN_AVAILABLE, reason="torch-geometric not installed")


def _two_communities(n: int = 14, seed: int = 0) -> nx.Graph:
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    for block in (0, 1):
        nodes = [f"b{block}_{i}" for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.55:
                    G.add_edge(nodes[i], nodes[j], weight=1)
    G.add_edge("b0_0", "b1_0", weight=1)
    for node in G.nodes:
        G.nodes[node]["frequency"] = 1
    return G


def test_tiny_graph_is_not_trained():
    G = nx.Graph([("a", "b")])
    out = validate_and_score_gcn(G, None)
    assert out["scores"] is None
    assert out["status"]["validated"] is False and "minimum" in out["status"]["reason"]


def test_too_few_edges_cannot_be_validated_and_says_why():
    G = nx.path_graph(6)
    G = nx.relabel_nodes(G, {i: f"n{i}" for i in G.nodes})
    out = validate_and_score_gcn(G, None)
    assert out["status"]["validated"] is False
    assert "held-out" in out["status"]["reason"]


def test_validation_reports_auc_against_baselines_and_is_reproducible():
    G = _two_communities()
    first = validate_and_score_gcn(G, None, seed=7)
    second = validate_and_score_gcn(G, None, seed=7)
    status = first["status"]
    assert status["trained"] is True
    val = status["validation"]
    assert val["gcn_auc"] is not None and "common_neighbours" in val["baselines"]
    assert val["min_required_auc"] == MIN_VALIDATION_AUC
    # The gate is applied, whatever the outcome: validated ⇒ beat every baseline.
    if status["validated"]:
        best = max(v for v in val["baselines"].values() if v is not None)
        assert val["gcn_auc"] >= MIN_VALIDATION_AUC and val["gcn_auc"] > best
    else:
        assert status["reason"]
    assert first["scores"] == second["scores"]
    values = np.array(list(first["scores"].values()))
    assert values.std() > 1e-3  # scores are not saturated to a constant
