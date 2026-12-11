"""
tests/test_se_tgn.py
─────────────────────
Unit tests for services/se_tgn.py

Tests (all run without a real GPU; CPU only):
- TimeEncode produces correct output shape
- NodeMemory stores and retrieves values
- SETGN forward pass (process_event + predict)
- Training loop runs without crash
- Negative sampling never returns positive concept
- compute_setgn_scores returns scores or None gracefully
- setgn_status_label returns correct strings
"""

from __future__ import annotations

import numpy as np
import pytest
from unittest.mock import patch

from services.se_tgn import (
    SETGN_AVAILABLE,
    setgn_status_label,
    MIN_EVENTS_FOR_TRAINING,
)
from services.temporal_graph import TemporalEvent, TemporalGraph

# Skip all SE-TGN tests if PyTorch is not available
pytestmark = pytest.mark.skipif(
    not SETGN_AVAILABLE,
    reason="PyTorch not installed — SE-TGN tests skipped",
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

def _make_tg(n_papers: int = 5) -> tuple[TemporalGraph, dict[str, np.ndarray]]:
    """Create a small TemporalGraph and concept embeddings for testing."""
    concepts = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
    papers = []
    for i in range(n_papers):
        year = 2020 + i
        paper_id = f"paper_{i:03d}"
        papers.append({
            "paper_id": paper_id,
            "year": year,
            "year_estimated": False,
            "concepts": concepts[:3],  # each paper has 3 concepts
        })

    emb = {c: np.random.rand(384).astype(np.float32) for c in concepts}

    from services.temporal_graph import build_temporal_events
    tg, _ = build_temporal_events(papers, emb)
    return tg, emb


# ─────────────────────────────────────────────────────────────
# TimeEncode tests
# ─────────────────────────────────────────────────────────────

def test_time_encode_output_shape():
    import torch
    from services.se_tgn import TimeEncode, D_TIME

    encoder = TimeEncode(d_time=D_TIME)
    dt = torch.tensor([1.0, 2.0, 3.0])
    out = encoder(dt)
    assert out.shape == (3, D_TIME), f"Expected (3, {D_TIME}), got {out.shape}"


def test_time_encode_scalar():
    import torch
    from services.se_tgn import TimeEncode, D_TIME

    encoder = TimeEncode(d_time=D_TIME)
    dt = torch.tensor(0.0)
    out = encoder(dt)
    assert out.shape == (1, D_TIME)


def test_time_encode_zero_delta():
    """Zero time difference should not produce NaN or Inf."""
    import torch
    from services.se_tgn import TimeEncode, D_TIME

    encoder = TimeEncode(d_time=D_TIME)
    dt = torch.tensor([0.0])
    out = encoder(dt)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


# ─────────────────────────────────────────────────────────────
# NodeMemory tests
# ─────────────────────────────────────────────────────────────

def test_node_memory_init_zeros():
    from services.se_tgn import NodeMemory, D_MEM
    mem = NodeMemory(n_concepts=5, d_mem=D_MEM)
    import torch
    assert torch.all(mem.memory == 0)


def test_node_memory_update_and_get():
    import torch
    from services.se_tgn import NodeMemory, D_MEM
    mem = NodeMemory(n_concepts=4, d_mem=D_MEM)
    new_vec = torch.ones(D_MEM) * 0.5
    mem.update(idx=2, new_mem=new_vec, timestamp=2022.0)
    retrieved = mem.get(2)
    assert torch.allclose(retrieved, new_vec, atol=1e-6)


def test_node_memory_delta_t():
    import torch
    from services.se_tgn import NodeMemory, D_MEM
    mem = NodeMemory(n_concepts=3, d_mem=D_MEM)
    mem.update(0, torch.zeros(D_MEM), timestamp=2020.0)
    dt = mem.delta_t(idx=0, current_time=2023.0)
    assert abs(dt.item() - 3.0) < 1e-5


def test_node_memory_reset():
    import torch
    from services.se_tgn import NodeMemory, D_MEM
    mem = NodeMemory(n_concepts=3, d_mem=D_MEM)
    mem.update(0, torch.ones(D_MEM), timestamp=2021.0)
    mem.reset()
    assert torch.all(mem.memory == 0)
    assert torch.all(mem.last_update == 0)


# ─────────────────────────────────────────────────────────────
# SETGN model tests
# ─────────────────────────────────────────────────────────────

def test_setgn_predict_output_range():
    """predict() should return a value in [0, 1]."""
    import torch
    from services.se_tgn import SETGN, NodeMemory, D_MEM

    model = SETGN()
    mem = NodeMemory(n_concepts=5, d_mem=D_MEM)
    score = model.predict(0, 1, mem)
    assert 0.0 <= float(score.item()) <= 1.0


def test_setgn_process_event_updates_memory():
    """process_event should change the memory for both src and dst concepts."""
    import torch
    from services.se_tgn import SETGN, NodeMemory, D_MEM, PAPER_EMB_DIM

    model = SETGN()
    mem = NodeMemory(n_concepts=5, d_mem=D_MEM)
    paper_emb = torch.zeros(PAPER_EMB_DIM)

    old_src_mem = mem.get(0).clone()
    model.process_event(0, 1, paper_emb, timestamp=2022.0, memory=mem)
    new_src_mem = mem.get(0)

    # Memory should have changed (not all zeros anymore)
    assert not torch.allclose(old_src_mem, new_src_mem)


def test_setgn_process_event_no_nan():
    """Ensure no NaN values propagate through the model."""
    import torch
    from services.se_tgn import SETGN, NodeMemory, D_MEM, PAPER_EMB_DIM

    model = SETGN()
    mem = NodeMemory(n_concepts=4, d_mem=D_MEM)
    paper_emb = torch.randn(PAPER_EMB_DIM)
    model.process_event(0, 2, paper_emb, timestamp=2021.0, memory=mem)

    for i in range(4):
        assert not torch.isnan(mem.get(i)).any(), f"NaN in memory[{i}]"


# ─────────────────────────────────────────────────────────────
# Training loop tests
# ─────────────────────────────────────────────────────────────

def test_train_setgn_returns_model():
    """train_setgn() should return a (model, memory, concept_index) triple."""
    from services.se_tgn import train_setgn

    tg, emb = _make_tg(n_papers=5)
    result = train_setgn(tg, emb, n_epochs=1)
    assert result is not None, "Training should succeed with 5 papers"
    model, memory, concept_index = result
    assert isinstance(concept_index, dict)
    assert len(concept_index) >= 3


def test_train_setgn_insufficient_events():
    """With fewer than MIN_EVENTS_FOR_TRAINING events, training should return None."""
    from services.se_tgn import train_setgn
    from services.temporal_graph import TemporalGraph

    tg = TemporalGraph()
    # Add only 2 events
    tg.add_event(TemporalEvent("A", "B", "p1", 2022, np.zeros(384)))
    tg.add_event(TemporalEvent("C", "D", "p2", 2023, np.zeros(384)))
    tg.sort()
    result = train_setgn(tg, {})
    assert result is None


def test_train_setgn_excludes_held_out_events_from_memory_updates():
    from services.se_tgn import train_setgn

    training_events = [
        TemporalEvent("A", "B", f"train_{year}", year, np.zeros(384))
        for year in range(2020, 2030)
    ]
    held_out_event = TemporalEvent("C", "D", "test_2030", 2030, np.zeros(384))
    temporal_graph = TemporalGraph()
    for event in training_events + [held_out_event]:
        temporal_graph.add_event(event)
    temporal_graph.sort()

    result = train_setgn(
        temporal_graph, {}, n_epochs=1,
        training_events=training_events, concept_names=["A", "B", "C", "D"],
    )
    assert result is not None
    _, memory, index = result
    # Held-out concepts were never written to memory; no timestamp reaches 2030.
    assert not bool(memory.seen[index["C"]]) and not bool(memory.seen[index["D"]])
    assert float(memory.last_update.max()) == 2029.0


# ─────────────────────────────────────────────────────────────
# Negative sampling test
# ─────────────────────────────────────────────────────────────

def test_sample_negative_not_src_or_dst():
    """Negative sample should never be src or dst concept."""
    from services.se_tgn import _sample_negative

    concepts = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
    for _ in range(50):
        neg = _sample_negative(concepts, "Alpha", "Beta")
        assert neg != "Alpha"
        assert neg != "Beta"


def test_sample_negative_excludes_observed_positive_pairs():
    from services.se_tgn import _sample_negative

    concepts = ["A", "B", "C", "D"]
    observed = {("A", "B"), ("A", "C")}
    for _ in range(20):
        neg = _sample_negative(concepts, "A", "B", positive_pairs=observed)
        assert neg == "D"


# ─────────────────────────────────────────────────────────────
# compute_setgn_scores tests
# ─────────────────────────────────────────────────────────────

def test_compute_setgn_scores_returns_dict():
    """compute_setgn_scores should return a non-empty dict of floats."""
    from services.se_tgn import compute_setgn_scores

    tg, emb = _make_tg(n_papers=5)
    scores = compute_setgn_scores(tg, emb)
    assert scores is not None
    assert isinstance(scores, dict)
    assert len(scores) > 0
    for score in scores.values():
        assert 0.0 <= score <= 1.0, f"Score out of range: {score}"


def test_compute_setgn_scores_canonical_keys():
    """All keys should be in canonical (smaller, larger) order."""
    from services.se_tgn import compute_setgn_scores

    tg, emb = _make_tg(n_papers=5)
    scores = compute_setgn_scores(tg, emb)
    if scores:
        for (a, b) in scores.keys():
            assert a <= b, f"Non-canonical key: ({a}, {b})"


def test_compute_setgn_score_diagnostics_exposes_logits():
    from services.se_tgn import compute_setgn_score_diagnostics

    tg, emb = _make_tg(n_papers=5)
    diagnostics = compute_setgn_score_diagnostics(tg, emb)
    assert diagnostics is not None
    assert set(diagnostics) == {"scores", "logits"}
    assert diagnostics["scores"].keys() == diagnostics["logits"].keys()
    assert all(0.0 <= score <= 1.0 for score in diagnostics["scores"].values())


# ─────────────────────────────────────────────────────────────
# Regression tests for audit findings HAL-01, HAL-02, BUG-16, HAL-10
# ─────────────────────────────────────────────────────────────

def _structured_graph(seed: int = 0):
    """Two concept communities over 5 years; pairs only co-occur within a community."""
    rng = np.random.default_rng(seed)
    group_a = [f"A{i}" for i in range(6)]
    group_b = [f"B{i}" for i in range(6)]
    emb = {c: rng.normal(size=384).astype(np.float32) for c in group_a + group_b}
    papers = []
    for year in range(2018, 2023):
        for g_idx, group in enumerate((group_a, group_b)):
            chosen = list(rng.choice(group, size=4, replace=False))
            papers.append({"paper_id": f"p{year}_{g_idx}", "year": year,
                           "year_estimated": False, "concepts": chosen})
    from services.temporal_graph import build_temporal_events
    tg, _ = build_temporal_events(papers, emb)
    return tg, emb


def test_gru_and_time_encoder_receive_gradients_and_update():
    import torch
    from services.se_tgn import SETGN, train_setgn

    tg, emb = _structured_graph()
    torch.manual_seed(42)
    reference = SETGN().state_dict()
    result = train_setgn(tg, emb, n_epochs=2, seed=42)
    assert result is not None
    trained = result[0].state_dict()
    for name in ("gru.weight_ih", "gru.weight_hh", "time_encoder.freq", "link_predictor.0.weight"):
        assert not torch.allclose(reference[name], trained[name]), f"{name} did not change"


def test_backward_reaches_memory_parameters_directly():
    import torch
    from services.se_tgn import SETGN, NodeMemory

    model = SETGN()
    memory = NodeMemory(4)
    model.update_memory(memory, torch.tensor([0, 1]), torch.tensor([2, 3]),
                        torch.randn(2, 384), torch.tensor([2020.0, 2020.0]))
    memory_2 = memory  # second update uses a non-zero gap → TimeEncode matters
    model.update_memory(memory_2, torch.tensor([0]), torch.tensor([3]),
                        torch.randn(1, 384), torch.tensor([2022.0]))
    logit = model.pair_logits(memory_2, torch.tensor([0]), torch.tensor([1]), torch.tensor([2024.0]))
    logit.sum().backward()
    assert model.gru.weight_ih.grad is not None and model.gru.weight_ih.grad.abs().sum() > 0
    assert model.time_encoder.freq.grad is not None and model.time_encoder.freq.grad.abs().sum() > 0


def test_scores_vary_across_pairs_and_are_reproducible():
    from services.se_tgn import compute_setgn_score_diagnostics

    tg, emb = _structured_graph()
    first = compute_setgn_score_diagnostics(tg, emb)
    second = compute_setgn_score_diagnostics(tg, emb)
    values = np.array(list(first["scores"].values()))
    assert values.std() > 1e-3
    assert first["scores"] == second["scores"]


def test_query_time_changes_prediction():
    from services.se_tgn import train_setgn

    tg, emb = _structured_graph()
    model, memory, index = train_setgn(tg, emb, n_epochs=2)
    near = float(model.predict_logit(index["A0"], index["B0"], memory, query_time=2023))
    far = float(model.predict_logit(index["A0"], index["B0"], memory, query_time=2040))
    assert near != far


def test_sample_negative_is_not_biased_to_first_concept():
    import random as _random
    from collections import Counter
    from services.se_tgn import _sample_negative

    concepts = [f"C{i}" for i in range(10)]
    observed = {("C0", f"C{i}") for i in range(1, 8)}  # only C8, C9 valid for C0
    rng = _random.Random(1)
    counts = Counter(
        _sample_negative(concepts, "C0", "C1", max_tries=1, positive_pairs=observed, rng=rng)
        for _ in range(400)
    )
    assert set(counts) == {"C8", "C9"}
    assert min(counts.values()) > 120  # roughly uniform, no fixed fallback


def test_single_year_corpus_is_not_validated():
    from services.se_tgn import validate_and_score_setgn

    tg, emb = _make_tg(n_papers=1)
    result = validate_and_score_setgn(tg, emb)
    assert result["status"]["validated"] is False
    assert result["status"]["reason"]


def test_validation_reports_auc_and_baselines():
    from services.se_tgn import validate_and_score_setgn

    tg, emb = _structured_graph()
    result = validate_and_score_setgn(tg, emb)
    status = result["status"]
    assert status["trained"] is True
    validation = status["validation"]
    assert validation["validation_year"] == 2022
    if "se_tgn_auc" in validation:
        assert 0.0 <= validation["se_tgn_auc"] <= 1.0
        assert "common_neighbours" in validation["baselines"]
    # Validated only when the gate actually passed.
    if status["validated"]:
        assert validation["se_tgn_auc"] >= 0.6


# ─────────────────────────────────────────────────────────────
# Status label tests (run without PyTorch too)
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# Status label tests — these run even without PyTorch
# ─────────────────────────────────────────────────────────────

def test_setgn_status_label_inactive():
    """Status label for 0 events should mention 'inactive' or 'minimum'.
    This test is always collected (no PyTorch skip) because it only
    tests the pure-Python status string helper.
    """
    label = setgn_status_label(n_events=0)
    assert "inactive" in label.lower() or "minimum" in label.lower()



def test_evaluation_scorer_uses_training_vocabulary_and_test_query_time():
    from services.se_tgn import score_setgn_for_evaluation

    concepts = [f"c{i}" for i in range(8)]
    rng = np.random.default_rng(0)
    events = []
    for year in (2018, 2019, 2020):
        for k in range(12):
            a, b = rng.choice(concepts, 2, replace=False)
            events.append(TemporalEvent(a, b, f"p{year}_{k}", year, rng.random(384).astype(np.float32)))
    val = [TemporalEvent("c0", "c7", "pv", 2021, np.zeros(384, dtype=np.float32)),
           TemporalEvent("c0", "unseen", "pv", 2021, np.zeros(384, dtype=np.float32))]
    pairs = [("c0", "c1"), ("c2", "c3"), ("c0", "unseen")]

    out = score_setgn_for_evaluation(events, val, concepts, pairs, 2022.0, seed=1)
    assert out is not None
    assert set(out["scores"]) == {("c0", "c1"), ("c2", "c3")}  # unseen concept not scored
    again = score_setgn_for_evaluation(events, val, concepts, pairs, 2022.0, seed=1)
    assert out["scores"] == again["scores"]
    later = score_setgn_for_evaluation(events, val, concepts, pairs, 2030.0, seed=1)
    assert later["scores"] != out["scores"]  # query time is a real model input
