"""
scoring.py
──────────
Single source of truth for how candidate concept pairs are scored.

candidate_score is a weighted average of the *active* signals, with the base
weights below renormalised to sum to 1 over the signals that are available,
valid and (for learned models) validated:

    signal     kind        base weight   enters the ranking when …
    graph      heuristic   0.40          scores are not constant
    semantic   heuristic   0.30          embeddings exist and scores are not constant
    setgn      learned     0.30          SE-TGN passed chronological validation
    gcn        learned     0.20          the GCN passed held-out-edge validation

The result is an uncalibrated ranking score in [0, 1]. It is NOT a
probability and is never described as one. The exact formula and the reason
each signal was included or excluded are stored with every analysis
(``result["scoring"]``) so historical records display the configuration that
was actually used (audit findings CQ-02, BUG-19, HAL-03).
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

SCORING_VERSION = "2.0"

BASE_WEIGHTS: dict[str, float] = {
    "graph": 0.40,
    "semantic": 0.30,
    "setgn": 0.30,
    "gcn": 0.20,
}

SIGNAL_LABELS: dict[str, str] = {
    "graph": "graph score (heuristic)",
    "semantic": "semantic similarity (heuristic)",
    "setgn": "SE-TGN temporal score (learned)",
    "gcn": "GCN link score (learned)",
}

SIGNAL_KINDS: dict[str, str] = {
    "graph": "heuristic",
    "semantic": "heuristic",
    "setgn": "learned",
    "gcn": "learned",
}

GRAPH_SCORE_FORMULA = (
    "graph_score = 0.45 × mean degree centrality + 0.30 × max betweenness "
    "+ 0.25 × (1 − edge weight / max edge weight)"
)
SCORE_TYPE = "uncalibrated_ranking_score"
CONSTANT_STD = 1e-4


def signal_check(values: Optional[Iterable[Optional[float]]]) -> tuple[bool, str]:
    """Return (usable, reason) for a collection of signal values."""
    if values is None:
        return False, "not computed"
    arr = np.array([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return False, "no values"
    if not np.all(np.isfinite(arr)):
        return False, "contains non-finite values"
    if arr.std() < CONSTANT_STD:
        return False, f"constant across pairs (std {arr.std():.1e}) — carries no ranking information"
    return True, "ok"


def resolve_active_signals(
    signal_values: dict[str, Optional[list[float]]],
    model_status: Optional[dict[str, dict]] = None,
) -> dict:
    """
    Decide which signals enter the ranking and compute normalised weights.

    Parameters
    ----------
    signal_values : {signal → list of values over the candidate universe, or None}
    model_status  : {"setgn": {"validated": bool, "reason": str}, "gcn": {...}}

    Returns a scoring configuration dict (stored with the analysis).
    """
    model_status = model_status or {}
    signals: dict[str, dict] = {}
    for name, base in BASE_WEIGHTS.items():
        usable, reason = signal_check(signal_values.get(name))
        if usable and SIGNAL_KINDS[name] == "learned":
            status = model_status.get(name) or {}
            if not status.get("validated"):
                usable = False
                reason = status.get("reason") or "model not validated"
        signals[name] = {
            "label": SIGNAL_LABELS[name],
            "kind": SIGNAL_KINDS[name],
            "base_weight": base,
            "active": usable,
            "reason": "included" if usable else reason,
        }

    total = sum(s["base_weight"] for s in signals.values() if s["active"])
    for s in signals.values():
        s["weight"] = round(s["base_weight"] / total, 4) if s["active"] and total > 0 else 0.0

    active = [n for n, s in signals.items() if s["active"]]
    formula = " + ".join(f"{signals[n]['weight']:.2f} × {n}" for n in active) or "no usable signals"
    return {
        "version": SCORING_VERSION,
        "score_type": SCORE_TYPE,
        "formula": f"candidate_score = {formula}",
        "graph_score_formula": GRAPH_SCORE_FORMULA,
        "weights": {n: signals[n]["weight"] for n in active},
        "signals": signals,
        "note": (
            "candidate_score is an uncalibrated ranking score in [0, 1], not a probability. "
            "Learned signals are used only after passing validation on held-out data."
        ),
    }


def combine(values: dict[str, Optional[float]], scoring: dict) -> float:
    """Weighted combination of one pair's signal values using a scoring config."""
    total = 0.0
    for name, weight in scoring["weights"].items():
        value = values.get(name)
        total += weight * float(value if value is not None else 0.0)
    return float(np.clip(total, 0.0, 1.0))


def legacy_scoring_from_record(record: dict) -> dict:
    """
    Describe the formula used by records created before scoring v2 from the
    flags those records stored (no server-environment lookups).
    """
    candidates = record.get("candidates") or []
    setgn = any(c.get("setgn_active") for c in candidates)
    gcn = any(c.get("gnn_active") for c in candidates)
    if setgn:
        formula = "candidate_score = 0.50 × setgn + 0.30 × graph + 0.20 × semantic"
    elif gcn:
        formula = "candidate_score = 0.40 × graph + 0.30 × semantic + 0.30 × gcn"
    else:
        formula = "candidate_score = 0.57 × graph + 0.43 × semantic"
    return {
        "version": "1.x (legacy record)",
        "score_type": SCORE_TYPE,
        "formula": formula,
        "graph_score_formula": GRAPH_SCORE_FORMULA,
        "weights": {},
        "signals": {},
        "note": (
            "This analysis was created before signal validation existed. Its SE-TGN and GCN "
            "scores were not validated (the audit found SE-TGN memory untrained and the GCN "
            "untrained), so treat its ranking as unvalidated."
        ),
    }
