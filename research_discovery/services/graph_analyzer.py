"""
graph_analyzer.py
─────────────────
Generates and scores candidate concept-pair connections from the knowledge graph.

Scoring
───────
The candidate score formula is defined in ``services.scoring`` (single source
of truth). Signals: graph score (heuristic), semantic similarity (heuristic),
SE-TGN and GCN scores (learned, used only after passing validation). Weights
are renormalised over the signals that are actually usable for this analysis.
The result is an uncalibrated ranking score, not a probability.

graph_score = 0.45 × mean degree centrality + 0.30 × max betweenness
            + 0.25 × (1 − edge weight / max edge weight)
i.e. high for structurally important concepts that are weakly or not yet
directly connected.

Trivial pairs
─────────────
Pairs whose concepts are lexical variants of each other (same singular tokens,
one contained in the other, string similarity ≥ 0.85) or near-synonyms
(embedding cosine ≥ 0.90) are excluded: "Large Language Model + With Large
Language Model" and "End-User + End-Users" are not research relationships.
"""

from __future__ import annotations

import logging
from difflib import SequenceMatcher
from itertools import combinations
from typing import Optional

import networkx as nx
import numpy as np

from services.scoring import combine, resolve_active_signals
from utils.text_utils import concept_tokens

logger = logging.getLogger(__name__)

NEAR_DUPLICATE_STRING_RATIO = 0.85
NEAR_DUPLICATE_COSINE = 0.90


def _same_stem(short: str, long: str) -> bool:
    """'agent'/'agentic', 'model'/'modeling' (prefix) or 'gpt'/'instructgpt' (suffix)."""
    if short == long:
        return True
    if len(short) >= 4 and long.startswith(short) and len(long) - len(short) <= 5:
        return True
    return len(short) >= 3 and long.endswith(short) and len(long) - len(short) >= 3


def _shared_stem_single_terms(tokens_a: list[str], tokens_b: list[str]) -> bool:
    """Two single terms that share a long prefix ('selfcheckgpt'/'selfchecknli',
    'selfcheck' variants)."""
    if len(tokens_a) != 1 or len(tokens_b) != 1:
        return False
    a, b = tokens_a[0], tokens_b[0]
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= 6 and n >= 0.6 * min(len(a), len(b))


def _morphological_variant(tokens_a: list[str], tokens_b: list[str]) -> bool:
    """Every token of the shorter concept shares a stem with a token of the other."""
    small, large = (tokens_a, tokens_b) if len(tokens_a) <= len(tokens_b) else (tokens_b, tokens_a)
    return all(
        any(_same_stem(*sorted((t, u), key=len)) for u in large)
        for t in small
    )


def trivial_pair_reason(
    concept_a: str,
    concept_b: str,
    concept_embeddings: Optional[dict[str, np.ndarray]] = None,
) -> Optional[str]:
    """Return why a pair is a trivial (non-)relationship, or None if it is not."""
    tokens_a = concept_tokens(concept_a)
    tokens_b = concept_tokens(concept_b)
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return "empty concept"
    if tokens_a == tokens_b:
        return "same concept after normalisation"
    if set_a <= set_b or set_b <= set_a:
        return "one concept is contained in the other"
    if _morphological_variant(tokens_a, tokens_b) or _shared_stem_single_terms(tokens_a, tokens_b):
        return "morphological variant (e.g. agent / agentic, GPT / InstructGPT)"
    if SequenceMatcher(None, " ".join(tokens_a), " ".join(tokens_b)).ratio() >= NEAR_DUPLICATE_STRING_RATIO:
        return "near-identical spelling"
    if concept_embeddings:
        ea, eb = concept_embeddings.get(concept_a), concept_embeddings.get(concept_b)
        if ea is not None and eb is not None:
            na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
            if na > 1e-8 and nb > 1e-8 and float(np.dot(ea, eb) / (na * nb)) >= NEAR_DUPLICATE_COSINE:
                return "near-synonyms (embedding cosine ≥ 0.90)"
    return None


def compute_centralities(G: nx.Graph) -> dict[str, dict[str, float]]:
    """
    Compute normalized degree and betweenness centrality for all nodes.

    Returns
    -------
    dict with keys 'degree' and 'betweenness', each mapping node → float in [0, 1]
    """
    if G.number_of_nodes() == 0:
        return {"degree": {}, "betweenness": {}}

    degree_centrality = nx.degree_centrality(G)

    # Betweenness is expensive for large graphs; use approximate version if needed
    n = G.number_of_nodes()
    if n > 200:
        # Approximate betweenness with k samples
        k = min(100, n)
        betweenness = nx.betweenness_centrality(G, k=k, normalized=True, seed=42)
    else:
        betweenness = nx.betweenness_centrality(G, normalized=True)

    return {"degree": degree_centrality, "betweenness": betweenness}


def _graph_score_for_pair(
    node_a: str,
    node_b: str,
    G: nx.Graph,
    centralities: dict[str, dict[str, float]],
    max_edge_weight: float,
) -> float:
    """
    Compute a graph_score in [0, 1] for a concept pair (node_a, node_b).

    High score when:
    - Both concepts are central in the graph (appear in many papers)
    - The direct edge between them is WEAK or absent (= potentially underexplored)
    - At least one concept bridges multiple clusters (high betweenness)

    Formula:
        centrality_score = mean(degree_a, degree_b)
        bridge_score     = max(betweenness_a, betweenness_b)
        novelty_bonus    = 1 - (edge_weight / max_edge_weight)  [0 if no edge]
        graph_score      = 0.45 * centrality + 0.30 * bridge + 0.25 * novelty_bonus
    """
    deg = centralities["degree"]
    bet = centralities["betweenness"]

    centrality_score = (deg.get(node_a, 0.0) + deg.get(node_b, 0.0)) / 2.0
    bridge_score = max(bet.get(node_a, 0.0), bet.get(node_b, 0.0))

    if G.has_edge(node_a, node_b):
        edge_weight = G[node_a][node_b].get("weight", 1)
        novelty_bonus = 1.0 - (edge_weight / max_edge_weight) if max_edge_weight > 0 else 0.0
    else:
        # No direct edge → maximum novelty bonus
        novelty_bonus = 1.0

    score = 0.45 * centrality_score + 0.30 * bridge_score + 0.25 * novelty_bonus
    return float(np.clip(score, 0.0, 1.0))


def _cosine(emb_a, emb_b) -> float:
    if emb_a is None or emb_b is None:
        return 0.0
    na, nb = np.linalg.norm(emb_a), np.linalg.norm(emb_b)
    return float(np.dot(emb_a, emb_b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def rank_candidates_with_scoring(
    G: nx.Graph,
    concept_embeddings: dict[str, np.ndarray],
    gnn_scores: Optional[dict[tuple[str, str], float]] = None,
    setgn_scores: Optional[dict[tuple[str, str], float]] = None,
    prediction_time: Optional[int] = None,
    top_k: int = 20,
    exclude_strong_edges: bool = True,
    strong_edge_threshold: int = 3,
    model_status: Optional[dict[str, dict]] = None,
) -> tuple[list[dict], dict, dict]:
    """
    Score all non-trivial concept pairs and return (top_k candidates, scoring
    configuration, exclusion counts).

    ``model_status`` holds {"setgn": {"validated": bool, "reason": str}, "gcn": {...}};
    learned scores only enter the ranking when validated.
    """
    nodes = sorted(G.nodes())
    excluded = {"strong_edge": 0, "trivial": 0, "trivial_examples": []}
    if len(nodes) < 2:
        logger.warning("Graph has fewer than 2 nodes — no candidates can be generated.")
        return [], resolve_active_signals({}, model_status), excluded

    centralities = compute_centralities(G)
    edge_weights = [G[u][v].get("weight", 1) for u, v in G.edges()]
    max_edge_weight = max(edge_weights) if edge_weights else 1.0

    rows: list[dict] = []
    for node_a, node_b in combinations(nodes, 2):
        if exclude_strong_edges and G.has_edge(node_a, node_b) \
                and G[node_a][node_b].get("weight", 0) >= strong_edge_threshold:
            excluded["strong_edge"] += 1
            continue
        reason = trivial_pair_reason(node_a, node_b, concept_embeddings)
        if reason:
            excluded["trivial"] += 1
            if len(excluded["trivial_examples"]) < 10:
                excluded["trivial_examples"].append({"pair": f"{node_a} + {node_b}", "reason": reason})
            continue
        key = (node_a, node_b)
        rows.append({
            "concept_a": node_a,
            "concept_b": node_b,
            "graph": _graph_score_for_pair(node_a, node_b, G, centralities, max_edge_weight),
            "semantic": (_cosine(concept_embeddings.get(node_a), concept_embeddings.get(node_b))
                         if concept_embeddings else None),
            "setgn": setgn_scores.get(key) if setgn_scores else None,
            "gcn": gnn_scores.get(key) if gnn_scores else None,
        })

    signal_values = {
        name: ([r[name] for r in rows] if any(r[name] is not None for r in rows) else None)
        for name in ("graph", "semantic", "setgn", "gcn")
    }
    scoring = resolve_active_signals(signal_values, model_status)
    active = scoring["weights"]
    setgn_used = "setgn" in active
    gcn_used = "gcn" in active

    candidates: list[dict] = []
    for r in rows:
        score = combine({k: r[k] for k in ("graph", "semantic", "setgn", "gcn")}, scoring)
        candidates.append({
            "connection": f"{r['concept_a']} + {r['concept_b']}",
            "concept_a": r["concept_a"],
            "concept_b": r["concept_b"],
            "graph_score": round(r["graph"], 4),
            "semantic_similarity": None if r["semantic"] is None else round(r["semantic"], 4),
            "setgn_score": None if r["setgn"] is None else round(float(r["setgn"]), 4),
            "gnn_score": None if r["gcn"] is None else round(float(r["gcn"]), 4),
            "candidate_score": round(score, 4),
            "score_type": scoring["score_type"],
            "ranking_formula": scoring["formula"],
            "setgn_active": setgn_used,
            "gnn_active": gcn_used,
            "signals_used": sorted(active),
            "prediction_time": prediction_time if setgn_used else None,
        })

    candidates.sort(key=lambda c: (-c["candidate_score"], c["connection"]))
    return candidates[:top_k], scoring, excluded


def rank_candidates(
    G: nx.Graph,
    concept_embeddings: dict[str, np.ndarray],
    gnn_scores: Optional[dict[tuple[str, str], float]] = None,
    setgn_scores: Optional[dict[tuple[str, str], float]] = None,
    prediction_time: Optional[int] = None,
    top_k: int = 20,
    exclude_strong_edges: bool = True,
    strong_edge_threshold: int = 3,
    model_status: Optional[dict[str, dict]] = None,
) -> list[dict]:
    """Top-k candidates only (see rank_candidates_with_scoring)."""
    candidates, _, _ = rank_candidates_with_scoring(
        G, concept_embeddings, gnn_scores, setgn_scores, prediction_time,
        top_k, exclude_strong_edges, strong_edge_threshold, model_status,
    )
    return candidates


def get_candidate_context(
    candidate: dict,
    G: nx.Graph,
    papers: list[dict],
) -> str:
    """
    Build a context string for the LLM evaluation stage.
    Summarizes what the graph knows about this candidate pair.
    """
    node_a = candidate["concept_a"]
    node_b = candidate["concept_b"]

    # Papers that mention each concept
    papers_a = [
        p["title"] or p["filename"]
        for p in papers
        if node_a in p.get("concepts", [])
    ]
    papers_b = [
        p["title"] or p["filename"]
        for p in papers
        if node_b in p.get("concepts", [])
    ]

    # Shared papers
    ids_a = set(p["paper_id"] for p in papers if node_a in p.get("concepts", []))
    ids_b = set(p["paper_id"] for p in papers if node_b in p.get("concepts", []))
    shared_ids = ids_a & ids_b
    shared_papers = [
        p["title"] or p["filename"]
        for p in papers
        if p["paper_id"] in shared_ids
    ]

    edge_info = ""
    if G.has_edge(node_a, node_b):
        w = G[node_a][node_b].get("weight", 0)
        edge_info = f"They co-occur directly in {w} paper(s)."
    else:
        edge_info = "They do NOT directly co-occur in any single paper."

    context = (
        f"Concept A: '{node_a}' — mentioned in {len(papers_a)} paper(s): "
        f"{', '.join(papers_a[:3])}{'...' if len(papers_a) > 3 else ''}.\n"
        f"Concept B: '{node_b}' — mentioned in {len(papers_b)} paper(s): "
        f"{', '.join(papers_b[:3])}{'...' if len(papers_b) > 3 else ''}.\n"
        f"Shared papers: {', '.join(shared_papers) if shared_papers else 'None'}.\n"
        f"{edge_info}\n"
        f"Graph score (heuristic): {candidate['graph_score']:.3f}. "
        f"Semantic similarity: {_fmt(candidate.get('semantic_similarity'))}."
    )
    return context


def _fmt(value) -> str:
    return "unavailable" if value is None else f"{float(value):.3f}"
