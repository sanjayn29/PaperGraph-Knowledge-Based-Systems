"""
research_gap_detector.py
────────────────────────
Research Gap Detection Engine for PaperGraph.

Flags candidate pairs that look underexplored *within the uploaded corpus*:
semantically related, structurally important, but weakly or not directly
connected in these papers. A "corpus-level candidate gap" says nothing about
whether the relationship has been studied elsewhere in the literature.

ResearchGapScore (heuristic) = weighted average of the components that are
actually available, base weights:
    0.30 SemanticCompatibility   (requires embeddings)
    0.25 TemporalEmergence       (requires ≥ 2 distinct publication years)
    0.20 StructuralOpportunity   (requires both concepts in the graph)
    0.15 CrossDomainPotential    (requires both domains confidently classified)
    0.10 NoveltyPotential        (always available: 1 − co-occurrence/5)
Missing components are left out and the weights renormalised; no placeholder
values (e.g. 0.5) are substituted.
"""

from __future__ import annotations

import logging
from typing import Optional
import networkx as nx
import numpy as np

from services.domain_analyzer import get_domain_distance

logger = logging.getLogger(__name__)

# Configurable weights
WEIGHT_SEMANTIC = 0.30
WEIGHT_TEMPORAL = 0.25
WEIGHT_STRUCTURAL = 0.20
WEIGHT_CROSS_DOMAIN = 0.15
WEIGHT_NOVELTY = 0.10


def compute_temporal_emergence(
    concept_a: str,
    concept_b: str,
    temporal_graph,
) -> float:
    """
    Mean normalised recency of both concepts' events, in [0, 1]; None when
    it cannot be measured (fewer than two distinct years or concept absent).
    """
    if temporal_graph is None or temporal_graph.is_empty():
        return None

    min_yr, max_yr = temporal_graph.year_range()
    if min_yr is None or max_yr == min_yr:
        return None  # one publication year: emergence cannot be measured
    year_span = max_yr - min_yr

    # Find events for concept_a and concept_b
    events_a = [
        e.timestamp
        for e in temporal_graph.events
        if e.source_concept == concept_a or e.target_concept == concept_a
    ]
    events_b = [
        e.timestamp
        for e in temporal_graph.events
        if e.source_concept == concept_b or e.target_concept == concept_b
    ]

    if not events_a or not events_b:
        return None

    # Calculate average normalized timestamp (higher if in recent years)
    avg_a = (np.mean(events_a) - min_yr) / year_span
    avg_b = (np.mean(events_b) - min_yr) / year_span

    emergence = 0.5 * (avg_a + avg_b)
    return round(float(np.clip(emergence, 0.0, 1.0)), 4)


def compute_structural_opportunity(
    u: str,
    v: str,
    G: nx.Graph,
) -> float:
    """
    Evaluate structural opportunity: high if both nodes are individually well-connected
    or central, but share few or zero direct co-occurrences.
    """
    if not G.has_node(u) or not G.has_node(v):
        return None

    deg_u = G.degree(u)
    deg_v = G.degree(v)
    max_deg = max((d for _, d in G.degree()), default=1) or 1

    # Individual importance (normalized degree)
    importance = (deg_u + deg_v) / (2.0 * max_deg)

    # Edge directness penalty
    if G.has_edge(u, v):
        weight = G[u][v].get("weight", 1)
        # Low weight has higher gap opportunity than saturated edge
        edge_penalty = min(1.0, weight / 5.0)
    else:
        # No direct edge = high structural gap opportunity
        try:
            path_len = nx.shortest_path_length(G, u, v)
            edge_penalty = 0.1 if path_len == 2 else 0.0
        except nx.NetworkXNoPath:
            edge_penalty = 0.0

    opportunity = 0.6 * importance + 0.4 * (1.0 - edge_penalty)
    return round(float(np.clip(opportunity, 0.0, 1.0)), 4)


GAP_WEIGHTS = {
    "semantic": WEIGHT_SEMANTIC,
    "temporal": WEIGHT_TEMPORAL,
    "structural": WEIGHT_STRUCTURAL,
    "cross_domain": WEIGHT_CROSS_DOMAIN,
    "novelty": WEIGHT_NOVELTY,
}


def compute_research_gap_score(
    semantic_compatibility: Optional[float],
    temporal_emergence: Optional[float],
    structural_opportunity: Optional[float],
    cross_domain_potential: Optional[float],
    novelty_potential: Optional[float],
) -> Optional[float]:
    """Weighted average over the available components (None if none available)."""
    values = {
        "semantic": semantic_compatibility,
        "temporal": temporal_emergence,
        "structural": structural_opportunity,
        "cross_domain": cross_domain_potential,
        "novelty": novelty_potential,
    }
    present = {k: float(np.clip(v, 0.0, 1.0)) for k, v in values.items() if v is not None}
    if not present:
        return None
    total_w = sum(GAP_WEIGHTS[k] for k in present)
    score = sum(GAP_WEIGHTS[k] * v for k, v in present.items()) / total_w
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def _similarity_phrase(score: Optional[float]) -> str:
    if score is None:
        return "an unmeasured semantic relationship (embeddings unavailable)"
    if score >= 0.70:
        return f"high semantic similarity ({score:.2f})"
    if score >= 0.45:
        return f"moderate semantic similarity ({score:.2f})"
    return f"low semantic similarity ({score:.2f})"


def _generate_explanation(
    concept_a: str,
    concept_b: str,
    dom_a: str,
    dom_b: str,
    existing_conn: int,
    semantic_score: Optional[float],
    gap_score: float,
) -> str:
    """Rationale built only from measured values, with graded wording."""
    known = {"Unknown", "Uncertain", ""}
    if dom_a != dom_b and dom_a not in known and dom_b not in known:
        domain_str = f"They are classified (heuristically) into different domains: {dom_a} and {dom_b}."
    elif dom_a == dom_b and dom_a not in known:
        domain_str = f"Both are classified (heuristically) as {dom_a}."
    else:
        domain_str = "Their domains could not be classified confidently."

    if existing_conn == 0:
        conn_str = "never co-occur in a single uploaded paper"
    elif existing_conn == 1:
        conn_str = "co-occur in only 1 uploaded paper"
    else:
        conn_str = f"co-occur in {existing_conn} uploaded papers"

    return (
        f"'{concept_a}' and '{concept_b}' show {_similarity_phrase(semantic_score)} and {conn_str}. "
        f"{domain_str} Corpus-level candidate gap score {gap_score:.2f} (heuristic). "
        "This reflects only the uploaded papers; it is not evidence that the relationship "
        "is unexplored in the wider literature."
    )


def detect_research_gaps(
    candidates: list[dict],
    G: nx.Graph,
    temporal_graph=None,
    concept_domains: Optional[dict[str, dict]] = None,
    papers: Optional[list[dict]] = None,
    min_gap_score: float = 0.50,
    top_k: int = 15,
    domain_centroids: Optional[dict] = None,
) -> list[dict]:
    """
    Detect, score, and rank research gaps from candidate concept pairs.

    Returns
    -------
    List of research gap dictionaries sorted by gap_score descending.
    """
    gaps: list[dict] = []
    concept_domains = concept_domains or {}

    for idx, cand in enumerate(candidates):
        ca = cand.get("concept_a", "")
        cb = cand.get("concept_b", "")
        if not ca or not cb:
            continue

        # 1. Semantic compatibility (None when embeddings are unavailable)
        raw_sem = cand.get("semantic_similarity")
        semantic_sim = None if raw_sem is None else float(raw_sem)

        # 2. Temporal emergence
        temporal_score = compute_temporal_emergence(ca, cb, temporal_graph)

        # 3. Structural opportunity
        structural_score = compute_structural_opportunity(ca, cb, G)

        # 4. Cross-domain potential
        dom_a = concept_domains.get(ca, {}).get("domain", "Uncertain")
        dom_b = concept_domains.get(cb, {}).get("domain", "Uncertain")
        unknown = {"Unknown", "Uncertain", ""}
        cross_domain_pot = (
            None if dom_a in unknown or dom_b in unknown
            else get_domain_distance(dom_a, dom_b, domain_centroids)
        )

        # 5. Novelty potential (inversely related to direct co-occurrence weight)
        existing_conn = 0
        if G.has_edge(ca, cb):
            existing_conn = G[ca][cb].get("weight", 1)
        novelty_score = max(0.1, 1.0 - (existing_conn / 5.0))

        gap_score = compute_research_gap_score(
            semantic_compatibility=semantic_sim,
            temporal_emergence=temporal_score,
            structural_opportunity=structural_score,
            cross_domain_potential=cross_domain_pot,
            novelty_potential=novelty_score,
        )

        if gap_score is not None and gap_score >= min_gap_score:
            # Find supporting papers mentioning either or both
            supporting_papers = []
            if papers:
                for p in papers:
                    p_concepts = set(p.get("concepts", []))
                    if ca in p_concepts or cb in p_concepts:
                        supporting_papers.append({
                            "paper_id": p.get("paper_id", ""),
                            "title": p.get("title", "Untitled"),
                            "year": p.get("year"),
                            "contains": [c for c in (ca, cb) if c in p_concepts],
                        })

            explanation = _generate_explanation(
                ca, cb, dom_a, dom_b, existing_conn, semantic_sim, gap_score
            )

            status = "high_potential_candidate" if gap_score >= 0.75 else "candidate_gap"

            gaps.append({
                "gap_id": f"gap_{idx + 1:03d}",
                "concept_a": ca,
                "concept_b": cb,
                "domain_a": dom_a,
                "domain_b": dom_b,
                "gap_score": gap_score,
                "score_type": "heuristic",
                "scope": "corpus",
                "components_used": [k for k, v in (
                    ("semantic", semantic_sim), ("temporal", temporal_score),
                    ("structural", structural_score), ("cross_domain", cross_domain_pot),
                    ("novelty", novelty_score)) if v is not None],
                "semantic_score": _r(semantic_sim),
                "temporal_score": _r(temporal_score),
                "structural_score": _r(structural_score),
                "cross_domain_score": _r(cross_domain_pot),
                "novelty_score": _r(novelty_score),
                "existing_connections": existing_conn,
                "supporting_papers": supporting_papers[:5],
                "explanation": explanation,
                "status": status,
            })

    gaps.sort(key=lambda x: x["gap_score"], reverse=True)
    return gaps[:top_k]


def _r(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 4)
