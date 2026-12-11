"""
provenance.py
─────────────
Evidence & Provenance Tracking Engine for PaperGraph.

Links every candidate to the uploaded papers that mention its concepts, the
graph topology, temporal events and the model signals that were used.

Evidence excerpts are copied verbatim from the extracted text (at most 300
characters) and only when the concept actually occurs in that sentence; each
supporting paper carries ``excerpt_verified``. Set PAPERGRAPH_STORE_EXCERPTS=0
to omit excerpts.

Evidence strength describes how much the *corpus* says about the pair, using
only paper/graph evidence (never the model's own candidate score):
  HIGH         both concepts co-occur in ≥ 2 papers
  MEDIUM       they co-occur in 1 paper, or they share a neighbouring concept
  EXPLORATORY  no co-occurrence and no shared neighbour
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional
import networkx as nx

logger = logging.getLogger(__name__)


_NO_EVIDENCE = "Evidence not available from extracted corpus."
_EXCERPT_LIMIT = 300


def _store_excerpts() -> bool:
    return os.getenv("PAPERGRAPH_STORE_EXCERPTS", "1").strip().lower() not in {"0", "false", "no"}


def _concept_pattern(concept: str) -> re.Pattern:
    # Match the concept or its simple plural, case-insensitively, on word boundaries.
    words = [re.escape(w) for w in re.split(r"[\s\-]+", concept.strip()) if w]
    body = r"[\s\-]+".join(words)
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?:e?s)?(?![A-Za-z0-9])", re.IGNORECASE)


def _evidence_excerpt(paper: dict, concepts: list[str]) -> str:
    """Verbatim sentence (≤300 chars) that mentions a concept, or an explicit absence marker."""
    text = str(paper.get("full_text", ""))
    if not text or not _store_excerpts():
        return _NO_EVIDENCE
    patterns = [_concept_pattern(c) for c in concepts if c]
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    # Prefer a sentence mentioning every concept, then any concept.
    for need_all in (True, False):
        for segment in sentences:
            flat = re.sub(r"\s+", " ", segment).strip()
            hits = [bool(p.search(flat)) for p in patterns]
            if (all(hits) if need_all else any(hits)) and flat:
                return flat[:_EXCERPT_LIMIT]
    return _NO_EVIDENCE


def verify_excerpt(excerpt: str, full_text: str) -> bool:
    """True if the excerpt occurs verbatim (whitespace-normalised) in the source text."""
    if not excerpt or excerpt == _NO_EVIDENCE or not full_text:
        return False
    flat = re.sub(r"\s+", " ", full_text)
    return excerpt.rstrip("…") in flat


def _excerpt_fields(paper: dict, concepts: list[str]) -> dict:
    excerpt = _evidence_excerpt(paper, concepts)
    return {
        "evidence_excerpt": excerpt,
        "excerpt_verified": verify_excerpt(excerpt, str(paper.get("full_text", ""))),
    }


def build_candidate_provenance(
    candidate: dict,
    G: nx.Graph,
    papers: list[dict],
    temporal_graph=None,
    research_gaps: Optional[list[dict]] = None,
) -> dict:
    """
    Construct a structured provenance record for a single candidate connection.

    Parameters
    ----------
    candidate     : candidate dict with 'concept_a', 'concept_b', and model scores
    G             : NetworkX knowledge graph
    papers        : list of paper dicts
    temporal_graph: optional TemporalGraph object
    research_gaps : optional list of detected research gaps

    Returns
    -------
    Provenance dictionary with full traceability evidence.
    """
    ca = candidate.get("concept_a", "")
    cb = candidate.get("concept_b", "")

    # 1. Paper-level evidence
    supporting_papers: list[dict] = []
    direct_papers: list[str] = []
    ca_papers: list[str] = []
    cb_papers: list[str] = []

    for p in papers:
        pid = p.get("paper_id", "")
        title = p.get("title", "Untitled")
        year = p.get("year")
        p_concepts = set(p.get("concepts", []))

        has_a = ca in p_concepts
        has_b = cb in p_concepts

        if has_a and has_b:
            direct_papers.append(title)
            supporting_papers.append({
                "paper_id": pid,
                "title": title,
                "year": year,
                "authors": p.get("authors", []),
                "evidence_type": "direct_cooccurrence",
                "matched_concepts": [ca, cb],
                **_excerpt_fields(p, [ca, cb]),
            })
        elif has_a:
            ca_papers.append(title)
            supporting_papers.append({
                "paper_id": pid,
                "title": title,
                "year": year,
                "authors": p.get("authors", []),
                "evidence_type": "concept_a_context",
                "matched_concepts": [ca],
                **_excerpt_fields(p, [ca]),
            })
        elif has_b:
            cb_papers.append(title)
            supporting_papers.append({
                "paper_id": pid,
                "title": title,
                "year": year,
                "authors": p.get("authors", []),
                "evidence_type": "concept_b_context",
                "matched_concepts": [cb],
                **_excerpt_fields(p, [cb]),
            })

    # 2. Graph topology evidence
    graph_evidence: dict = {
        "concept_a_degree": G.degree(ca) if G.has_node(ca) else 0,
        "concept_b_degree": G.degree(cb) if G.has_node(cb) else 0,
        "direct_edge": G.has_edge(ca, cb),
        "cooccurrence_weight": G[ca][cb].get("weight", 0) if G.has_edge(ca, cb) else 0,
        "common_neighbors": [],
        "shortest_path_length": None,
    }

    if G.has_node(ca) and G.has_node(cb):
        try:
            graph_evidence["common_neighbors"] = list(nx.common_neighbors(G, ca, cb))[:8]
        except Exception:
            pass

        try:
            graph_evidence["shortest_path_length"] = nx.shortest_path_length(G, ca, cb)
        except nx.NetworkXNoPath:
            graph_evidence["shortest_path_length"] = "No path"

    # 3. Temporal event evidence
    temporal_evidence: dict = {
        "concept_a_events": 0,
        "concept_b_events": 0,
        "first_seen_year_a": None,
        "first_seen_year_b": None,
        "shared_event_years": [],
    }

    if temporal_graph and not temporal_graph.is_empty():
        years_a = [
            e.timestamp
            for e in temporal_graph.events
            if e.source_concept == ca or e.target_concept == ca
        ]
        years_b = [
            e.timestamp
            for e in temporal_graph.events
            if e.source_concept == cb or e.target_concept == cb
        ]

        if years_a:
            temporal_evidence["concept_a_events"] = len(years_a)
            temporal_evidence["first_seen_year_a"] = min(years_a)
        if years_b:
            temporal_evidence["concept_b_events"] = len(years_b)
            temporal_evidence["first_seen_year_b"] = min(years_b)

        shared_years = [
            e.timestamp for e in temporal_graph.events
            if (e.source_concept == ca and e.target_concept == cb)
            or (e.source_concept == cb and e.target_concept == ca)
        ]
        temporal_evidence["shared_event_years"] = sorted(list(set(shared_years)))

    # 4. Model scores summary
    model_scores: dict = {
        "candidate_score": candidate.get("candidate_score"),
        "score_type": candidate.get("score_type", "uncalibrated_ranking_score"),
        "semantic_similarity": candidate.get("semantic_similarity"),
        "graph_score": candidate.get("graph_score"),
        "setgn_score": candidate.get("setgn_score"),
        "setgn_used_in_ranking": bool(candidate.get("setgn_active")),
        "gnn_score": candidate.get("gnn_score"),
        "gnn_used_in_ranking": bool(candidate.get("gnn_active")),
        "signals_used": candidate.get("signals_used", []),
    }

    # Match research gap score if available
    gap_info = None
    if research_gaps:
        for g in research_gaps:
            if (g["concept_a"] == ca and g["concept_b"] == cb) or (g["concept_a"] == cb and g["concept_b"] == ca):
                gap_info = g
                break
    if gap_info:
        model_scores["research_gap_score"] = gap_info.get("gap_score")

    # 5. Evidence strength from corpus evidence only (not from model scores)
    if len(direct_papers) >= 2:
        strength = "HIGH"
        basis = f"Both concepts co-occur in {len(direct_papers)} uploaded papers."
    elif len(direct_papers) == 1:
        strength = "MEDIUM"
        basis = "Both concepts co-occur in 1 uploaded paper."
    elif graph_evidence["common_neighbors"]:
        strength = "MEDIUM"
        basis = "No co-occurrence, but the concepts share neighbouring concepts in the graph."
    else:
        strength = "EXPLORATORY"
        basis = "No co-occurrence and no shared neighbouring concept in the uploaded papers."

    # 6. Traceability narrative summary
    narrative_points = []
    if direct_papers:
        narrative_points.append(
            f"Supported directly in {len(direct_papers)} paper(s): {', '.join(direct_papers[:2])}"
        )
    else:
        if supporting_papers or temporal_evidence["concept_a_events"] or temporal_evidence["concept_b_events"]:
            narrative_points.append(
                f"Indirect connection across the uploaded corpus (shortest path: "
                f"{graph_evidence['shortest_path_length']})"
            )
        else:
            narrative_points.append("Evidence not available from the extracted corpus.")

    if graph_evidence["common_neighbors"]:
        narrative_points.append(
            f"Bridged via common concepts: {', '.join(graph_evidence['common_neighbors'][:3])}"
        )

    if candidate.get("setgn_active") and candidate.get("setgn_score") is not None:
        narrative_points.append(
            f"SE-TGN temporal score (validated, uncalibrated): {candidate['setgn_score']:.3f}"
        )

    if candidate.get("semantic_similarity") is not None:
        narrative_points.append(
            f"Semantic embedding similarity: {candidate['semantic_similarity']:.3f}"
        )

    return {
        "candidate": f"{ca} + {cb}",
        "concept_a": ca,
        "concept_b": cb,
        "evidence_strength": strength,
        "evidence_basis": basis,
        "supporting_papers": supporting_papers,
        "graph_evidence": graph_evidence,
        "temporal_evidence": temporal_evidence,
        "semantic_evidence": {
            "similarity": candidate.get("semantic_similarity"),
            "embedding_dimension": 384,
            "metric": "Cosine Similarity",
        },
        "model_scores": model_scores,
        "narrative_points": narrative_points,
    }


def compile_all_provenance(
    candidates: list[dict],
    G: nx.Graph,
    papers: list[dict],
    temporal_graph=None,
    research_gaps: Optional[list[dict]] = None,
) -> dict[str, dict]:
    """
    Compile provenance records for all candidates.

    Returns
    -------
    { "concept_a + concept_b": provenance_dict }
    """
    provenance_map: dict[str, dict] = {}
    for cand in candidates:
        key = f"{cand.get('concept_a', '')} + {cand.get('concept_b', '')}"
        prov = build_candidate_provenance(cand, G, papers, temporal_graph, research_gaps)
        provenance_map[key] = prov

    return provenance_map
