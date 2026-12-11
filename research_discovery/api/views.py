"""
views.py
────────
Shape stored analysis results into per-page API responses.

These functions only select, re-key and count values that the existing
services already produced. They do not compute any research scores. Where
a page needs a service (graph construction, personalized ranking, research
assistant), the existing service function is called unchanged.

Older history records may lack newer keys (research_gaps, provenance, …);
every view therefore treats missing sections as empty.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from itertools import combinations
from typing import Any, Optional

from api.serialization import to_jsonable

logger = logging.getLogger(__name__)

ACADEMIC_DISCLAIMER = (
    "This system identifies potentially interesting relationships within the uploaded research "
    "papers. It does not prove that a relationship is scientifically novel or that the generated "
    "research direction is experimentally validated. Results are exploratory and should be treated "
    "as candidate directions for human expert review."
)

# The four quick queries shown by app.py (services.research_assistant.PRESET_QUESTIONS keys).
ASSISTANT_PRESETS = [
    ("why_recommended", "Why recommended?"),
    ("supporting_papers", "Supporting papers?"),
    ("why_gap", "Why is this a gap?"),
    ("research_questions", "Research questions?"),
]

# The four feedback buttons shown by app.py.
FEEDBACK_OPTIONS = [
    ("interesting", "Useful"),
    ("highly_relevant", "High Value"),
    ("not_relevant", "Irrelevant"),
    ("saved", "Save"),
]

ASSISTANT_GREETING = (
    "Hello! I am your PaperGraph Research Assistant. Ask me anything about your uploaded corpus, "
    "top recommendations, research gaps, or experimental methodologies."
)


# ─────────────────────────────────────────────────────────────
# System status (sidebar status badges in app.py)
# ─────────────────────────────────────────────────────────────


def system_status() -> dict:
    from services.embeddings import is_available as emb_available
    from services.evaluator import SKLEARN_AVAILABLE
    from services.gnn_model import GNN_AVAILABLE
    from services.llm_service import GENAI_AVAILABLE, _DEFAULT_MODEL, llm_status_label
    from services.pdf_processor import FITZ_AVAILABLE
    from services.se_tgn import SETGN_AVAILABLE

    llm_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "se_tgn": bool(SETGN_AVAILABLE),
        "gcn": bool(GNN_AVAILABLE),
        "embeddings": bool(emb_available()),
        "llm": bool(llm_key and GENAI_AVAILABLE),
        "llm_key_configured": llm_key,  # boolean only — the key never leaves the backend
        "genai_installed": bool(GENAI_AVAILABLE),
        "llm_model": _DEFAULT_MODEL,
        "llm_label": llm_status_label(),
        "sklearn": bool(SKLEARN_AVAILABLE),
        "pdf_processing": bool(FITZ_AVAILABLE),
    }


def domain_names() -> list[str]:
    from services.domain_analyzer import DOMAINS

    return list(DOMAINS.keys())


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def _candidates(record: dict) -> list[dict]:
    """Candidates without the embedded provenance copy (served separately)."""
    out = []
    for i, cand in enumerate(record.get("candidates", []) or []):
        item = {k: v for k, v in cand.items() if k != "evidence"}
        # app.py fallback id for records that predate candidate_id.
        item.setdefault("candidate_id", f"cand_{i + 1:03d}")
        item.setdefault("rank", i + 1)
        out.append(item)
    return out


def _paper_index(record: dict) -> dict[str, dict]:
    return {p.get("paper_id"): p for p in record.get("papers", []) or [] if p.get("paper_id")}


def _paper_ref(paper: dict) -> dict:
    return {
        "paper_id": paper.get("paper_id"),
        "title": paper.get("title") or paper.get("filename"),
        "year": paper.get("year"),
        "authors": paper.get("authors", []),
        "filename": paper.get("filename"),
    }


def _domain_distribution(concept_domains: dict) -> list[dict]:
    counts: dict[str, int] = {}
    for info in (concept_domains or {}).values():
        domain = (info or {}).get("domain") or "Unknown"
        counts[domain] = counts.get(domain, 0) + 1
    return [
        {"domain": d, "count": c}
        for d, c in sorted(counts.items(), key=lambda item: item[1], reverse=True)
    ]


def _setgn_active(record: dict) -> bool:
    return any(c.get("setgn_active") for c in record.get("candidates", []) or [])


def _gcn_active(record: dict) -> bool:
    return any(c.get("gnn_active") for c in record.get("candidates", []) or [])


def scoring_for(record: dict) -> dict:
    """The scoring configuration stored with the analysis (legacy records: derived)."""
    from services.scoring import legacy_scoring_from_record

    scoring = record.get("scoring")
    return scoring if scoring else legacy_scoring_from_record(record)


def _model_summary(record: dict) -> dict:
    """Short per-model status (validated / reason) for the UI."""
    out = {}
    for name, status in (record.get("model_status") or {}).items():
        status = status or {}
        out[name] = {
            "available": bool(status.get("available")),
            "trained": bool(status.get("trained")),
            "validated": bool(status.get("validated")),
            "reason": status.get("reason", ""),
            "validation": status.get("validation"),
        }
    return out


# ─────────────────────────────────────────────────────────────
# Overview / dashboard
# ─────────────────────────────────────────────────────────────


def overview(record: dict) -> dict:
    tsum = record.get("temporal_summary", {}) or {}
    evaluation = record.get("evaluation", {}) or {}
    candidates = _candidates(record)
    research_gaps = record.get("research_gaps", []) or []
    return {
        "analysis_id": record.get("analysis_id"),
        "created_at": record.get("created_at"),
        "paper_count": record.get("paper_count", 0),
        "concept_count": record.get("concept_count", 0),
        "relationship_count": record.get("relationship_count", 0),
        "graph_summary": record.get("graph_summary", {}) or {},
        "temporal_summary": tsum,
        "analysis_mode": record.get("analysis_mode", "Lightweight Graph Analysis"),
        "schema_version": record.get("schema_version", 1),
        "llm_available": bool(record.get("llm_available")),
        "llm_used": bool(record.get("llm_used")),
        "setgn_active": _setgn_active(record),
        "gcn_active": _gcn_active(record),
        "scoring": scoring_for(record),
        "model_status": _model_summary(record),
        "stage_status": record.get("stage_status") or {},
        "evaluation_available": bool(evaluation.get("sufficient_data")),
        "candidate_count": len(candidates),
        "research_gap_count": len(research_gaps),
        "high_potential_gap_count": sum(1 for g in research_gaps if g.get("status") == "high_potential_candidate"),
        "cross_domain_count": len(record.get("cross_domain_discoveries", []) or []),
        "top_connection": (record.get("final_result") or {}).get("connection")
        or (candidates[0]["connection"] if candidates else None),
        "top_candidates": [
            {
                "candidate_id": c["candidate_id"],
                "connection": c.get("connection"),
                "candidate_score": c.get("candidate_score", 0),
            }
            for c in candidates[:10]
        ],
        "domain_distribution": _domain_distribution(record.get("concept_domains", {})),
        "warnings": record.get("warnings", []) or [],
        "sections": {
            "research_gaps": "research_gaps" in record,
            "cross_domain": "cross_domain_discoveries" in record,
            "provenance": "provenance" in record,
            "personalization": "personalized_candidates" in record or bool(candidates),
            "temporal": bool(tsum),
            "evaluation": bool(evaluation),
        },
    }


# ─────────────────────────────────────────────────────────────
# Insights (CREF + GIC)
# ─────────────────────────────────────────────────────────────


def insights(record: dict) -> dict:
    final = dict(record.get("final_result", {}) or {})
    final.pop("evidence", None)
    papers = _paper_index(record)
    supporting = [
        _paper_ref(papers[pid]) if pid in papers else {"paper_id": pid, "title": pid}
        for pid in (final.get("supporting_papers") or [])
        if isinstance(pid, str)
    ]
    connection = final.get("connection")
    provenance = (record.get("provenance", {}) or {}).get(connection) if connection else None
    if "source" not in final:  # legacy records
        final["source"] = "gemini" if final.get("novelty") is not None else "template"
    return {
        "llm_available": bool(record.get("llm_available")),
        "llm_used": bool(record.get("llm_used")) or final["source"].startswith("gemini"),
        "final_result": final,
        "supporting_papers": supporting,
        "provenance": provenance,
    }


# ─────────────────────────────────────────────────────────────
# Predictions + personalization
# ─────────────────────────────────────────────────────────────


def candidates_view(record: dict) -> dict:
    concept_domains = record.get("concept_domains", {}) or {}
    candidates = _candidates(record)
    for cand in candidates:
        cand.setdefault(
            "cross_domain",
            {
                "domain_a": concept_domains.get(cand.get("concept_a"), {}).get("domain", ""),
                "domain_b": concept_domains.get(cand.get("concept_b"), {}).get("domain", ""),
            },
        )
    return {
        "analysis_mode": record.get("analysis_mode", ""),
        "scoring": scoring_for(record),
        "excluded_pairs": record.get("excluded_pairs") or {},
        "candidates": candidates,
    }


def feedback_context_id(record: dict) -> Optional[str]:
    """app.py scoped feedback by the displayed result's ``created_at``."""
    return record.get("created_at")


def _embeddings_for(concepts: set[str], state) -> dict:
    """Concept embeddings via the existing embedding service, cached in memory."""
    from services.embeddings import embed_concepts, is_available

    if not concepts or not is_available():
        return {}
    with state.embedding_lock:
        missing = [c for c in concepts if c not in state.embedding_cache]
        if missing:
            fresh = embed_concepts(sorted(missing))
            if len(state.embedding_cache) > 20000:
                state.embedding_cache.clear()
            state.embedding_cache.update(fresh)
        return {c: state.embedding_cache[c] for c in concepts if c in state.embedding_cache}


def personalized_view(record: dict, state) -> dict:
    """
    Recompute the personalized ranking with the existing
    ``compute_personalized_rankings`` using the current feedback profile.
    The base model is never retrained; only the 0.70/0.15/0.15 re-ranking runs.
    """
    from api.state import ApiError
    from services.user_feedback import (
        FeedbackStoreError, compute_personalized_rankings, get_user_profile_summary,
    )

    context_id = feedback_context_id(record)
    concept_domains = record.get("concept_domains", {}) or {}
    candidates = _candidates(record)
    try:
        profile = get_user_profile_summary(context_id)
    except FeedbackStoreError as exc:
        raise ApiError(503, f"Feedback store unavailable: {exc}") from exc

    concepts = {c.get("concept_a", "") for c in candidates} | {c.get("concept_b", "") for c in candidates}
    concepts |= set(profile.get("preferred_concepts", {}).keys())
    concepts.discard("")
    embeddings = _embeddings_for(concepts, state) if profile["total_feedbacks"] else {}

    ranked = compute_personalized_rankings(
        candidates=candidates,
        concept_domains=concept_domains,
        concept_embeddings=embeddings,
        context_id=context_id,
    )
    return {
        "context_id": context_id,
        "profile": profile,
        "candidates": to_jsonable(ranked),
    }


def _check_candidate(record: dict, candidate_id: str, concept_a: str, concept_b: str) -> None:
    from api.state import ApiError

    known = {
        (c.get("candidate_id"), c.get("concept_a"), c.get("concept_b"))
        for c in _candidates(record)
    }
    if (candidate_id, concept_a, concept_b) not in known:
        raise ApiError(404, "Candidate not found in this analysis.")


def record_feedback(record: dict, state, payload) -> dict:
    """Record (or replace) feedback for one pair; repeating the same feedback is a no-op."""
    from api.state import ApiError
    from services.user_feedback import FeedbackStoreError, record_feedback as _record

    _check_candidate(record, payload.candidate_id, payload.concept_a, payload.concept_b)
    concept_domains = record.get("concept_domains", {}) or {}
    try:
        with state.feedback_lock:
            _record(
                payload.candidate_id,
                payload.concept_a,
                payload.concept_b,
                payload.feedback_type,
                concept_domains.get(payload.concept_a, {}).get("domain", ""),
                concept_domains.get(payload.concept_b, {}).get("domain", ""),
                context_id=feedback_context_id(record),
            )
    except FeedbackStoreError as exc:
        raise ApiError(503, f"Feedback could not be saved: {exc}") from exc
    return personalized_view(record, state)


def remove_feedback(record: dict, state, payload) -> dict:
    """Undo feedback for one pair."""
    from api.state import ApiError
    from services.user_feedback import FeedbackStoreError, remove_feedback as _remove

    _check_candidate(record, payload.candidate_id, payload.concept_a, payload.concept_b)
    try:
        with state.feedback_lock:
            _remove(payload.concept_a, payload.concept_b, context_id=feedback_context_id(record))
    except FeedbackStoreError as exc:
        raise ApiError(503, f"Feedback could not be updated: {exc}") from exc
    return personalized_view(record, state)


# ─────────────────────────────────────────────────────────────
# Research gaps / cross-domain / provenance
# ─────────────────────────────────────────────────────────────


def research_gaps_view(record: dict) -> dict:
    from services.research_gap_detector import GAP_WEIGHTS

    gaps = record.get("research_gaps", []) or []
    scores = [g["gap_score"] for g in gaps if isinstance(g.get("gap_score"), (int, float))]
    return {
        "available": "research_gaps" in record,
        "scope": "corpus",
        "scope_note": (
            "Gaps are relative to the uploaded papers only. A pair that is rare here may be "
            "well studied in the wider literature."
        ),
        "score_type": "heuristic",
        "weights": GAP_WEIGHTS,
        "research_gaps": gaps,
        "total": len(gaps),
        "average_gap_score": (sum(scores) / len(scores)) if scores else None,
        "high_potential_count": sum(1 for g in gaps if g.get("status") == "high_potential_candidate"),
    }


def cross_domain_view(record: dict) -> dict:
    from services.domain_analyzer import CROSS_DOMAIN_WEIGHTS

    discoveries = record.get("cross_domain_discoveries", []) or []
    pairs = sorted({f"{d.get('domain_a')} ↔ {d.get('domain_b')}" for d in discoveries})
    return {
        "available": "cross_domain_discoveries" in record,
        "score_type": "heuristic",
        "weights": CROSS_DOMAIN_WEIGHTS,
        "formula": (
            "cross_domain_score = weighted mean of the available components "
            + ", ".join(f"{w:.2f} × {k}" for k, w in CROSS_DOMAIN_WEIGHTS.items())
            + " (weights renormalised over components that exist)"
        ),
        "domains": domain_names(),
        "discoveries": discoveries,
        "domain_pairs": pairs,
        "domain_distribution": _domain_distribution(record.get("concept_domains", {})),
    }


def provenance_view(record: dict) -> dict:
    provenance = record.get("provenance", {}) or {}
    options = [
        {
            "candidate_id": c["candidate_id"],
            "connection": c.get("connection", f"{c.get('concept_a')} + {c.get('concept_b')}"),
            "has_provenance": c.get("connection") in provenance,
        }
        for c in _candidates(record)[:10]  # app.py offered the top 10 candidates
    ]
    return {"available": "provenance" in record, "candidates": options, "provenance": provenance}


# ─────────────────────────────────────────────────────────────
# Knowledge graph
# ─────────────────────────────────────────────────────────────


_GRAPH_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_GRAPH_CACHE_LOCK = threading.Lock()
_GRAPH_CACHE_SIZE = 8


def _graph_for(record: dict):
    """build_graph(papers) cached per analysis id (records are immutable once saved)."""
    from services.graph_builder import build_graph

    key = record.get("analysis_id")
    if key:
        with _GRAPH_CACHE_LOCK:
            if key in _GRAPH_CACHE:
                _GRAPH_CACHE.move_to_end(key)
                return _GRAPH_CACHE[key]
    G = build_graph(record.get("papers", []) or [])
    if key:
        with _GRAPH_CACHE_LOCK:
            _GRAPH_CACHE[key] = G
            while len(_GRAPH_CACHE) > _GRAPH_CACHE_SIZE:
                _GRAPH_CACHE.popitem(last=False)
    return G


def graph_view(record: dict, max_nodes: int = 60, min_weight: int = 1, focus: Optional[str] = None) -> dict:
    """
    Rebuild the co-occurrence graph from the stored paper concept lists with
    the existing ``build_graph`` (exactly what app.py's Graph View did) and
    return a node/edge list. Large graphs are trimmed to the highest-degree
    nodes for display; graph_summary always describes the complete graph.
    """
    papers = record.get("papers", []) or []
    G = _graph_for(record)
    concept_domains = record.get("concept_domains", {}) or {}
    candidates = record.get("candidates", []) or []
    highlight = set()
    if candidates:
        highlight = {candidates[0].get("concept_a", ""), candidates[0].get("concept_b", "")}

    degree = dict(G.degree())
    ranked = sorted(degree.items(), key=lambda item: item[1], reverse=True)
    keep = {n for n, _ in ranked[:max_nodes]}
    keep |= {n for n in highlight if G.has_node(n)}
    if focus and G.has_node(focus):
        keep.add(focus)
        neighbours = sorted(G[focus].items(), key=lambda item: item[1].get("weight", 1), reverse=True)
        keep |= {n for n, _ in neighbours[:30]}

    concept_papers: dict[str, list[str]] = {}
    for paper in papers:
        for concept in dict.fromkeys(paper.get("concepts", [])):
            concept_papers.setdefault(concept, []).append(paper.get("paper_id"))

    nodes = [
        {
            "id": n,
            "degree": degree.get(n, 0),
            "paper_count": G.nodes[n].get("paper_count", 0),
            "frequency": G.nodes[n].get("frequency", 0),
            "domain": concept_domains.get(n, {}).get("domain"),
            "domain_confidence": concept_domains.get(n, {}).get("confidence"),
            "papers": concept_papers.get(n, []),
            "highlight": n in highlight,
        }
        for n in G.nodes()
        if n in keep
    ]
    links = [
        {
            "source": u,
            "target": v,
            "weight": data.get("weight", 1),
            "supporting_papers": data.get("supporting_papers", []),
        }
        for u, v, data in G.edges(data=True)
        if u in keep and v in keep and data.get("weight", 1) >= min_weight
    ]
    edge_weights = [d.get("weight", 1) for _, _, d in G.edges(data=True)]
    return {
        "nodes": nodes,
        "links": links,
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "max_weight": max(edge_weights) if edge_weights else 1,
        "all_concepts": sorted(G.nodes()),
        "papers": [_paper_ref(p) for p in papers],
        "graph_summary": record.get("graph_summary", {}) or {},
        "highlight": sorted(highlight - {""}),
        "domains": domain_names(),
    }


# ─────────────────────────────────────────────────────────────
# Temporal / evaluation / papers / technical
# ─────────────────────────────────────────────────────────────


def temporal_view(record: dict) -> dict:
    tsum = record.get("temporal_summary", {}) or {}
    # Same per-year event count app.py plotted: unique concept pairs per paper.
    year_counts: dict[int, int] = {}
    for paper in record.get("papers", []) or []:
        year = paper.get("year")
        if year:
            n_pairs = len(list(combinations(set(paper.get("concepts", [])), 2)))
            year_counts[year] = year_counts.get(year, 0) + n_pairs
    evaluation = record.get("evaluation", {}) or {}
    split = None
    if evaluation.get("train_events") is not None:
        split = {
            "train_events": evaluation.get("train_events", 0),
            "val_events": evaluation.get("val_events", 0),
            "test_events": evaluation.get("test_events", 0),
        }
    return {
        "available": bool(tsum) and tsum.get("total_events", 0) > 0,
        "temporal_summary": tsum,
        "events_per_year": [{"year": y, "events": year_counts[y]} for y in sorted(year_counts)],
        "split": split,
        "split_message": None if split else (evaluation.get("message") or "Insufficient data."),
    }


def evaluation_view(record: dict) -> dict:
    return {"evaluation": record.get("evaluation", {}) or {}}


def papers_view(record: dict) -> dict:
    return {"papers": record.get("papers", []) or []}


def technical_view(record: dict) -> dict:
    """Formulas and model status exactly as stored with this analysis."""
    scoring = scoring_for(record)
    evaluation = record.get("evaluation", {}) or {}
    diagnostics = record.get("diagnostics", {}) or {}
    return {
        "candidate_formula": scoring.get("formula"),
        "graph_score_formula": scoring.get("graph_score_formula"),
        "scoring": scoring,
        "model_status": _model_summary(record),
        "stage_status": record.get("stage_status") or {},
        "excluded_pairs": record.get("excluded_pairs") or {},
        "schema_version": record.get("schema_version", 1),
        "setgn_active": _setgn_active(record),
        "gcn_active": _gcn_active(record),
        "analysis_mode": record.get("analysis_mode", "N/A"),
        "llm_available": bool(record.get("llm_available")),
        "llm_used": bool(record.get("llm_used")),
        "analysis_id": record.get("analysis_id"),
        "graph_summary": record.get("graph_summary", {}) or {},
        "paper_graph_contributions": diagnostics.get("paper_graph_contributions", []),
        "discovery_se_tgn": diagnostics.get("discovery_se_tgn"),
        "evaluation_diagnostics": evaluation.get("diagnostics", {}),
    }


# ─────────────────────────────────────────────────────────────
# Research assistant
# ─────────────────────────────────────────────────────────────


def assistant_reply(record: dict, query: str, history: list[dict]) -> dict:
    """
    Answer one question from the stored analysis. The reply carries its real
    source: "gemini", "rule_based" or "insufficient_evidence" (no LLM call is
    made when the question's topic words do not occur in the corpus).
    """
    from services.llm_service import LLMService
    from services.research_assistant import answer_research_question

    conversation = [{"role": m["role"], "content": m["content"]} for m in history]
    answer = answer_research_question(
        user_query=query,
        analysis_result=record,
        conversation_history=conversation,
    )
    return {
        "reply": answer["reply"],
        "source": answer["source"],
        "model": answer.get("model"),
        "llm_used": answer["source"] == "gemini",
        "llm_available": LLMService().is_available,
        "evidence_paper_ids": [pid for pid in answer["evidence"].get("paper_ids", []) if pid],
    }


def history_list() -> dict:
    from services.history_service import get_history_stats, list_analyses

    analyses = list_analyses()  # scanned once, shared by the stats
    items = []
    for item in analyses:
        item = dict(item)
        item.pop("filepath", None)  # do not expose server paths
        items.append(item)
    return {"stats": get_history_stats(analyses), "analyses": items}


def history_delete(analysis_id: str) -> None:
    """Delete one saved analysis at the user's explicit request."""
    from api.state import ApiError
    from services.history_service import delete_analysis, is_valid_analysis_id

    if not is_valid_analysis_id(analysis_id):
        raise ApiError(404, "Analysis not found.")
    if not delete_analysis(analysis_id):
        raise ApiError(404, f"Analysis '{analysis_id}' was not found in history.")
    with _GRAPH_CACHE_LOCK:
        _GRAPH_CACHE.pop(analysis_id, None)


def config_payload(settings) -> dict:
    from services.research_assistant import PRESET_QUESTIONS

    return {
        "status": system_status(),
        "limits": {
            "min_papers": settings.min_papers,
            "max_papers": settings.max_papers,
            "min_year": settings.min_year,
            "max_year": settings.max_year,
            "default_year": settings.default_year,
            "max_file_mb": settings.max_file_mb,
        },
        "top_candidates_evaluated": settings.top_candidates,
        "domains": domain_names(),
        "feedback_options": [{"value": v, "label": l} for v, l in FEEDBACK_OPTIONS],
        "assistant_presets": [
            {"key": k, "label": label, "question": PRESET_QUESTIONS[k]} for k, label in ASSISTANT_PRESETS
        ],
        "assistant_greeting": ASSISTANT_GREETING,
        "disclaimer": ACADEMIC_DISCLAIMER,
    }
