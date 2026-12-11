"""
analysis_pipeline.py
─────────────────────
Orchestrates the full PaperGraph analysis pipeline end-to-end.

Stages
  1.  PDF extraction                    (pdf_processor)
  2.  Concept extraction                (concept_extractor)
  3.  Embeddings                        (embeddings)
  4.  Knowledge graph                   (graph_builder)
  5.  Temporal event graph              (temporal_graph)
  6.  SE-TGN training + chronological validation gate   (se_tgn)
  7.  GCN training + held-out-edge validation gate      (gnn_model)
  8.  Candidate ranking                 (graph_analyzer + scoring)
  9.  Domains → research gaps → provenance → cross-domain (in that order,
      so cross-domain analysis uses real gap and provenance data)
  10. LLM CREF + GIC (optional, validated against the corpus)
  11. Chronological evaluation (leakage-free; see _run_evaluation)
  12. History save

Learned scores enter the ranking only when the corresponding model passed
validation; the scoring configuration actually used is stored with the
result (``result["scoring"]``). Every stage records its real outcome in
``result["stage_status"]`` so the UI never implies a stage ran when it did not.

The pipeline communicates progress via an optional callback:
    progress_callback(step: int, total: int, message: str)
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

_TOTAL_STEPS = 9  # visible steps shown in the UI progress bar
SCHEMA_VERSION = 2
RANDOM_SEED = 42


def _distribution(values) -> dict[str, Optional[float]]:
    """Descriptive statistics for diagnostic score collections (None when empty)."""
    array = np.asarray([v for v in values if v is not None], dtype=float)
    if array.size == 0:
        return {key: None for key in ("min", "max", "mean", "median", "std")} | {"n": 0}
    return {
        "min": round(float(array.min()), 6),
        "max": round(float(array.max()), 6),
        "mean": round(float(array.mean()), 6),
        "median": round(float(np.median(array)), 6),
        "std": round(float(array.std()), 6),
        "n": int(array.size),
    }


def _stage(result: dict, name: str, status: str, detail: str = "") -> None:
    """Record a stage outcome: completed | skipped | not_validated | failed."""
    result["stage_status"][name] = {"status": status, "detail": detail}


def run_pipeline(
    uploaded_files: list,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    top_candidates: int = 3,
    save_history: bool = True,
    year_overrides: Optional[dict[str, int]] = None,
) -> dict:
    """
    Run the full analysis pipeline.

    Parameters
    ----------
    uploaded_files    : list of file-like objects exposing .name and .read()
    progress_callback : optional fn(step, total, message) for UI progress
    top_candidates    : number of top candidates to send to CREF/GIC
    save_history      : whether to persist the result to data/history/
    year_overrides    : optional {filename → int year} for user-corrected years
    """

    def _progress(step: int, msg: str) -> None:
        if progress_callback:
            try:
                progress_callback(step, _TOTAL_STEPS, msg)
            except Exception:
                pass

    result: dict = {
        "success": False,
        "error": None,
        "schema_version": SCHEMA_VERSION,
        "paper_count": 0,
        "papers": [],
        "concept_count": 0,
        "relationship_count": 0,
        "graph_summary": {},
        "temporal_summary": {},
        "analysis_mode": "Graph + semantic heuristic ranking",
        "scoring": {},
        "model_status": {},
        "candidates": [],
        "excluded_pairs": {},
        "final_result": {},
        "llm_available": False,
        "llm_used": False,
        "evaluation": {},
        "stage_status": {},
        "warnings": [],
        "diagnostics": {},
        "analysis_id": None,
        "created_at": datetime.now().isoformat(),
    }

    try:
        # ── 1. PDF extraction ─────────────────────────────────────
        _progress(1, "📄 Extracting text from PDFs…")
        from services.pdf_processor import process_pdfs

        papers, pdf_warnings = process_pdfs(uploaded_files, year_overrides=year_overrides)
        result["warnings"].extend(pdf_warnings)
        if not papers:
            _stage(result, "pdf_extraction", "failed", "No readable PDFs.")
            result["error"] = (
                "No readable PDFs found. Please upload valid research papers "
                "and ensure they contain extractable text (not scanned images)."
            )
            return result
        _stage(result, "pdf_extraction", "completed", f"{len(papers)} papers")
        if len(papers) < 2:
            result["warnings"].append(
                "⚠️ Only 1 readable PDF found. The graph needs at least 2 papers "
                "for co-occurrence analysis. Results will be limited."
            )
        result["paper_count"] = len(papers)
        result["papers"] = papers

        # ── 2. Concept extraction ─────────────────────────────────
        _progress(2, "🔍 Extracting research concepts…")
        from services.concept_extractor import extract_all_concepts

        papers, concept_to_paper_ids = extract_all_concepts(papers, min_paper_freq=1, top_n=80)
        result["papers"] = papers
        result["concept_count"] = len(concept_to_paper_ids)
        if result["concept_count"] < 2:
            _stage(result, "concept_extraction", "failed", "Fewer than 2 concepts.")
            result["error"] = (
                "Could not extract enough concepts from the uploaded papers. "
                "Please upload papers with richer text content."
            )
            return result
        _stage(result, "concept_extraction", "completed", f"{result['concept_count']} concepts")

        # ── 3. Embeddings ─────────────────────────────────────────
        _progress(3, "🧠 Computing semantic embeddings…")
        from services.embeddings import embed_concepts, is_available as emb_available

        all_concepts = list(concept_to_paper_ids.keys())
        concept_embeddings = embed_concepts(all_concepts) if emb_available() else {}
        if concept_embeddings:
            _stage(result, "embeddings", "completed", f"{len(concept_embeddings)} concepts embedded")
        else:
            _stage(result, "embeddings", "skipped", "Embedding model unavailable.")
            result["warnings"].append(
                "ℹ️ Semantic embeddings unavailable (sentence-transformers not installed "
                "or model failed to load). Semantic similarity is excluded from the ranking."
            )

        # ── 4. Knowledge graph ────────────────────────────────────
        _progress(4, "🕸️ Building knowledge graph…")
        from services.graph_builder import build_graph, graph_summary, paper_graph_contribution_stats

        G = build_graph(papers)
        result["relationship_count"] = G.number_of_edges()
        result["graph_summary"] = graph_summary(G)
        result["diagnostics"]["paper_graph_contributions"] = paper_graph_contribution_stats(papers)
        if G.number_of_nodes() < 2:
            _stage(result, "knowledge_graph", "failed", "Fewer than 2 nodes.")
            result["error"] = (
                "The knowledge graph has too few nodes to analyze. "
                "Please upload papers with more diverse content."
            )
            return result
        _stage(result, "knowledge_graph", "completed",
               f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

        # ── 5. Temporal event graph ───────────────────────────────
        _progress(5, "⏱️ Building temporal concept event graph…")
        from services.temporal_graph import build_temporal_events

        temporal_graph, tg_warnings = build_temporal_events(papers, concept_embeddings)
        result["warnings"].extend(tg_warnings)
        result["temporal_summary"] = temporal_graph.summary()
        _stage(result, "temporal_graph", "completed", f"{len(temporal_graph)} events")

        # ── 6. SE-TGN with validation gate ────────────────────────
        _progress(6, "🧬 Training and validating SE-TGN…")
        from services.se_tgn import validate_and_score_setgn

        setgn_run = validate_and_score_setgn(temporal_graph, concept_embeddings, seed=RANDOM_SEED)
        setgn_status = setgn_run["status"]
        setgn_scores = setgn_run["scores"]
        result["model_status"]["setgn"] = setgn_status
        result["diagnostics"]["discovery_se_tgn"] = {
            "logit_distribution": _distribution((setgn_run.get("logits") or {}).values()),
            "score_distribution": _distribution((setgn_scores or {}).values()),
        }
        if setgn_status["validated"]:
            _stage(result, "se_tgn", "completed", setgn_status["reason"])
        elif setgn_status.get("trained"):
            _stage(result, "se_tgn", "not_validated", setgn_status["reason"])
            result["warnings"].append(
                f"ℹ️ SE-TGN was trained but not used for ranking: {setgn_status['reason']}"
            )
        else:
            _stage(result, "se_tgn", "skipped", setgn_status["reason"])
            result["warnings"].append(f"ℹ️ SE-TGN skipped: {setgn_status['reason']}")

        # ── 7. GCN with validation gate ───────────────────────────
        from services.gnn_model import validate_and_score_gcn

        gcn_run = validate_and_score_gcn(G, concept_embeddings or None, seed=RANDOM_SEED)
        gcn_status = gcn_run["status"]
        gnn_scores = gcn_run["scores"]
        result["model_status"]["gcn"] = gcn_status
        if gcn_status["validated"]:
            _stage(result, "gcn", "completed", gcn_status["reason"])
        elif gcn_status.get("trained"):
            _stage(result, "gcn", "not_validated", gcn_status["reason"])
        else:
            _stage(result, "gcn", "skipped", gcn_status["reason"])

        # ── 8. Candidate ranking ──────────────────────────────────
        _progress(7, "📊 Ranking candidate concept connections…")
        from services.graph_analyzer import rank_candidates_with_scoring, get_candidate_context

        dynamic_threshold = max(3, int(len(papers) * 0.6))
        prediction_time = setgn_status.get("query_time")
        rank_kwargs = dict(
            G=G, concept_embeddings=concept_embeddings, gnn_scores=gnn_scores,
            setgn_scores=setgn_scores, prediction_time=prediction_time, top_k=20,
            model_status=result["model_status"],
        )
        candidates, scoring, excluded = rank_candidates_with_scoring(
            exclude_strong_edges=True, strong_edge_threshold=dynamic_threshold, **rank_kwargs,
        )
        excluded["strong_edge_threshold"] = dynamic_threshold
        if not candidates:
            logger.info("No candidates after strong-edge exclusion (threshold=%d); retrying.",
                        dynamic_threshold)
            candidates, scoring, excluded = rank_candidates_with_scoring(
                exclude_strong_edges=False, **rank_kwargs,
            )
            excluded["strong_edge_threshold"] = None
        result["scoring"] = scoring
        result["excluded_pairs"] = excluded
        if not candidates:
            _stage(result, "ranking", "failed", "No candidate pairs.")
            result["error"] = (
                "No candidate concept pairs could be generated. "
                "Check that your PDFs contain extractable text and discuss distinct research concepts."
            )
            return result
        _stage(result, "ranking", "completed", scoring["formula"])
        learned = [n for n in ("setgn", "gcn") if n in scoring["weights"]]
        result["analysis_mode"] = (
            "Graph + semantic ranking with validated "
            + " and ".join({"setgn": "SE-TGN", "gcn": "GCN"}[n] for n in learned)
            if learned else "Graph + semantic heuristic ranking"
        )

        # ── 9a. Domain classification ─────────────────────────────
        from services.domain_analyzer import (
            classify_all_concepts, domain_centroids, extract_cross_domain_discoveries,
        )

        centroids = domain_centroids(concept_embeddings) if concept_embeddings else {}
        concept_domains = classify_all_concepts(all_concepts, concept_embeddings, centroids=centroids)
        result["concept_domains"] = concept_domains
        _stage(result, "domains", "completed",
               "keywords + embedding centroids" if centroids else "keywords only")

        # ── 9b. Research gaps (corpus-level) ──────────────────────
        from services.research_gap_detector import detect_research_gaps

        research_gaps = detect_research_gaps(
            candidates=candidates, G=G, temporal_graph=temporal_graph,
            concept_domains=concept_domains, papers=papers,
            min_gap_score=0.45, top_k=15, domain_centroids=centroids or None,
        )
        result["research_gaps"] = research_gaps
        _stage(result, "research_gaps", "completed", f"{len(research_gaps)} corpus-level gaps")

        # ── 9c. Provenance ────────────────────────────────────────
        from services.provenance import compile_all_provenance

        provenance_map = compile_all_provenance(
            candidates=candidates, G=G, papers=papers,
            temporal_graph=temporal_graph, research_gaps=research_gaps,
        )
        result["provenance"] = provenance_map
        _stage(result, "provenance", "completed", f"{len(provenance_map)} records")

        # ── 9d. Enrich candidates with the evidence computed above ─
        gap_lookup = {(g["concept_a"], g["concept_b"]): g for g in research_gaps}
        for idx, cand in enumerate(candidates, 1):
            cand["rank"] = idx
            cand["candidate_id"] = f"cand_{idx:03d}"
            ca, cb = cand["concept_a"], cand["concept_b"]
            cand["base_scores"] = {
                "graph": cand.get("graph_score"),
                "semantic": cand.get("semantic_similarity"),
                "setgn": cand.get("setgn_score") if cand.get("setgn_active") else None,
            }
            gap = gap_lookup.get((ca, cb)) or gap_lookup.get((cb, ca))
            cand["research_gap"] = (
                {"detected": True, "score": gap.get("gap_score"), "status": gap.get("status"),
                 "explanation": gap.get("explanation", ""), "scope": "corpus"}
                if gap else
                {"detected": False, "score": None, "status": "not_detected",
                 "explanation": "", "scope": "corpus"}
            )
            cand["cross_domain"] = {
                "domain_a": concept_domains.get(ca, {}).get("domain", "Uncertain"),
                "domain_b": concept_domains.get(cb, {}).get("domain", "Uncertain"),
            }
            cand["evidence"] = provenance_map.get(f"{ca} + {cb}", {})
        result["candidates"] = candidates

        # ── 9e. Cross-domain (needs gaps + provenance) ────────────
        result["cross_domain_discoveries"] = extract_cross_domain_discoveries(
            candidates=candidates, concept_domains=concept_domains,
            min_cross_domain_score=0.40, top_k=12, centroids=centroids or None,
        )
        _stage(result, "cross_domain", "completed",
               f"{len(result['cross_domain_discoveries'])} pairs")

        # ── 9f. Personalised view (not persisted) ─────────────────
        from services.user_feedback import compute_personalized_rankings

        result["personalized_candidates"] = compute_personalized_rankings(
            candidates=candidates, concept_domains=concept_domains,
            concept_embeddings=concept_embeddings, context_id=result["created_at"],
        )

        # ── 10. LLM CREF + GIC ────────────────────────────────────
        _progress(8, "🤖 Running LLM evaluation (CREF + GIC)…")
        from services.llm_service import LLMService, llm_status_label

        llm = LLMService()
        result["llm_available"] = llm.is_available
        llm_errors: list[str] = []
        final_result: Optional[dict] = None

        if not llm.is_available:
            _stage(result, "llm", "skipped", llm_status_label(llm))
            result["warnings"].append(
                f"ℹ️ {llm_status_label(llm)} — LLM evaluation (CREF) and insight "
                "generation (GIC) are skipped. Set GEMINI_API_KEY in your .env to enable them."
            )
        else:
            evaluations: list[dict] = []
            for candidate in candidates[:top_candidates]:
                context = get_candidate_context(candidate, G, papers)
                evaluation = llm.evaluate_candidate(candidate, context, papers)
                if evaluation is None:
                    llm_errors.append(llm.last_error or "CREF failed")
                    continue
                evaluations.append({**candidate, **evaluation})

            if evaluations:
                best = max(evaluations, key=lambda x: (
                    sum(x[k] for k in ("novelty", "impact", "plausibility", "interdisciplinarity")),
                    x.get("candidate_score", 0.0),
                ))
                context = get_candidate_context(best, G, papers)
                insight = llm.generate_insight(best, best, context, papers)
                if insight is None:
                    llm_errors.append(llm.last_error or "GIC failed")
                    final_result = {**best, **_build_fallback_result(best, G, papers, insight_only=True)}
                    final_result["source"] = "gemini_cref+template"
                else:
                    final_result = {**best, **insight}
                    final_result["source"] = "gemini"
                result["llm_used"] = True
                _stage(result, "llm", "completed",
                       f"{len(evaluations)} CREF evaluations"
                       + (f"; {len(llm_errors)} rejected/failed" if llm_errors else ""))
            else:
                _stage(result, "llm", "failed", "; ".join(llm_errors) or "No valid LLM output.")
            for err in llm_errors:
                result["warnings"].append(f"⚠️ LLM output not used: {err}")

        if final_result is None:
            final_result = {**candidates[0], **_build_fallback_result(candidates[0], G, papers)}
        result["final_result"] = final_result

        # ── 11. Evaluation ────────────────────────────────────────
        _progress(9, "📈 Computing evaluation metrics…")
        result["evaluation"] = _run_evaluation(
            temporal_graph=temporal_graph,
            concept_embeddings=concept_embeddings,
            scoring=scoring,
            gcn_validated=bool(gcn_status.get("validated")),
        )
        _stage(result, "evaluation",
               "completed" if result["evaluation"].get("sufficient_data") else "skipped",
               result["evaluation"].get("message", ""))

        result["success"] = True

        # ── 12. History ───────────────────────────────────────────
        if save_history:
            from services.history_service import save_analysis

            result["analysis_id"] = save_analysis(result)

    except Exception as exc:
        logger.exception("Unexpected pipeline error: %s", exc)
        result["error"] = (
            f"An unexpected error occurred during analysis: {exc}. "
            "Please check the logs for details."
        )

    return result


# ─────────────────────────────────────────────────────────────
# Chronological, leakage-free evaluation
# ─────────────────────────────────────────────────────────────

def _history_graph(events, vocabulary: list[str]):
    """Weighted co-occurrence graph from events (restricted to the vocabulary)."""
    import networkx as nx

    vocab = set(vocabulary)
    graph = nx.Graph()
    graph.add_nodes_from(vocabulary, frequency=0)
    papers_per_concept: dict[str, set] = {c: set() for c in vocabulary}
    for e in events:
        a, b = e.pair
        if a not in vocab or b not in vocab:
            continue
        papers_per_concept[a].add(e.paper_id)
        papers_per_concept[b].add(e.paper_id)
        if graph.has_edge(a, b):
            graph[a][b]["weight"] += 1
        else:
            graph.add_edge(a, b, weight=1)
    for c, ids in papers_per_concept.items():
        graph.nodes[c]["frequency"] = max(1, len(ids))
    return graph


def _run_evaluation(
    temporal_graph,
    concept_embeddings: dict,
    scoring: Optional[dict] = None,
    gcn_validated: bool = False,
) -> dict:
    """
    Chronological new-link evaluation.

    * Split by publication year into train / validation / test (≥4 years).
    * Vocabulary = concepts appearing in the training period only.
    * Candidate universe = vocabulary pairs never observed before the test
      period (train or validation). Positives: pairs that first co-occur in
      the test period. Negatives: the rest of the universe.
    * Every model and baseline is fitted on pre-test data only and scored on
      exactly the same pairs and labels.
    """
    try:
        from services.evaluator import (
            SKLEARN_AVAILABLE, all_concept_pairs, common_neighbour_scores,
            run_baseline_comparison, run_evaluation_variant, semantic_similarity_scores,
        )
        from services.graph_analyzer import compute_centralities, _graph_score_for_pair
        from services.scoring import combine

        if not SKLEARN_AVAILABLE:
            return {"sufficient_data": False, "sklearn_available": False,
                    "message": "scikit-learn not installed — pip install scikit-learn"}

        train_events, val_events, test_events = temporal_graph.temporal_split()
        if not test_events:
            return {
                "sufficient_data": False, "sklearn_available": True,
                "message": ("Insufficient temporal data for formal evaluation. "
                            "Upload papers spanning at least 4 distinct publication years."),
            }

        vocabulary = sorted({c for e in train_events for c in e.pair})
        vocab = set(vocabulary)
        seen_before_test = {e.pair for e in train_events} | {e.pair for e in val_events}
        all_pairs = [p for p in all_concept_pairs(vocabulary) if p not in seen_before_test]
        test_pairs = {e.pair for e in test_events}
        test_positives = {p for p in test_pairs if p[0] in vocab and p[1] in vocab
                          and p not in seen_before_test}
        n_test_pairs_new_concepts = sum(1 for p in test_pairs
                                        if p[0] not in vocab or p[1] not in vocab)
        test_start = min(e.timestamp for e in test_events)

        history_events = list(train_events) + list(val_events)
        history_graph = _history_graph(history_events, vocabulary)

        centralities = compute_centralities(history_graph)
        weights = [history_graph[u][v].get("weight", 1) for u, v in history_graph.edges()]
        max_weight = max(weights) if weights else 1.0
        graph_scores = {(a, b): _graph_score_for_pair(a, b, history_graph, centralities, max_weight)
                        for a, b in all_pairs}
        semantic_scores = semantic_similarity_scores(all_pairs, concept_embeddings)
        cn_scores = common_neighbour_scores(all_pairs, history_graph)

        from services.se_tgn import score_setgn_for_evaluation

        setgn_eval = score_setgn_for_evaluation(
            train_events, val_events, vocabulary, all_pairs, float(test_start),
            concept_embeddings, seed=RANDOM_SEED,
        )
        setgn_scores = setgn_eval["scores"] if setgn_eval else None

        gnn_scores = None
        if gcn_validated:
            from services.gnn_model import validate_and_score_gcn

            gnn_scores = validate_and_score_gcn(history_graph, concept_embeddings or None,
                                                seed=RANDOM_SEED)["scores"]

        combined_scores = None
        if scoring and scoring.get("weights"):
            signals = {"graph": graph_scores, "semantic": semantic_scores or {},
                       "setgn": setgn_scores or {}, "gcn": gnn_scores or {}}
            combined_scores = {
                p: combine({k: signals[k].get(p) for k in signals}, scoring) for p in all_pairs
            }

        baselines = run_baseline_comparison(
            all_pairs=all_pairs, test_positives=test_positives, graph_scores=graph_scores,
            gnn_scores=gnn_scores, setgn_scores=setgn_scores, semantic_scores=semantic_scores,
            common_neighbours=cn_scores, combined_scores=combined_scores,
        )

        ablations: dict = {}
        for variant in ("se_tgn_only", "graph_only", "semantic_only"):
            try:
                ablations[variant] = run_evaluation_variant(
                    variant=variant, all_pairs=all_pairs, test_positives=test_positives,
                    graph_scores=graph_scores, setgn_scores=setgn_scores,
                    semantic_scores=semantic_scores,
                )
            except ValueError as exc:
                ablations[variant] = {"sufficient_data": False, "message": str(exc)}

        test_negatives = len(all_pairs) - len(test_positives)

        def _years(events):
            return [min((e.timestamp for e in events), default=None),
                    max((e.timestamp for e in events), default=None)]

        pos_scores = [setgn_scores[p] for p in test_positives if setgn_scores and p in setgn_scores]
        neg_scores = [s for p, s in (setgn_scores or {}).items() if p not in test_positives]
        diagnostics = {
            "training_year_range": _years(train_events),
            "validation_year_range": _years(val_events),
            "test_year_range": _years(test_events),
            "events_per_year": {
                str(y): sum(e.timestamp == y for e in temporal_graph.events)
                for y in temporal_graph.unique_years()
            },
            "training_vocabulary_size": len(vocabulary),
            "pairs_excluded_as_seen_before_test": len(seen_before_test),
            "test_pairs_with_unseen_concepts": n_test_pairs_new_concepts,
            "se_tgn_early_stopping": bool(setgn_eval and setgn_eval.get("early_stopping")),
            "se_tgn_training_history": (setgn_eval or {}).get("training_history"),
            "se_tgn_logit_distribution": _distribution(((setgn_eval or {}).get("logits") or {}).values()),
            "se_tgn_test_positive_distribution": _distribution(pos_scores),
            "se_tgn_test_negative_distribution": _distribution(neg_scores),
            "gcn_score_distribution": _distribution((gnn_scores or {}).values()),
            "semantic_score_distribution": _distribution((semantic_scores or {}).values()),
            "pair_universe_size": len(all_pairs),
        }

        if len(test_positives) == 0:
            message = ("No new concept pairs (between training-period concepts) appear in the "
                       "test period, so new-link metrics cannot be computed.")
        else:
            message = ""

        return {
            "sufficient_data": any(m.get("sufficient_data") for m in baselines.values()),
            "sklearn_available": True,
            "message": message,
            "train_events": len(train_events),
            "val_events": len(val_events),
            "test_events": len(test_events),
            "test_positives": len(test_positives),
            "test_negatives": test_negatives,
            "evaluation_protocol": (
                "Chronological new-link prediction. Train / validation / test split by "
                "publication year; vocabulary from training-period concepts only. The universe "
                "is every pair of training concepts not observed before the test period; "
                "positives first co-occur in the test period, negatives do not. Models and "
                "baselines use pre-test data only. Hits@K = fraction of positives scored above "
                "the K-th highest negative."
            ),
            "baselines": baselines,
            "ablations": ablations,
            "diagnostics": diagnostics,
        }

    except Exception as exc:
        logger.warning("Evaluation step failed: %s", exc, exc_info=True)
        return {"sufficient_data": False, "message": f"Evaluation error: {exc}"}


# ─────────────────────────────────────────────────────────────
# Template result when no valid LLM insight exists
# ─────────────────────────────────────────────────────────────

def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _build_fallback_result(candidate: dict, G, papers: list[dict], insight_only: bool = False) -> dict:
    """
    Template insight built only from signals that were actually computed.

    It makes no novelty, emergence or temporal claim: it states which papers
    mention each concept, the measured scores, and what was not evaluated.
    """
    concept_a = candidate.get("concept_a", "")
    concept_b = candidate.get("concept_b", "")
    titles_a = [p.get("title") or p["filename"] for p in papers if concept_a in p.get("concepts", [])]
    titles_b = [p.get("title") or p["filename"] for p in papers if concept_b in p.get("concepts", [])]
    both = [p["paper_id"] for p in papers
            if concept_a in p.get("concepts", []) and concept_b in p.get("concepts", [])]
    either = [p["paper_id"] for p in papers
              if concept_a in p.get("concepts", []) or concept_b in p.get("concepts", [])]
    weight = G[concept_a][concept_b].get("weight", 0) if G.has_edge(concept_a, concept_b) else 0

    signals = [f"graph score {_fmt(candidate.get('graph_score'))}"]
    if candidate.get("semantic_similarity") is not None:
        signals.append(f"semantic similarity {_fmt(candidate.get('semantic_similarity'))}")
    if candidate.get("setgn_active"):
        signals.append(f"validated SE-TGN score {_fmt(candidate.get('setgn_score'))}")
    if candidate.get("gnn_active"):
        signals.append(f"validated GCN score {_fmt(candidate.get('gnn_score'))}")

    cooccurrence = (
        f"They co-occur in {len(both)} uploaded paper(s)."
        if both else "They do not co-occur in any uploaded paper."
    )
    template = {
        "research_direction": (
            f"Candidate connection between '{concept_a}' and '{concept_b}', ranked "
            f"#{candidate.get('rank', 1)} by an uncalibrated ranking score."
        ),
        "explanation": (
            f"'{concept_a}' appears in {len(titles_a)} paper(s) "
            f"({', '.join(titles_a[:3]) or 'none'}); '{concept_b}' appears in {len(titles_b)} "
            f"({', '.join(titles_b[:3]) or 'none'}). {cooccurrence} "
            f"Signals used: {', '.join(signals)} (co-occurrence edge weight {weight}). "
            "This is a template summary of measured signals, not an AI-generated insight."
        ),
        "research_questions": [
            f"Do the uploaded papers describe a concrete way to combine {concept_a} and {concept_b}?",
            f"Which methods associated with {concept_a} have been applied to problems involving {concept_b}?",
            f"What evidence outside this corpus exists for or against linking {concept_a} and {concept_b}?",
        ],
        "hypothesis": None,
        "supporting_papers": both or either,
        "limitations": (
            "Generated from graph statistics only; no LLM evaluation was used. No claim of "
            "novelty, emergence, or scientific validity is made. Scores reflect this corpus only."
        ),
        "source": "template",
    }
    if insight_only:
        return template
    return {
        "connection": candidate.get("connection", f"{concept_a} + {concept_b}"),
        "novelty": None,
        "impact": None,
        "plausibility": None,
        "interdisciplinarity": None,
        "reasoning": None,
        **template,
    }
