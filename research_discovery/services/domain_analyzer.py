"""
domain_analyzer.py
──────────────────
Scientific domain classification and cross-domain discovery for PaperGraph.

Ten domains are supported (see DOMAINS). Classification is a heuristic:

1. Token-aware keyword match: a keyword matches only as a whole-word token
   sequence of the singularised concept ("gene" no longer matches "General").
   Longer keyword matches win; ties between domains → "Uncertain".
2. Otherwise, embedding similarity to domain centroids. Centroids are the mean
   embedding of each domain's keyword phrases (embedded with the same model as
   the concepts). A domain is assigned only if cosine ≥ MIN_CENTROID_SIMILARITY
   and it beats the runner-up by ≥ MIN_CENTROID_MARGIN.
3. Otherwise "Uncertain" (confidence None). No default domain is invented.

Cross-domain score (heuristic) = weighted average of the available components,
base weights 0.40 domain distance, 0.30 semantic compatibility, 0.20 research
gap score (only when a gap was actually detected) and 0.10 SE-TGN score (only
when SE-TGN passed validation). Weights are renormalised over the components
present. Domain distance is 1 − cosine between domain centroids when
embeddings exist, otherwise a hand-assigned table (labelled as such).
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np

from utils.text_utils import concept_tokens

logger = logging.getLogger(__name__)

UNCERTAIN = "Uncertain"
MIN_CENTROID_SIMILARITY = 0.35
MIN_CENTROID_MARGIN = 0.03

DOMAINS: dict[str, list[str]] = {
    "Artificial Intelligence": [
        "neural network", "deep learning", "machine learning", "transformer", "attention",
        "gnn", "graph neural network", "llm", "large language model", "reinforcement learning",
        "embedding", "representation learning", "supervised learning", "unsupervised learning",
        "natural language processing", "computer vision", "generative ai", "diffusion model",
        "classification", "clustering", "prompt", "latent space", "convolutional",
        "recurrent", "loss function", "backpropagation", "artificial intelligence",
    ],
    "Computer Science": [
        "algorithm", "database", "distributed system", "cloud computing", "cybersecurity",
        "software engineering", "operating system", "computer network", "compiler",
        "data structure", "parallel computing", "cryptography", "blockchain", "concurrency",
        "storage", "microservice", "api", "web service", "scalability", "latency",
        "throughput", "programming", "software",
    ],
    "Healthcare & Medicine": [
        "clinical", "patient", "disease", "diagnosis", "therapy", "medical imaging",
        "hospital", "healthcare", "oncology", "pathology", "cardiology", "prognosis",
        "radiology", "biomarker", "ehr", "treatment", "electronic health record", "surgery",
        "epidemiology", "symptom", "infection", "vaccine", "pharmacology",
    ],
    "Biology & Bioinformatics": [
        "gene", "protein", "dna", "rna", "genome", "genomics", "proteomics",
        "cellular", "amino acid", "enzyme", "organism", "biological pathway",
        "crispr", "sequencing", "biological", "microbiome", "evolution", "mutation",
        "metabolism", "cell biology", "molecular docking", "sequence alignment",
        "bioinformatics",
    ],
    "Chemistry & Materials": [
        "molecule", "molecular", "compound", "chemical reaction", "synthesis", "catalysis",
        "polymer", "nanomaterial", "crystal", "organic chemistry", "inorganic",
        "chemical bond", "drug design", "drug discovery", "ligand", "solvation",
        "spectroscopy", "nanoparticle", "graphene", "semiconductor", "battery", "catalyst",
    ],
    "Physics & Quantum Science": [
        "quantum", "quantum mechanics", "particle physics", "photon", "thermodynamics",
        "optics", "electromagnetism", "relativity", "gravity", "superconductivity",
        "plasma", "electron spin", "wavefunction", "laser", "astrophysics",
    ],
    "Mathematics & Statistics": [
        "optimization", "probability", "statistical", "linear algebra", "calculus",
        "differential equation", "topology", "stochastic", "bayesian", "matrix",
        "eigenvalue", "manifold", "probability distribution", "variance", "regression",
        "convex", "non-convex", "gradient descent", "geometry",
    ],
    "Environmental & Climate Science": [
        "climate", "climate change", "carbon", "emission", "ecosystem", "sustainability",
        "renewable energy", "solar", "wind energy", "oceanography", "pollution",
        "biodiversity", "deforestation", "greenhouse", "meteorology", "hydrology",
    ],
    "Engineering & Robotics": [
        "robotics", "robot", "control system", "actuator", "sensor", "autonomous",
        "mechatronics", "signal processing", "mechanical", "electrical", "civil engineering",
        "aerospace", "uav", "automation", "kinematics", "hardware", "fpga",
    ],
    "Social Sciences & Economics": [
        "economy", "financial", "policy", "sociology", "psychology", "behavioral",
        "market", "governance", "ethics", "social network", "demographics",
        "decision making", "incentive", "risk assessment", "human factors", "education",
    ],
}

# Hand-assigned distances (0 = close, 1 = distant). Used only when domain
# centroid embeddings are unavailable; labelled "heuristic table" in output.
_DOMAIN_AFFINITY_PROXIMITY: dict[tuple[str, str], float] = {
    ("Artificial Intelligence", "Computer Science"): 0.2,
    ("Artificial Intelligence", "Mathematics & Statistics"): 0.3,
    ("Artificial Intelligence", "Healthcare & Medicine"): 0.8,
    ("Artificial Intelligence", "Biology & Bioinformatics"): 0.8,
    ("Artificial Intelligence", "Chemistry & Materials"): 0.85,
    ("Artificial Intelligence", "Physics & Quantum Science"): 0.75,
    ("Artificial Intelligence", "Environmental & Climate Science"): 0.8,
    ("Artificial Intelligence", "Engineering & Robotics"): 0.5,
    ("Artificial Intelligence", "Social Sciences & Economics"): 0.7,
    ("Healthcare & Medicine", "Biology & Bioinformatics"): 0.3,
    ("Healthcare & Medicine", "Chemistry & Materials"): 0.4,
    ("Biology & Bioinformatics", "Chemistry & Materials"): 0.35,
    ("Physics & Quantum Science", "Chemistry & Materials"): 0.4,
    ("Physics & Quantum Science", "Mathematics & Statistics"): 0.35,
    ("Mathematics & Statistics", "Computer Science"): 0.3,
    ("Engineering & Robotics", "Computer Science"): 0.35,
    ("Environmental & Climate Science", "Social Sciences & Economics"): 0.5,
}
_DEFAULT_TABLE_DISTANCE = 0.9

# Keyword token sequences, precomputed.
_KEYWORD_TOKENS: dict[str, list[tuple[str, ...]]] = {
    domain: [tuple(concept_tokens(kw)) for kw in keywords]
    for domain, keywords in DOMAINS.items()
}


def _contains_sequence(tokens: list[str], seq: tuple[str, ...]) -> bool:
    n = len(seq)
    return any(tuple(tokens[i:i + n]) == seq for i in range(len(tokens) - n + 1))


def get_domain_distance(
    domain_a: str,
    domain_b: str,
    centroids: Optional[dict[str, np.ndarray]] = None,
) -> float:
    """Distance in [0, 1] between two domains (0 for identical domains)."""
    if not domain_a or not domain_b or domain_a == domain_b:
        return 0.0
    if centroids and domain_a in centroids and domain_b in centroids:
        ca, cb = centroids[domain_a], centroids[domain_b]
        cos = float(np.dot(ca, cb) / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-12))
        return round(float(np.clip(1.0 - cos, 0.0, 1.0)), 4)
    return _DOMAIN_AFFINITY_PROXIMITY.get(
        (domain_a, domain_b),
        _DOMAIN_AFFINITY_PROXIMITY.get((domain_b, domain_a), _DEFAULT_TABLE_DISTANCE),
    )


def classify_concept_domain(
    concept: str,
    concept_embedding: Optional[np.ndarray] = None,
    domain_embeddings: Optional[dict[str, np.ndarray]] = None,
) -> tuple[str, Optional[float]]:
    """Return (domain, confidence). Uncertain concepts get (UNCERTAIN, None)."""
    domain, confidence, _ = classify_concept_domain_detailed(concept, concept_embedding, domain_embeddings)
    return domain, confidence


def classify_concept_domain_detailed(
    concept: str,
    concept_embedding: Optional[np.ndarray] = None,
    domain_embeddings: Optional[dict[str, np.ndarray]] = None,
) -> tuple[str, Optional[float], str]:
    """Return (domain, confidence, method) where method ∈ keyword|embedding|none."""
    tokens = concept_tokens(concept)

    scores: dict[str, float] = {}
    for domain, sequences in _KEYWORD_TOKENS.items():
        best = 0.0
        for seq in sequences:
            if seq and _contains_sequence(tokens, seq):
                exact = len(seq) == len(tokens)
                best = max(best, len(seq) + (0.5 if exact else 0.0))
        if best > 0:
            scores[domain] = best
    if scores:
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return UNCERTAIN, None, "keyword_tie"
        top = ranked[0][1]
        confidence = min(0.95, 0.6 + 0.1 * top)
        return ranked[0][0], round(confidence, 3), "keyword"

    if concept_embedding is not None and domain_embeddings:
        norm_c = np.linalg.norm(concept_embedding)
        if norm_c > 1e-8:
            sims = sorted(
                (
                    (float(np.dot(concept_embedding, emb) / (norm_c * np.linalg.norm(emb))), domain)
                    for domain, emb in domain_embeddings.items()
                    if np.linalg.norm(emb) > 1e-8
                ),
                reverse=True,
            )
            if sims:
                best_sim, best_domain = sims[0]
                margin = best_sim - (sims[1][0] if len(sims) > 1 else -1.0)
                if best_sim >= MIN_CENTROID_SIMILARITY and margin >= MIN_CENTROID_MARGIN:
                    return best_domain, round(best_sim, 3), "embedding"

    return UNCERTAIN, None, "none"


def build_domain_centroid_embeddings(
    keyword_embeddings: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Centroid per domain from embeddings of its keyword phrases.

    ``keyword_embeddings`` must be keyed by the keyword strings exactly as in
    DOMAINS (lower case). Missing keywords are skipped.
    """
    centroids: dict[str, np.ndarray] = {}
    for domain, keywords in DOMAINS.items():
        vecs = [keyword_embeddings[kw] for kw in keywords if kw in keyword_embeddings]
        if vecs:
            centroid = np.mean(vecs, axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 1e-8:
                centroids[domain] = centroid / norm
    return centroids


def classify_all_concepts(
    concepts: list[str],
    concept_embeddings: Optional[dict[str, np.ndarray]] = None,
    embed_fn: Optional[Callable[[list[str]], dict[str, np.ndarray]]] = None,
    centroids: Optional[dict[str, np.ndarray]] = None,
) -> dict[str, dict]:
    """
    Classify concepts. Returns {concept: {"domain", "confidence", "method"}}.

    When concept embeddings exist, keyword phrases are embedded with ``embed_fn``
    (default: services.embeddings.embed_concepts) to build domain centroids,
    unless precomputed ``centroids`` are supplied.
    """
    if centroids is None:
        centroids = domain_centroids(concept_embeddings, embed_fn)
    result: dict[str, dict] = {}
    for c in concepts:
        emb = concept_embeddings.get(c) if concept_embeddings else None
        domain, conf, method = classify_concept_domain_detailed(c, emb, centroids)
        result[c] = {"domain": domain, "confidence": conf, "method": method}
    return result


def domain_centroids(
    concept_embeddings: Optional[dict[str, np.ndarray]],
    embed_fn: Optional[Callable[[list[str]], dict[str, np.ndarray]]] = None,
) -> dict[str, np.ndarray]:
    if not concept_embeddings:
        return {}
    if embed_fn is None:
        from services.embeddings import embed_concepts as embed_fn  # type: ignore[assignment]
    keywords = sorted({kw for kws in DOMAINS.values() for kw in kws})
    try:
        return build_domain_centroid_embeddings(embed_fn(keywords) or {})
    except Exception as exc:  # pragma: no cover - model failure
        logger.warning("Domain centroid embedding failed: %s", exc)
        return {}


CROSS_DOMAIN_WEIGHTS = {"domain_distance": 0.40, "semantic": 0.30, "gap": 0.20, "temporal": 0.10}


def compute_cross_domain_score(
    domain_a: str,
    domain_b: str,
    semantic_compatibility: Optional[float],
    gap_score: Optional[float] = None,
    temporal_emergence: Optional[float] = None,
    centroids: Optional[dict[str, np.ndarray]] = None,
) -> float:
    """Heuristic cross-domain score; missing components are left out (weights renormalised)."""
    components = {"domain_distance": get_domain_distance(domain_a, domain_b, centroids)}
    if semantic_compatibility is not None:
        components["semantic"] = float(np.clip(semantic_compatibility, 0.0, 1.0))
    if gap_score is not None:
        components["gap"] = float(np.clip(gap_score, 0.0, 1.0))
    if temporal_emergence is not None:
        components["temporal"] = float(np.clip(temporal_emergence, 0.0, 1.0))
    total_w = sum(CROSS_DOMAIN_WEIGHTS[k] for k in components)
    score = sum(CROSS_DOMAIN_WEIGHTS[k] * v for k, v in components.items()) / total_w
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def extract_cross_domain_discoveries(
    candidates: list[dict],
    concept_domains: dict[str, dict],
    min_cross_domain_score: float = 0.45,
    top_k: int = 10,
    centroids: Optional[dict[str, np.ndarray]] = None,
) -> list[dict]:
    """
    Candidate pairs whose concepts belong to two different, confidently
    classified domains, ranked by the heuristic cross-domain score.

    Uses only evidence already attached to each candidate: a research-gap score
    only if a gap was detected (``research_gap.detected``), the SE-TGN score only
    if SE-TGN contributed (``setgn_active``), and supporting papers from the
    candidate's provenance record.
    """
    discoveries: list[dict] = []
    for cand in candidates:
        ca, cb = cand.get("concept_a", ""), cand.get("concept_b", "")
        dom_a = concept_domains.get(ca, {}).get("domain", UNCERTAIN)
        dom_b = concept_domains.get(cb, {}).get("domain", UNCERTAIN)
        if dom_a == dom_b or UNCERTAIN in (dom_a, dom_b) or "Unknown" in (dom_a, dom_b):
            continue

        sem = cand.get("semantic_similarity")
        gap = cand.get("research_gap") if isinstance(cand.get("research_gap"), dict) else None
        gap_score = gap.get("score") if gap and gap.get("detected") else None
        temporal = cand.get("setgn_score") if cand.get("setgn_active") else None

        score = compute_cross_domain_score(dom_a, dom_b, sem, gap_score, temporal, centroids)
        if score < min_cross_domain_score:
            continue
        evidence = cand.get("evidence") or {}
        supporting = [
            {
                "paper_id": p.get("paper_id"),
                "title": p.get("title"),
                "year": p.get("year"),
                "evidence_type": p.get("evidence_type"),
            }
            for p in evidence.get("supporting_papers", [])
            if p.get("paper_id")
        ]
        discoveries.append({
            "concept_a": ca,
            "domain_a": dom_a,
            "concept_b": cb,
            "domain_b": dom_b,
            "cross_domain_score": score,
            "score_type": "heuristic",
            "components_used": [k for k, v in (
                ("domain_distance", True), ("semantic", sem is not None),
                ("gap", gap_score is not None), ("temporal", temporal is not None)) if v],
            "semantic_compatibility": None if sem is None else round(float(sem), 4),
            "gap_score": gap_score,
            "domain_distance": round(get_domain_distance(dom_a, dom_b, centroids), 3),
            "domain_distance_source": "domain centroid embeddings" if centroids else "heuristic table",
            "base_candidate_score": cand.get("candidate_score"),
            "supporting_papers": supporting,
        })

    discoveries.sort(key=lambda x: x["cross_domain_score"], reverse=True)
    return discoveries[:top_k]
