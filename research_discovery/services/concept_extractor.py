"""
concept_extractor.py
────────────────────
Extracts, normalizes, and filters domain concepts from research papers.

Role in the pipeline
--------------------
Analogous to the keyword co-occurrence event preparation step in the base paper
(SE-TGN expects tokenized concept nodes). Here we produce concept nodes for the
much smaller NetworkX graph built from 5–10 PDFs.

Strategy
--------
1. Extract noun phrases from each paper's title + abstract + main body using
   regex heuristics (no NLTK/spaCy required).
2. Reject boilerplate, venue/publisher names, generic words and modifier-only
   terms ("AI-Driven", "Cross-Agent").
3. Normalise: strip leading function words, singularise the head noun,
   resolve synonyms, keep acronyms upper-case (utils.text_utils).
4. Count term frequency per paper (stored as ``paper["concept_frequencies"]``).
5. Select at most ``top_n`` concepts with fair coverage: papers take turns
   choosing their best remaining concept (shared concepts first, then the most
   frequent), so no paper is dropped because of upload order.

There is no LLM refinement step.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Optional

from collections import Counter

from utils.text_utils import (
    is_wordlike_caps,
    SYNONYM_MAP,
    concept_tokens,
    extract_noun_phrases,
    is_valid_concept,
    normalize_concept,
)

logger = logging.getLogger(__name__)

# Minimum character length for a concept to be kept
_MIN_CONCEPT_LEN = 3
# Maximum character length
_MAX_CONCEPT_LEN = 60
# A concept must appear in at least this many papers to be kept in the graph
_DEFAULT_MIN_PAPER_FREQ = 1

# These terms are useful for locating document metadata, but are not useful
# concept nodes when they occur in a paper's extracted text.
_BOILERPLATE_PHRASES = {
    "acknowledgments", "acknowledgements", "appendix", "appendices",
    "author contributions", "bibliography", "conflict of interest",
    "copyright", "declaration", "funding", "references", "see appendix",
    "introduction", "related work", "background", "conclusion",
    "see section", "see table", "long beach", "computer science",
    "neural information processing systems", "strategic missions",
    "end-to-end", "mini-batch", "feed-forward", "element-wise",
    "left-to-right", "state-of-the-art", "rouge-l", "two-layer",
    "state-of-the", "of-the-art", "real-world", "large-scale",
    "pre-trained", "pre-train", "input-output", "up-to-date",
    "sub-optimal", "non-parametric", "sequence-to-sequence", "encoder-decoder",
    "sentence-pair", "token-level", "question-answering", "cross-entropy",
    "max-pooling", "point-wise", "per-layer", "set-up", "run-time",
}
_NON_CONCEPT_ACRONYMS = {
    "acm", "arxiv", "cpu", "gpu", "gpus", "ieee", "nips", "sep", "usa", "uk", "doi",
    "isbn", "issn", "pp", "vol", "eds", "phd", "msc", "llc", "inc", "ltd",
}
# Venue, publisher and institution words: phrases containing them are metadata.
_VENUE_WORDS = {
    "transactions", "surveys", "letters", "proceedings", "journal", "conference",
    "symposium", "workshop", "press", "publisher", "publishers", "university",
    "institute", "department", "school", "college", "society", "association",
    "springer", "elsevier", "wiley", "arxiv", "preprint", "editor", "editors",
}
# Single hyphenated tokens built only from a prefix or a participle are modifiers,
# not concepts ("Cross-Agent", "AI-Generated"); multi-word phrases are kept.
_MODIFIER_PREFIXES = {
    "inter", "intra", "cross", "multi", "non", "pre", "post", "self", "semi", "sub",
    "co", "anti", "over", "under", "re", "de", "un", "mid", "out", "well", "high",
    "low", "long", "short", "top", "full", "half", "single", "double", "first",
    "second", "third", "hands", "user", "human", "task", "domain", "data", "model",
}
_MODIFIER_SUFFIXES = {
    "driven", "based", "aware", "oriented", "specific", "free", "like", "wise",
    "level", "scale", "grained", "agnostic", "related", "dependent", "independent",
    "intensive", "friendly", "centric", "ready", "only", "time", "on", "off", "up",
    "out", "in",
}
_MALFORMED_TERM_RE = re.compile(r"^(?:[A-Za-z]+(?:base|large|small))$")
_BOILERPLATE_WORDS = {
    "accepted", "available", "chapter", "conference", "copyright",
    "figure", "fig", "international", "issue", "journal", "license",
    "long", "page", "pages", "papers", "permission", "proceedings",
    "published", "section", "short", "submitted", "table", "volume", "workshop",
}
_BOILERPLATE_PREFIXES = (
    "in proceedings", "in advances", "advances in", "published in",
    "proceedings of", "international conference on",
    "international joint conference",
)
_GENERIC_SINGLE_WORDS = {
    "a", "about", "all", "also", "an", "and", "any", "are", "as", "at",
    "based", "be", "because", "been", "before", "being", "between", "both",
    "but", "by", "can", "could", "each", "either", "else", "english", "especially",
    "even", "every", "finally", "first", "for", "from", "further", "given", "has",
    "have", "he", "her", "here", "how", "if", "in", "instead", "into", "is", "it",
    "its", "just", "long", "may", "method", "more", "most", "much", "must", "my",
    "neural", "no", "nor", "not", "note", "of", "on", "one", "only", "or", "other",
    "our", "out", "over", "same", "second", "she", "short", "since", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "using", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "with", "would",
    "you", "your", "advances", "input", "output", "result", "results",
}
_SCIENTIFIC_SINGLE_WORDS = {
    "attention", "clustering", "embedding", "embeddings", "graph", "optimization", "reasoning",
    "retrieval", "transformer", "transformers",
}
_SECTION_STOP_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\s*)?(?:references|bibliography|acknowledg(?:e)?ments?|"
    r"appendix|appendices|author contributions|funding|conflict of interest|"
    r"declaration|copyright)\s*[:.]?\s*$",
    re.IGNORECASE,
)
_PAGE_NUMBER_RE = re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$")
_MIXED_CASE_TERM_RE = re.compile(r"\b[A-Za-z]+(?:[A-Z][A-Za-z]+)+\b")
_TITLE_HYPHENATED_RE = re.compile(r"\b[A-Za-z]+(?:-[A-Za-z]+)+\b")
_HYPHENATED_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-z]+\s+){0,2}[A-Za-z]+(?:-[A-Za-z]+)+"
    r"(?:\s+[A-Z][a-z]+){0,2}\b"
)


def _main_body_text(text: str) -> str:
    """Remove back matter and repeated short PDF layout lines."""
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    counts: dict[str, int] = defaultdict(int)
    for line in lines:
        key = re.sub(r"\s+", " ", line).lower()
        if line and len(line) <= 120 and len(line.split()) <= 14:
            counts[key] += 1

    kept: list[str] = []
    for line in lines:
        if _SECTION_STOP_RE.match(line):
            break
        if not line or _PAGE_NUMBER_RE.match(line):
            continue
        normalized_line = re.sub(r"\s+", " ", line).lower()
        is_metadata_line = (
            len(line) <= 120
            and not re.search(r"[.!?]", line)
            and any(marker in normalized_line for marker in _BOILERPLATE_PREFIXES)
        )
        if is_metadata_line:
            continue
        key = re.sub(r"\s+", " ", line).lower()
        if counts[key] > 1 and len(line.split()) <= 14:
            continue
        kept.append(line)
    return "\n".join(kept)


def _raw_candidate_occurrences(text: str) -> list[str]:
    """Phrase occurrences per line (duplicates kept, for term frequency)."""
    occurrences: list[str] = []
    for line in text.splitlines() or [text]:
        found = (
            extract_noun_phrases(line)
            + _MIXED_CASE_TERM_RE.findall(line)
            + _TITLE_HYPHENATED_RE.findall(line)
            + _HYPHENATED_PHRASE_RE.findall(line)
        )
        # The patterns overlap; count each distinct phrase once per line.
        occurrences.extend(dict.fromkeys(found))
    return occurrences


def _raw_candidates(text: str) -> list[str]:
    """Distinct phrase forms that the lightweight extractor can recognize."""
    seen: set[str] = set()
    result: list[str] = []
    for candidate in _raw_candidate_occurrences(text):
        key = candidate.lower()
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def _is_boilerplate_phrase(phrase: str) -> bool:
    lower = re.sub(r"\s+", " ", phrase.strip().lower())
    words = set(re.findall(r"[a-z]+", lower))
    if lower in _BOILERPLATE_PHRASES or lower in _BOILERPLATE_PREFIXES:
        return True
    if any(lower.startswith(prefix) for prefix in _BOILERPLATE_PREFIXES):
        return True
    if any(token in lower for token in _BOILERPLATE_PHRASES):
        return True
    if words and words.intersection({"introduction", "references", "appendix", "figure", "table"}) \
            and words != {"figure"}:
        return True
    return bool(words) and words.issubset(_BOILERPLATE_WORDS)


def _is_modifier_only(raw: str, lower: str) -> bool:
    """True for single hyphenated modifiers such as 'Cross-Agent' or 'AI-Generated'."""
    if " " in raw.strip() or "-" not in raw or lower in SYNONYM_MAP:
        return False
    parts = [p for p in lower.split("-") if p]
    if len(parts) < 2:
        return False
    last = parts[-1]
    if last in _MODIFIER_SUFFIXES or (last.endswith("ed") and len(last) > 4):
        return True
    return len(parts) == 2 and parts[0] in _MODIFIER_PREFIXES


def _is_candidate(phrase: str, source: str = "") -> bool:
    """Apply quality checks without requiring an NLP model."""
    if not is_valid_concept(phrase, _MIN_CONCEPT_LEN, _MAX_CONCEPT_LEN):
        return False
    if _is_boilerplate_phrase(phrase):
        return False

    normalized = normalize_concept(phrase)
    if not normalized or not is_valid_concept(normalized, _MIN_CONCEPT_LEN, _MAX_CONCEPT_LEN):
        return False
    lower = normalized.lower()
    word_list = re.findall(r"[a-z]+", lower)
    words = set(word_list)
    if not words:
        return False
    if words & _VENUE_WORDS:
        return False
    if _is_modifier_only(normalized, lower):
        return False
    if len(words) == 1:
        raw = phrase.strip()
        # Upper-case words such as section headings ("REASONING") are not acronyms.
        is_acronym = bool(re.fullmatch(r"[A-Z][A-Z0-9-]{1,8}", raw)) and not is_wordlike_caps(raw)
        is_mixed_case = bool(_MIXED_CASE_TERM_RE.fullmatch(raw))
        is_known_term = lower in _SCIENTIFIC_SINGLE_WORDS or lower in SYNONYM_MAP
        if (
            lower in _GENERIC_SINGLE_WORDS
            or lower in _BOILERPLATE_WORDS
            or lower in _NON_CONCEPT_ACRONYMS
            or _MALFORMED_TERM_RE.fullmatch(raw)
        ):
            return False
        return is_acronym or is_mixed_case or is_known_term

    if words.intersection(_NON_CONCEPT_ACRONYMS):
        return False  # was `return True` (audit BUG-05): venue/location acronyms

    # A phrase with a venue/document marker is metadata even when it contains
    # a legitimate title such as "Neural Information Processing Systems".
    if any(marker in lower for marker in _BOILERPLATE_PREFIXES):
        return False
    if word_list and word_list[0] in {"journal", "proceedings", "conference", "workshop", "volume"}:
        return False
    return True


def _prefer_long_phrases(concepts: list[str]) -> list[str]:
    """
    Drop a single generic word when a longer phrase in the same paper contains
    it ("Network" when "Graph Neural Network" exists). Multi-word concepts,
    acronyms and known terms are kept; near-duplicate *pairs* are filtered later
    at ranking time. Uses an inverted index instead of all-pairs comparison.
    """
    token_sets = {c: set(concept_tokens(c)) for c in concepts}
    containing: dict[str, int] = defaultdict(int)
    for words in token_sets.values():
        if len(words) > 1:
            for w in words:
                containing[w] += 1
    result: list[str] = []
    for concept in concepts:
        words = token_sets[concept]
        is_protected = concept.isupper() or concept.lower() in SYNONYM_MAP or len(words) != 1
        if not is_protected and containing.get(next(iter(words)), 0) > 0:
            continue
        result.append(concept)
    return result


def extract_concept_counts(paper: dict) -> dict[str, int]:
    """
    Extract normalised concepts with their term frequency (number of text lines
    mentioning them) from one paper. Order follows first appearance.
    """
    text_sources = [
        paper.get("title", ""),
        paper.get("abstract", ""),
        _main_body_text(paper.get("full_text", "")),
    ]
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    verdicts: dict[str, Optional[str]] = {}
    for text in text_sources:
        for phrase in _raw_candidate_occurrences(text):
            if phrase not in verdicts:
                verdicts[phrase] = normalize_concept(phrase) if _is_candidate(phrase) else None
            canonical = verdicts[phrase]
            if canonical:
                key = canonical.lower()
                display.setdefault(key, canonical)
                counts[key] += 1
    kept = _prefer_long_phrases(list(display.values()))
    return {c: counts[c.lower()] for c in kept}


def extract_concepts_from_paper(paper: dict) -> list[str]:
    """Deduplicated, normalised concepts of one paper (see extract_concept_counts)."""
    return list(extract_concept_counts(paper))


def _fair_selection(
    paper_counts: dict[str, dict[str, int]],
    concept_papers: dict[str, set[str]],
    eligible: set[str],
    top_n: Optional[int],
) -> set[str]:
    """
    Round-robin selection: each paper in turn picks its best remaining concept,
    ranked by (number of papers containing it, term frequency in the paper,
    alphabetical). Guarantees every paper contributes concepts.
    """
    if top_n is None or len(eligible) <= top_n:
        return set(eligible)
    queues: list[list[str]] = []
    for pid, counts in paper_counts.items():
        lower_counts = {c.lower(): n for c, n in counts.items()}
        ranked = sorted(
            (k for k in lower_counts if k in eligible),
            key=lambda k: (-len(concept_papers[k]), -lower_counts[k], k),
        )
        queues.append(ranked)
    selected: set[str] = set()
    positions = [0] * len(queues)
    while len(selected) < top_n and any(p < len(q) for p, q in zip(positions, queues)):
        for i, queue in enumerate(queues):
            while positions[i] < len(queue) and queue[positions[i]] in selected:
                positions[i] += 1
            if positions[i] < len(queue) and len(selected) < top_n:
                selected.add(queue[positions[i]])
                positions[i] += 1
    return selected


def extract_all_concepts(
    papers: list[dict],
    min_paper_freq: int = _DEFAULT_MIN_PAPER_FREQ,
    top_n: Optional[int] = 80,
) -> tuple[list[dict], dict[str, list[str]]]:
    """
    Extract concepts from all papers, apply frequency filtering, and
    update each paper dict in-place with its 'concepts' list.

    Parameters
    ----------
    papers         : list of paper dicts (modified in-place)
    min_paper_freq : concept must appear in at least this many papers
    top_n          : keep only the top-N concepts by cross-paper frequency
                     (None = keep all passing the frequency threshold)

    Returns
    -------
    (papers, concept_to_paper_ids)
    papers               : updated in-place with populated 'concepts' list
    concept_to_paper_ids : mapping from canonical concept → list of paper_ids
                           that mention it
    """
    # Step 1: extract normalised concepts and term frequencies per paper
    paper_counts: dict[str, dict[str, int]] = {}
    for paper in papers:
        paper_counts[paper["paper_id"]] = extract_concept_counts(paper)
    paper_concepts = {pid: list(counts) for pid, counts in paper_counts.items()}

    # Step 2: cross-paper membership (concept → set of paper_ids)
    concept_papers: dict[str, set[str]] = defaultdict(set)
    for paper_id, concepts in paper_concepts.items():
        for concept in concepts:
            concept_papers[concept.lower()].add(paper_id)

    canonical_lookup: dict[str, str] = {}
    for paper in papers:
        for concept in paper_concepts[paper["paper_id"]]:
            canonical_lookup.setdefault(concept.lower(), concept)

    # Step 3: filter by min_paper_freq
    eligible = {
        lower for lower, paper_ids in concept_papers.items()
        if len(paper_ids) >= min_paper_freq
    }

    # Step 4: fair top-N selection across papers
    qualifying_concepts = _fair_selection(paper_counts, concept_papers, eligible, top_n)

    logger.info(
        "Concept extraction: %d total raw concepts → %d after filtering",
        len(canonical_lookup),
        len(qualifying_concepts),
    )

    # Step 5: update paper dicts and build the output mapping
    concept_to_paper_ids: dict[str, list[str]] = {}
    for lower_key in sorted(qualifying_concepts):
        canonical = canonical_lookup.get(lower_key, lower_key.title())
        paper_ids = sorted(concept_papers[lower_key])
        concept_to_paper_ids[canonical] = paper_ids

    for paper in papers:
        paper_id = paper["paper_id"]
        paper["concepts"] = [
            canonical_lookup.get(c.lower(), c)
            for c in paper_concepts[paper_id]
            if c.lower() in qualifying_concepts
        ]
        paper["concept_frequencies"] = {
            canonical_lookup.get(c.lower(), c): n
            for c, n in paper_counts[paper_id].items()
            if c.lower() in qualifying_concepts
        }

    return papers, concept_to_paper_ids



