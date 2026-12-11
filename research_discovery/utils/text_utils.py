"""
text_utils.py
─────────────
Text normalization helpers used throughout PaperGraph.

Provides:
- ACADEMIC_STOPWORDS: generic academic terms to filter out from concept lists
- SYNONYM_MAP: canonical forms for common abbreviations / variants
- normalize_concept(): function-word stripping, singularisation, synonym
  resolution and acronym-preserving casing
- concept_tokens(), singularize(): helpers for near-duplicate detection
- clean_text(): basic whitespace / punctuation cleaning (currently unused)
- is_valid_concept(): filter check combining length + stopword + digit-only tests
"""

from __future__ import annotations

import re
import unicodedata

# ─────────────────────────────────────────────────────────────
# Generic academic stopwords — concepts that appear in nearly
# every research paper and therefore carry no discriminative
# signal for cross-paper relationship discovery.
# ─────────────────────────────────────────────────────────────
ACADEMIC_STOPWORDS: set[str] = {
    # Paper structure
    "paper", "study", "work", "research", "article", "report",
    "review", "survey", "analysis", "analyses", "experiment",
    "experiments", "evaluation", "evaluations", "implementation",
    "approach", "method", "methods", "methodology", "technique",
    "techniques", "framework", "system", "systems", "process",
    "processes", "procedure", "procedures", "algorithm", "algorithms",
    # Generic descriptors
    "novel", "new", "proposed", "existing", "previous", "current",
    "recent", "state", "art", "based", "using", "used", "use",
    "data", "dataset", "datasets", "model", "models", "result",
    "results", "performance", "accuracy", "efficiency", "problem",
    "task", "tasks", "solution", "solutions", "challenge", "challenges",
    "issue", "issues", "aspect", "aspects", "feature", "features",
    "application", "applications", "example", "examples", "case",
    "cases", "scenario", "scenarios", "sample", "samples",
    # Common verbs turned nouns
    "training", "testing", "learning", "classification", "prediction",
    "detection", "recognition", "generation", "extraction", "selection",
    # Quantitative generics
    "number", "value", "values", "set", "sets", "size", "level",
    "rate", "rates", "measure", "measures", "metric", "metrics",
    "score", "scores", "weight", "weights", "parameter", "parameters",
    # Sections
    "introduction", "conclusion", "conclusions", "abstract",
    "discussion", "related", "background", "contribution",
    "contributions", "summary", "overview", "objective", "objectives",
    # Misc
    "however", "therefore", "thus", "furthermore", "moreover",
    "although", "despite", "since", "while", "fact", "show",
    "shows", "shown", "demonstrate", "demonstrates", "demonstrated",
    "improve", "improves", "improved", "improvement", "improvements",
    "achieve", "achieves", "achieved", "obtain", "obtains", "obtained",
    "compare", "compared", "comparison", "outperform", "outperforms",
    "significant", "significantly", "effective", "effectively",
    "efficient", "efficiently", "high", "low", "large", "small",
    "good", "best", "better", "first", "second", "third",
    "also", "well", "different", "various", "many", "several",
    "both", "two", "three", "among", "including", "without",
    "proposed method", "our method", "this paper", "this work",
}

# ─────────────────────────────────────────────────────────────
# Synonym / abbreviation → canonical form mapping.
# Keys are lowercase; values are the display-ready canonical form.
# ─────────────────────────────────────────────────────────────
SYNONYM_MAP: dict[str, str] = {
    # Graph / Network
    "gnn": "Graph Neural Network",
    "graph neural network": "Graph Neural Network",
    "graph neural networks": "Graph Neural Network",
    "gcn": "Graph Convolutional Network",
    "graph convolutional network": "Graph Convolutional Network",
    "graph convolutional networks": "Graph Convolutional Network",
    "gat": "Graph Attention Network",
    "graph attention network": "Graph Attention Network",
    "graph attention networks": "Graph Attention Network",
    "temporal graph network": "Temporal Graph Network",
    "temporal graph networks": "Temporal Graph Network",
    "gae": "Graph Autoencoder",
    "graph autoencoder": "Graph Autoencoder",
    "kg": "Knowledge Graph",
    "knowledge graph": "Knowledge Graph",
    "knowledge graphs": "Knowledge Graph",
    # ML / DL
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "nn": "Neural Network",
    "neural network": "Neural Network",
    "neural networks": "Neural Network",
    "dnn": "Deep Neural Network",
    "deep neural network": "Deep Neural Network",
    "deep neural networks": "Deep Neural Network",
    "cnn": "Convolutional Neural Network",
    "convolutional neural network": "Convolutional Neural Network",
    "convolutional neural networks": "Convolutional Neural Network",
    "rnn": "Recurrent Neural Network",
    "recurrent neural network": "Recurrent Neural Network",
    "recurrent neural networks": "Recurrent Neural Network",
    "lstm": "Long Short-Term Memory",
    "lstms": "Long Short-Term Memory",
    "long short-term memory": "Long Short-Term Memory",
    "transformer": "Transformer",
    "transformers": "Transformer",
    "bert": "BERT",
    "rag": "RAG",
    "sbert": "SBERT",
    "sentence-bert": "Sentence-BERT",
    "graphrag": "GraphRAG",
    "self-rag": "Self-RAG",
    "retrieval-augmented generation": "Retrieval-Augmented Generation",
    "gpt": "GPT",
    "llm": "Large Language Model",
    "llms": "Large Language Model",
    "large language model": "Large Language Model",
    "large language models": "Large Language Model",
    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",
    "rl": "Reinforcement Learning",
    "reinforcement learning": "Reinforcement Learning",
    "fl": "Federated Learning",
    "federated learning": "Federated Learning",
    "tl": "Transfer Learning",
    "transfer learning": "Transfer Learning",
    # CV
    "cv": "Computer Vision",
    "computer vision": "Computer Vision",
    "object detection": "Object Detection",
    "image segmentation": "Image Segmentation",
    "image classification": "Image Classification",
    # Bio / Med
    "drug discovery": "Drug Discovery",
    "drug design": "Drug Design",
    "molecular graph": "Molecular Graph",
    "protein structure": "Protein Structure",
    "genomics": "Genomics",
    "proteomics": "Proteomics",
    "bioinformatics": "Bioinformatics",
    "electronic health record": "Electronic Health Record",
    "ehr": "Electronic Health Record",
    "clinical trial": "Clinical Trial",
    # NLP sub-tasks
    "named entity recognition": "Named Entity Recognition",
    "ner": "Named Entity Recognition",
    "relation extraction": "Relation Extraction",
    "sentiment analysis": "Sentiment Analysis",
    "question answering": "Question Answering",
    "qa": "Question Answering",
    "text classification": "Text Classification",
    "machine translation": "Machine Translation",
    # General CS
    "rec sys": "Recommender System",
    "recommendation system": "Recommender System",
    "recommender system": "Recommender System",
    "recommender systems": "Recommender System",
    "link prediction": "Link Prediction",
    "node classification": "Node Classification",
    "graph classification": "Graph Classification",
    "anomaly detection": "Anomaly Detection",
    "time series": "Time Series",
    "federated": "Federated Learning",
    "privacy": "Privacy",
    "explainability": "Explainability",
    "interpretability": "Interpretability",
    "xai": "Explainable AI",
    "explainable ai": "Explainable AI",
    "fairness": "Fairness",
    "robustness": "Robustness",
}


# Words that never start or end a concept phrase ("With Large Language Model").
LEADING_FUNCTION_WORDS: set[str] = {
    "a", "an", "the", "with", "without", "for", "of", "in", "on", "by", "to", "and",
    "or", "from", "via", "using", "our", "their", "its", "this", "that", "these",
    "those", "we", "why", "what", "how", "when", "where", "which", "who", "whose",
    "while", "both", "each", "all", "any", "some", "such", "novel", "new",
    "proposed", "existing", "recent", "current", "given", "as", "at", "into", "onto",
    "through", "toward", "towards", "between", "among", "across", "about", "if",
    "then", "also", "more", "most", "many", "several", "various", "unlike", "like",
    "since", "because", "however", "although", "here", "there", "thus", "hence",
}
TRAILING_FUNCTION_WORDS: set[str] = {
    "of", "for", "in", "on", "and", "or", "the", "a", "an", "with", "to", "by",
    "via", "using", "from", "as", "at",
}
# Lower-case words that are acronyms and must be displayed upper-case.
KNOWN_ACRONYMS: set[str] = {
    "ai", "ml", "dl", "nlp", "llm", "gnn", "gcn", "gat", "gae", "cnn", "rnn", "dnn",
    "lstm", "rag", "bert", "gpt", "api", "gpu", "cpu", "tpu", "rl", "cv", "xai", "ner",
    "qa", "ehr", "uav", "fpga", "iot", "se", "tgn", "llms", "kg", "mlp", "svm", "pca",
    "sql", "http", "json", "ui", "ux", "oop",
    # 4–5 letter acronyms that look like words (kept upper-case)
    "lime", "shap", "yolo", "adam", "bleu", "glue", "rouge", "llama", "nerf", "gans",
    "vae", "gan", "mae", "rmse", "auc", "roc", "ocr", "asr", "tts", "bpe", "mlops",
}
_VOWELS = set("aeiou")


def is_wordlike_caps(token: str) -> bool:
    """
    True for an all-caps token that is really an ordinary word set in capitals
    (section headings such as "REASONING", "AGENT", "SECURITY"), not an acronym.
    Heuristic: alphabetic, ≥4 letters, ≥2 vowels, and not a known acronym.
    """
    if not (token.isalpha() and token.isupper() and len(token) >= 4):
        return False
    low = token.lower()
    if low in KNOWN_ACRONYMS or (low.endswith("s") and low[:-1] in KNOWN_ACRONYMS):
        return False
    return sum(ch in _VOWELS for ch in low) >= 2


def _decap(token: str) -> str:
    return "-".join(p.lower() if is_wordlike_caps(p) else p for p in token.split("-"))
# Words ending in "s" that are already singular.
_INVARIANT_S_WORDS: set[str] = {
    "analysis", "basis", "axis", "thesis", "hypothesis", "diagnosis", "synthesis",
    "prognosis", "physics", "mathematics", "statistics", "genomics", "proteomics",
    "robotics", "economics", "linguistics", "ethics", "dynamics", "kinematics",
    "semantics", "pragmatics", "informatics", "bioinformatics", "analytics",
    "electronics", "optics", "graphics", "news", "series", "species", "bias", "gas",
    "lens", "corpus", "status", "campus", "virus", "bus", "consensus", "nexus",
    "radius", "focus", "census", "stimulus", "apparatus", "chaos", "cosmos", "atlas",
    "canvas", "alias", "various", "previous", "numerous", "this", "its", "his", "is",
    "was", "has", "does", "less", "across", "plus", "thus", "perhaps", "always",
    "metabolomics", "epigenetics", "genetics", "logistics", "mechanics", "acoustics",
    "photonics", "aerodynamics", "thermodynamics", "ergonomics", "diabetes", "measles",
    "lens", "process", "access", "success", "loss", "class", "business", "address",
    "progress", "stress", "express", "wireless", "robustness", "fairness",
    "awareness", "effectiveness", "correctness", "completeness", "darkness",
}

_TOKEN_SPLIT_RE = re.compile(r"[\s\-/]+")


def singularize(word: str) -> str:
    """Rule-based singular form of one lower-case English word."""
    w = word.lower()
    if len(w) <= 3 or w in _INVARIANT_S_WORDS or not w.endswith("s"):
        return w
    if w.endswith(("ness", "ss", "us", "is", "ics")):
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("sses", "xes", "ches", "shes", "zes")):
        return w[:-2]
    return w[:-1]


def concept_tokens(concept: str) -> list[str]:
    """Lower-case, singularised tokens (split on spaces, hyphens and slashes)."""
    return [singularize(t) for t in _TOKEN_SPLIT_RE.split(concept.strip().lower()) if t]


def _format_part(part: str) -> str:
    if not part:
        return part
    core = part[:-1] if len(part) > 2 and part.endswith("s") and part[:-1].isupper() else part
    if core.isupper() and len(core) >= 2:
        return core  # acronym (and plural acronym such as "LLMs" → "LLM")
    if any(ch.isupper() for ch in part[1:]):
        return part  # mixed case such as "GraphRAG", "PyTorch"
    lower = part.lower()
    if lower in KNOWN_ACRONYMS:
        return lower.upper()
    return lower[:1].upper() + lower[1:]


def _singularize_head(token: str) -> str:
    """Singularise the last hyphen part of a display token, preserving case."""
    parts = token.split("-")
    head = parts[-1]
    if len(head) > 2 and head.endswith("s") and head[:-1].isupper():
        parts[-1] = head[:-1]
    elif head.islower() or head[:1].isupper() and head[1:].islower():
        singular = singularize(head)
        parts[-1] = head[: len(singular)] if singular == head.lower()[: len(singular)] else singular
    return "-".join(parts)


def normalize_concept(concept: str) -> str:
    """
    Return the canonical display form of a concept string.

    1. Collapse whitespace and strip surrounding punctuation.
    2. Remove leading/trailing function words ("With Large Language Model" →
       "Large Language Model").
    3. Singularise the head noun ("End-Users" → "End-User", "LLMs" → "LLM").
    4. Resolve synonyms/abbreviations via SYNONYM_MAP.
    5. Title-case words while preserving acronyms and mixed-case terms
       ("AI-Driven", "SE-TGN", "GraphRAG"); words set in capitals
       ("REASONING") are treated as ordinary words.
    6. Reject fragments of hyphenated phrases ("To-End") by returning "".
    """
    text = re.sub(r"\s+", " ", str(concept)).strip(" \t\n.,;:()[]{}'\"")
    tokens = [_decap(t) for t in text.split(" ")]
    while tokens and tokens[0].lower() in LEADING_FUNCTION_WORDS:
        tokens.pop(0)
    while tokens and tokens[-1].lower() in TRAILING_FUNCTION_WORDS:
        tokens.pop()
    if not tokens:
        return ""
    # Fragments cut out of hyphenated phrases ("To-End" from "End-to-End").
    if tokens[0].split("-")[0].lower() in LEADING_FUNCTION_WORDS \
            or tokens[-1].split("-")[-1].lower() in TRAILING_FUNCTION_WORDS:
        return ""

    raw_key = " ".join(tokens).lower()
    if raw_key in SYNONYM_MAP:
        return SYNONYM_MAP[raw_key]

    tokens[-1] = _singularize_head(tokens[-1])
    key = " ".join(tokens).lower()
    if key in SYNONYM_MAP:
        return SYNONYM_MAP[key]

    return " ".join("-".join(_format_part(p) for p in tok.split("-")) for tok in tokens)


def clean_text(text: str) -> str:
    """
    Normalize unicode, collapse whitespace, and remove control characters.
    Preserves sentence-ending punctuation.
    """
    # Normalize unicode (e.g. ligatures, fancy quotes)
    text = unicodedata.normalize("NFKD", text)
    # Remove control characters except newlines and tabs
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    # Collapse multiple spaces / tabs to a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse more than 2 consecutive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_valid_concept(concept: str, min_length: int = 3, max_length: int = 60) -> bool:
    """
    Return True if the concept string passes basic quality filters:
    - Length between min_length and max_length characters
    - Not exclusively digits / punctuation
    - Not in ACADEMIC_STOPWORDS (normalized)
    - Not a single character after stripping
    """
    stripped = concept.strip()
    if len(stripped) < min_length or len(stripped) > max_length:
        return False
    # Reject digit-only tokens
    if re.fullmatch(r"[\d\s\W]+", stripped):
        return False
    lower = stripped.lower()
    # Check stopwords (also check the normalized form)
    if lower in ACADEMIC_STOPWORDS:
        return False
    normalized_lower = normalize_concept(stripped).lower()
    if normalized_lower in ACADEMIC_STOPWORDS:
        return False
    return True


def extract_noun_phrases(text: str) -> list[str]:
    """
    Lightweight regex-based noun-phrase extraction — no external NLP libs required.

    Captures patterns like:
    - Capitalized multi-word sequences (e.g. "Graph Neural Network")
    - Acronym-like tokens (2–8 uppercase letters)
    - Hyphenated technical terms (e.g. "semi-supervised")

    Returns a deduplicated list of raw phrase strings.
    """
    phrases: list[str] = []

    # Pattern 1: sequences of 1–5 capitalized/title-case words
    capitalized_seq = re.findall(
        r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,4})\b",
        text,
    )
    phrases.extend(capitalized_seq)

    # Pattern 2: all-caps acronyms (2–8 letters, not mid-sentence noise)
    acronyms = re.findall(r"\b[A-Z]{2,8}\b", text)
    phrases.extend(acronyms)

    # Pattern 3: hyphenated technical terms (e.g. semi-supervised, multi-layer)
    hyphenated = re.findall(
        r"\b[a-z]+-[a-z]+(?:-[a-z]+)?\b",
        text,
    )
    phrases.extend(hyphenated)

    # Deduplicate preserving first-seen order
    seen: set[str] = set()
    result: list[str] = []
    for p in phrases:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result
