"""
embeddings.py
─────────────
Sentence-transformer embeddings for PaperGraph.

Loads `all-MiniLM-L6-v2` (384-dim) and embeds concept strings. Paper-level
events use the mean of a paper's concept embeddings (see temporal_graph.py);
there is no separate per-paper title/abstract embedding.

Model loading is lazy, thread-safe and attempted at most once per process:
``is_available()`` reports whether the model actually loaded (or is still
untried), not merely whether the package is installed. ``warm_up()`` lets the
API load the model at startup instead of inside the first analysis.

If the model is unavailable, embedding functions return {} and the pipeline
excludes the semantic signal (it is never replaced by zeros in the ranking).
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer

    _ST_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    _ST_AVAILABLE = False
    logger.warning("sentence-transformers not installed — semantic similarity disabled.")

_MODEL_NAME = "all-MiniLM-L6-v2"
_model: Optional["SentenceTransformer"] = None  # type: ignore[type-arg]
_load_failed: Optional[str] = None
_LOAD_LOCK = threading.Lock()
_ENCODE_LOCK = threading.Lock()


def get_model() -> Optional["SentenceTransformer"]:  # type: ignore[type-arg]
    """Load (once, thread-safely) and return the model, or None if unavailable."""
    global _model, _load_failed
    if not _ST_AVAILABLE or _load_failed:
        return None
    if _model is not None:
        return _model
    with _LOAD_LOCK:
        if _model is None and not _load_failed:
            logger.info("Loading embedding model '%s' …", _MODEL_NAME)
            try:
                _model = SentenceTransformer(_MODEL_NAME)
                logger.info("Embedding model loaded.")
            except Exception as exc:
                _load_failed = str(exc)
                logger.warning("Failed to load embedding model: %s", exc)
    return _model


def warm_up() -> bool:
    """Load the model now (e.g. at API startup). Returns availability."""
    return get_model() is not None


def embed_concepts(concepts: list[str]) -> dict[str, np.ndarray]:
    """384-dim embedding per concept string; {} if the model is unavailable."""
    model = get_model()
    if model is None or not concepts:
        return {}
    try:
        with _ENCODE_LOCK:
            embeddings = model.encode(list(concepts), show_progress_bar=False, convert_to_numpy=True)
        return {concept: emb for concept, emb in zip(concepts, embeddings)}
    except Exception as exc:
        logger.warning("Concept embedding failed: %s", exc)
        return {}


def is_available() -> bool:
    """
    True if the package is installed and the model has not failed to load.
    (Before the first load attempt this is optimistic; call warm_up() to know.)
    """
    return _ST_AVAILABLE and not _load_failed


def status() -> dict:
    """Detailed status for the API."""
    return {
        "installed": _ST_AVAILABLE,
        "loaded": _model is not None,
        "load_error": _load_failed,
        "model": _MODEL_NAME,
    }
