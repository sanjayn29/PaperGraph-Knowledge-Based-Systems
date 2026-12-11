"""
user_feedback.py
────────────────
Human-in-the-loop feedback and personalised re-ranking for PaperGraph.

Researchers can mark recommendations (Useful, High Value, Irrelevant, Save).
The feedback re-ranks candidates *within the same analysis context*; it never
retrains SE-TGN, the GCN, or any other model.

Personalisation formula (only applied once feedback exists):
    PersonalizedScore = 0.70 * OriginalCandidateScore
                      + 0.15 * UserPreferenceScore
                      + 0.15 * FeedbackSimilarityScore

Storage guarantees (audit findings BUG-11, BUG-12, TEST-01)
─────────────────────────────────────────────────────────────
* Writes are atomic (temp file + ``os.replace``) and serialised with a lock.
* A corrupt store is **never** silently replaced by an empty one. The bad file
  is copied to ``user_feedback.corrupt-<timestamp>.json`` and a
  ``FeedbackStoreError`` is raised, so no later save can overwrite real data.
* Feedback is idempotent: one entry per (context, candidate pair). Re-sending
  the same feedback changes nothing; sending a different type replaces the old
  one. Profile weights are always recomputed from these entries, so repeated
  clicks cannot stack weight.
* The store location comes from ``PAPERGRAPH_DATA_DIR`` (default
  ``research_discovery/data``) so tests and deployments can isolate it.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from utils.json_utils import safe_json_dump

logger = logging.getLogger(__name__)

_DATA_DIR = Path(
    os.getenv("PAPERGRAPH_DATA_DIR") or Path(__file__).resolve().parent.parent / "data"
)
_FEEDBACK_FILE = _DATA_DIR / "user_feedback.json"
_STORE_LOCK = threading.RLock()

WEIGHT_ORIGINAL = 0.70
WEIGHT_PREFERENCE = 0.15
WEIGHT_SIMILARITY = 0.15

FEEDBACK_WEIGHTS: dict[str, float] = {
    "highly_relevant": 1.0,
    "interesting": 0.6,
    "saved": 0.4,
    "not_relevant": -0.8,
}


class FeedbackStoreError(RuntimeError):
    """The feedback store exists but cannot be read safely."""


def _now() -> str:
    return datetime.now().isoformat()


def _empty_profile() -> dict:
    """Return an empty feedback profile."""
    return {
        "preferred_concepts": {},
        "preferred_domains": {},
        "disliked_concepts": {},
        "feedback_history": [],
        "last_updated": _now(),
    }


def _feedback_path() -> Path:
    # Read the module attribute at call time so tests can patch it.
    return Path(_FEEDBACK_FILE)


def _backup_corrupt_file(path: Path) -> Optional[Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = path.with_name(f"{path.stem}.corrupt-{stamp}{path.suffix}")
    try:
        shutil.copy2(path, backup)
        return backup
    except OSError as exc:  # pragma: no cover - depends on the filesystem
        logger.error("Could not back up corrupt feedback store %s: %s", path, exc)
        return None


def _load_feedback_store() -> dict:
    """
    Load the whole feedback store.

    Returns an empty store only when the file does not exist. If it exists but
    cannot be parsed, it is backed up and ``FeedbackStoreError`` is raised.
    """
    path = _feedback_path()
    if not path.exists():
        return _empty_profile()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        backup = _backup_corrupt_file(path)
        logger.error(
            "Feedback store %s is corrupt (%s). A copy was saved to %s. "
            "The original file was left untouched.",
            path, exc, backup,
        )
        raise FeedbackStoreError(
            "The feedback store is corrupt and was not modified. "
            f"A backup copy was saved as '{backup.name if backup else 'unavailable'}'."
        ) from exc
    except OSError as exc:
        raise FeedbackStoreError(f"The feedback store could not be read: {exc}") from exc
    if not isinstance(data, dict):
        backup = _backup_corrupt_file(path)
        raise FeedbackStoreError(
            "The feedback store has an unexpected format and was not modified. "
            f"Backup: '{backup.name if backup else 'unavailable'}'."
        )
    return data


def _write_store(store: dict) -> None:
    store["last_updated"] = _now()
    if not safe_json_dump(store, _feedback_path()):
        raise FeedbackStoreError("The feedback store could not be written.")


def _load_user_profile(context_id: Optional[str] = None) -> dict:
    """Load a context-scoped profile (or the legacy top-level profile)."""
    store = _load_feedback_store()
    if context_id:
        profile = store.get("contexts", {}).get(context_id)
        return profile if isinstance(profile, dict) else _empty_profile()
    return store


def _save_user_profile(profile: dict, context_id: Optional[str] = None) -> None:
    """Persist one context profile (or the legacy top-level profile) atomically."""
    with _STORE_LOCK:
        store = _load_feedback_store()
        profile["last_updated"] = _now()
        if context_id:
            store.setdefault("contexts", {})[context_id] = profile
        else:
            contexts = store.get("contexts")
            store = dict(profile)
            if contexts is not None:
                store["contexts"] = contexts
        _write_store(store)


def _recompute_weights(profile: dict) -> None:
    """Rebuild aggregate weights from the de-duplicated feedback entries."""
    preferred: dict[str, float] = {}
    disliked: dict[str, float] = {}
    domains: dict[str, float] = {}
    for entry in profile.get("feedback_history", []):
        weight = float(FEEDBACK_WEIGHTS.get(entry.get("feedback_type"), 0.0))
        for concept in (entry.get("concept_a"), entry.get("concept_b")):
            if not concept:
                continue
            if weight > 0:
                preferred[concept] = round(preferred.get(concept, 0.0) + weight, 6)
            elif weight < 0:
                disliked[concept] = round(disliked.get(concept, 0.0) + abs(weight), 6)
        for domain in (entry.get("domain_a"), entry.get("domain_b")):
            if domain and domain not in {"Unknown", "Uncertain"}:
                domains[domain] = round(domains.get(domain, 0.0) + weight, 6)
    profile["preferred_concepts"] = preferred
    profile["disliked_concepts"] = disliked
    profile["preferred_domains"] = domains


def _pair_key(concept_a: str, concept_b: str) -> tuple[str, str]:
    return (min(concept_a, concept_b), max(concept_a, concept_b))


def record_feedback(
    candidate_id: str,
    concept_a: str,
    concept_b: str,
    feedback_type: str,
    domain_a: str = "",
    domain_b: str = "",
    note: str = "",
    context_id: Optional[str] = None,
) -> dict:
    """
    Record (or replace) feedback for a candidate pair and return the profile.

    Idempotent: one entry per pair and context. The same feedback twice is a
    no-op; a different type replaces the previous entry.
    """
    if feedback_type not in FEEDBACK_WEIGHTS:
        raise ValueError(f"Unsupported feedback type '{feedback_type}'.")

    with _STORE_LOCK:
        profile = _load_user_profile(context_id)
        history = [
            entry for entry in profile.get("feedback_history", [])
            if isinstance(entry, dict)
        ]
        key = _pair_key(concept_a, concept_b)
        existing = next(
            (e for e in history if _pair_key(e.get("concept_a", ""), e.get("concept_b", "")) == key),
            None,
        )
        if existing and existing.get("feedback_type") == feedback_type:
            return profile  # duplicate click: nothing changes

        history = [e for e in history if e is not existing]
        history.append({
            "candidate_id": candidate_id,
            "concept_a": concept_a,
            "concept_b": concept_b,
            "feedback_type": feedback_type,
            "weight": FEEDBACK_WEIGHTS[feedback_type],
            "domain_a": domain_a,
            "domain_b": domain_b,
            "note": note,
            "timestamp": _now(),
            "context_id": context_id,
        })
        profile["feedback_history"] = history
        _recompute_weights(profile)
        _save_user_profile(profile, context_id)
        return profile


def remove_feedback(concept_a: str, concept_b: str, context_id: Optional[str] = None) -> dict:
    """Undo feedback for one pair in one context."""
    with _STORE_LOCK:
        profile = _load_user_profile(context_id)
        key = _pair_key(concept_a, concept_b)
        before = profile.get("feedback_history", [])
        profile["feedback_history"] = [
            e for e in before
            if _pair_key(e.get("concept_a", ""), e.get("concept_b", "")) != key
        ]
        if len(profile["feedback_history"]) != len(before):
            _recompute_weights(profile)
            _save_user_profile(profile, context_id)
        return profile


def clear_user_profile(context_id: Optional[str] = None) -> None:
    """
    Reset one context's feedback. Without a context only the legacy top-level
    profile is reset; other contexts are preserved.
    """
    _save_user_profile(_empty_profile(), context_id)


def get_user_profile_summary(context_id: Optional[str] = None) -> dict:
    """Context-scoped profile statistics for the UI."""
    profile = _load_user_profile(context_id)
    return {
        "total_feedbacks": len(profile.get("feedback_history", [])),
        "preferred_concepts": profile.get("preferred_concepts", {}),
        "preferred_domains": profile.get("preferred_domains", {}),
        "disliked_concepts": profile.get("disliked_concepts", {}),
        "feedback_by_pair": {
            f"{e.get('concept_a')} + {e.get('concept_b')}": e.get("feedback_type")
            for e in profile.get("feedback_history", [])
        },
    }


def compute_personalized_rankings(
    candidates: list[dict],
    concept_domains: Optional[dict[str, dict]] = None,
    concept_embeddings: Optional[dict[str, np.ndarray]] = None,
    custom_profile: Optional[dict] = None,
    context_id: Optional[str] = None,
) -> list[dict]:
    """
    Apply personalised re-ranking. Returns copies of the candidates with
    'personalized_score', 'original_rank', 'personalized_rank', 'rank_delta'
    and 'personalization_reason'. Without feedback the order is unchanged.
    """
    if custom_profile is not None:
        profile = custom_profile
    else:
        try:
            profile = _load_user_profile(context_id)
        except FeedbackStoreError as exc:
            logger.error("Personalisation skipped: %s", exc)
            profile = _empty_profile()
    concept_domains = concept_domains or {}

    pref_concepts = profile.get("preferred_concepts", {})
    disl_concepts = profile.get("disliked_concepts", {})
    pref_domains = profile.get("preferred_domains", {})
    has_feedback = bool(pref_concepts or disl_concepts or pref_domains)

    ranked_candidates: list[dict] = []
    for orig_idx, cand in enumerate(candidates):
        ca = cand.get("concept_a", "")
        cb = cand.get("concept_b", "")
        dom_a = concept_domains.get(ca, {}).get("domain", "")
        dom_b = concept_domains.get(cb, {}).get("domain", "")
        orig_score = float(cand.get("candidate_score") or 0.0)

        cand_copy = dict(cand)
        cand_copy["original_rank"] = orig_idx + 1
        if not has_feedback:
            cand_copy["personalized_rank"] = orig_idx + 1
            cand_copy["personalized_score"] = orig_score
            cand_copy["rank_delta"] = 0
            cand_copy["personalization_reason"] = "No feedback recorded yet (original ranking)."
            ranked_candidates.append(cand_copy)
            continue

        pref_score = 0.5
        reasons: list[str] = []
        boost = pref_concepts.get(ca, 0.0) + pref_concepts.get(cb, 0.0)
        if boost > 0:
            pref_score += min(0.4, 0.2 * boost)
            reasons.append("Contains a concept you marked as useful")
        penalty = disl_concepts.get(ca, 0.0) + disl_concepts.get(cb, 0.0)
        if penalty > 0:
            pref_score -= min(0.5, 0.25 * penalty)
            reasons.append("Contains a concept you marked as irrelevant")
        dom_boost = pref_domains.get(dom_a, 0.0) + pref_domains.get(dom_b, 0.0)
        if dom_boost != 0:
            pref_score += float(np.clip(0.1 * dom_boost, -0.3, 0.3))
            if dom_boost > 0:
                reasons.append("Matches a domain you marked as useful")
        pref_score = float(np.clip(pref_score, 0.0, 1.0))

        sim_score = 0.5
        if concept_embeddings and pref_concepts:
            max_sim = 0.0
            for favored in pref_concepts:
                fav = concept_embeddings.get(favored)
                if fav is None:
                    continue
                norm_f = np.linalg.norm(fav)
                for test_concept in (ca, cb):
                    emb = concept_embeddings.get(test_concept)
                    if emb is None or norm_f <= 1e-8:
                        continue
                    norm_t = np.linalg.norm(emb)
                    if norm_t > 1e-8:
                        max_sim = max(max_sim, float(np.dot(fav, emb) / (norm_f * norm_t)))
            if max_sim > 0.65:
                sim_score = max_sim
                reasons.append(f"Semantically close to a concept you marked as useful ({max_sim:.2f})")

        personalized_score = (
            WEIGHT_ORIGINAL * orig_score
            + WEIGHT_PREFERENCE * pref_score
            + WEIGHT_SIMILARITY * sim_score
        )
        cand_copy["personalized_score"] = round(float(np.clip(personalized_score, 0.0, 1.0)), 4)
        cand_copy["personalization_reason"] = "; ".join(reasons) if reasons else "No feedback affects this pair."
        ranked_candidates.append(cand_copy)

    ranked_candidates.sort(key=lambda x: x["personalized_score"], reverse=True)
    for p_idx, cand in enumerate(ranked_candidates):
        cand["personalized_rank"] = p_idx + 1
        cand["rank_delta"] = cand["original_rank"] - cand["personalized_rank"]
    return ranked_candidates
