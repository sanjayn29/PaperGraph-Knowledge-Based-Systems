"""
se_tgn.py
─────────
Practical SE-TGN (Semantic-Enhanced Temporal Graph Network) for PaperGraph,
inspired by "Uncovering novel scientific insights with a synergistic GNN-LLM
framework" (Knowledge-Based Systems, 2025) and TGN (Rossi et al., 2020).

Academic honesty note
─────────────────────
This is a small-data student implementation. It trains on the 5–10 uploaded
PDFs only (hundreds to a few thousand co-occurrence events), on CPU, with
mean message aggregation and no temporal attention. Its output is an
uncalibrated ranking score, not a probability, and it is only allowed into the
candidate ranking when it passes a chronological validation gate (see
``validate_and_score_setgn``).

Architecture
────────────
TimeEncode(Δt)      learnable sinusoidal encoding of a time gap in years
Memory              one D_MEM vector per concept + time of its last update
Message             concat(mem_self, mem_other, paper_emb, TimeEncode(t − last_self))
Memory update       GRUCell(mean of the node's messages in the batch, memory)
Link predictor      MLP(concat(mem_a, mem_b, TimeEncode(q − last_a), TimeEncode(q − last_b)))
                    q = the time the prediction is made for (query time)

Training (fixes audit findings HAL-01, HAL-02, BUG-16, PERF-01)
───────────────────────────────────────────────────────────────
Events are processed chronologically in mini-batches (TGN-style). For batch k
the memory is first updated with the messages of batch k−1 *inside the
autograd graph*, then batch k's links are predicted from that memory. The loss
therefore back-propagates into the GRU and TimeEncode parameters (one-batch
truncated BPTT); the memory is detached only between batches. Negatives are
drawn uniformly at random from concepts that are neither endpoint and do not
form an observed pair, with bounded re-sampling and no fixed fallback.
Adam with weight decay, gradient clipping, dropout, early stopping on a
chronologically later validation period, and fixed seeds are used.

Graceful degradation
────────────────────
- PyTorch not installed → SETGN_AVAILABLE = False; module is a no-op
- < MIN_EVENTS_FOR_TRAINING events → training skipped; returns None
- Any runtime error → logged + None; caller excludes SE-TGN from ranking
"""

from __future__ import annotations

import logging
import random
from itertools import combinations
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Configuration constants
# ─────────────────────────────────────────────────────────────

D_MEM = 64
D_TIME = 32
D_HIDDEN = 64
PAPER_EMB_DIM = 384
D_MSG = D_MEM + D_MEM + PAPER_EMB_DIM + D_TIME  # = 544

MIN_EVENTS_FOR_TRAINING = 10
TRAINING_EPOCHS = 3          # used when no validation split is available
MAX_EPOCHS = 12              # upper bound with early stopping
EARLY_STOPPING_PATIENCE = 2
BATCH_SIZE = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_NEG_TRIES = 20

# Validation gate for letting SE-TGN into the candidate ranking.
MIN_VALIDATION_AUC = 0.60
MIN_VALIDATION_POSITIVES = 5
MIN_SCORE_STD = 1e-3

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    SETGN_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    SETGN_AVAILABLE = False
    logger.info("PyTorch not installed — SE-TGN component INACTIVE.")


if SETGN_AVAILABLE:

    class TimeEncode(nn.Module):
        """
        Learnable sinusoidal encoding of a time gap Δt (years).

        Frequencies are initialised to periods between 1 and 64 years so that
        the gaps that occur in a paper corpus produce distinct encodings.
        """

        def __init__(self, d_time: int = D_TIME) -> None:
            super().__init__()
            self.d_time = d_time
            periods = 2.0 ** torch.linspace(0.0, 6.0, d_time)
            self.freq = nn.Parameter(2.0 * torch.pi / periods)

        def forward(self, delta_t: "torch.Tensor") -> "torch.Tensor":
            if delta_t.dim() == 0:
                delta_t = delta_t.unsqueeze(0)
            angles = delta_t.float().unsqueeze(-1) * self.freq.unsqueeze(0)  # (B, d_time)
            enc = torch.empty_like(angles)
            enc[:, 0::2] = torch.sin(angles[:, 0::2])
            enc[:, 1::2] = torch.cos(angles[:, 1::2])
            return enc

    class NodeMemory:
        """
        Per-concept memory state.

        ``memory`` may be a non-leaf tensor carrying gradients during training;
        ``detach()`` cuts the graph between mini-batches.
        """

        def __init__(self, n_concepts: int, d_mem: int = D_MEM) -> None:
            self.n_concepts = n_concepts
            self.d_mem = d_mem
            self.memory = torch.zeros(n_concepts, d_mem)
            self.last_update = torch.zeros(n_concepts)
            self.seen = torch.zeros(n_concepts, dtype=torch.bool)

        def get(self, idx: int) -> "torch.Tensor":
            return self.memory[idx]

        def update(self, idx: int, new_mem: "torch.Tensor", timestamp: float) -> None:
            memory = self.memory.detach().clone()
            memory[idx] = new_mem.detach()
            self.memory = memory
            self.last_update[idx] = float(timestamp)
            self.seen[idx] = True

        def reset(self) -> None:
            self.memory = torch.zeros(self.n_concepts, self.d_mem)
            self.last_update.zero_()
            self.seen.zero_()

        def detach(self) -> None:
            self.memory = self.memory.detach()

        def delta_t(self, idx: int, current_time: float) -> "torch.Tensor":
            if not bool(self.seen[idx]):
                return torch.tensor(0.0)
            return torch.tensor(float(current_time - self.last_update[idx].item()))

        def deltas(self, idx: "torch.Tensor", times: "torch.Tensor") -> "torch.Tensor":
            """Vectorised Δt = t − last_update (0 for concepts never updated)."""
            gaps = times.float() - self.last_update[idx]
            return torch.where(self.seen[idx], gaps, torch.zeros_like(gaps))

    class SETGN(nn.Module):
        """Semantic-Enhanced Temporal Graph Network (memory + time encoding + MLP)."""

        def __init__(
            self,
            d_mem: int = D_MEM,
            d_time: int = D_TIME,
            d_msg: int = D_MSG,
            d_hidden: int = D_HIDDEN,
        ) -> None:
            super().__init__()
            self.d_mem = d_mem
            self.d_time = d_time
            self.d_msg = d_msg
            self.time_encoder = TimeEncode(d_time)
            self.gru = nn.GRUCell(input_size=d_msg, hidden_size=d_mem)
            self.link_predictor = nn.Sequential(
                nn.Linear(2 * d_mem + 2 * d_time, d_hidden),
                nn.ReLU(),
                nn.Dropout(p=0.2),
                nn.Linear(d_hidden, 1),
            )

        # -- memory ---------------------------------------------------------
        def update_memory(
            self,
            memory: "NodeMemory",
            src: "torch.Tensor",
            dst: "torch.Tensor",
            paper_emb: "torch.Tensor",
            times: "torch.Tensor",
        ) -> None:
            """
            Update memory with a batch of events. Differentiable: the new memory
            stays in the autograd graph until ``memory.detach()`` is called.
            """
            if src.numel() == 0:
                return
            mem = memory.memory
            nodes_self = torch.cat([src, dst])
            nodes_other = torch.cat([dst, src])
            t_all = torch.cat([times, times]).float()
            emb_all = torch.cat([paper_emb, paper_emb])
            t_enc = self.time_encoder(memory.deltas(nodes_self, t_all))
            messages = torch.cat([mem[nodes_self], mem[nodes_other], emb_all, t_enc], dim=1)

            unique_nodes, inverse = torch.unique(nodes_self, return_inverse=True)
            summed = torch.zeros(unique_nodes.numel(), self.d_msg).index_add(0, inverse, messages)
            counts = torch.zeros(unique_nodes.numel()).index_add(0, inverse, torch.ones(len(inverse)))
            aggregated = summed / counts.unsqueeze(1)

            updated = self.gru(aggregated, mem[unique_nodes])
            memory.memory = mem.index_copy(0, unique_nodes, updated)

            latest = torch.full((unique_nodes.numel(),), -1e9).scatter_reduce(
                0, inverse, t_all, reduce="amax"
            )
            memory.last_update = memory.last_update.clone()
            memory.last_update[unique_nodes] = latest
            memory.seen = memory.seen.clone()
            memory.seen[unique_nodes] = True

        def process_event(
            self,
            src_idx: int,
            dst_idx: int,
            paper_emb: "torch.Tensor",
            timestamp: float,
            memory: "NodeMemory",
        ) -> None:
            """Single-event convenience wrapper around ``update_memory``."""
            self.update_memory(
                memory,
                torch.tensor([src_idx]),
                torch.tensor([dst_idx]),
                paper_emb.float().reshape(1, -1),
                torch.tensor([float(timestamp)]),
            )

        # -- prediction -----------------------------------------------------
        def pair_logits(
            self,
            memory: "NodeMemory",
            idx_a: "torch.Tensor",
            idx_b: "torch.Tensor",
            query_time: "torch.Tensor",
        ) -> "torch.Tensor":
            mem = memory.memory
            te_a = self.time_encoder(memory.deltas(idx_a, query_time))
            te_b = self.time_encoder(memory.deltas(idx_b, query_time))
            # Symmetric in (a, b): average both orderings.
            left = torch.cat([mem[idx_a], mem[idx_b], te_a, te_b], dim=1)
            right = torch.cat([mem[idx_b], mem[idx_a], te_b, te_a], dim=1)
            return 0.5 * (self.link_predictor(left) + self.link_predictor(right)).squeeze(-1)

        def predict_logit(
            self,
            idx_a: int,
            idx_b: int,
            memory: "NodeMemory",
            query_time: Optional[float] = None,
        ) -> "torch.Tensor":
            """Raw logit for one pair (uncalibrated)."""
            a = torch.tensor([idx_a])
            b = torch.tensor([idx_b])
            if query_time is None:
                q = torch.maximum(memory.last_update[a], memory.last_update[b])
            else:
                q = torch.tensor([float(query_time)])
            return self.pair_logits(memory, a, b, q).squeeze(0)

        def predict(self, idx_a: int, idx_b: int, memory: "NodeMemory",
                    query_time: Optional[float] = None) -> "torch.Tensor":
            """Sigmoid of the logit: a ranking score in [0, 1], not a probability."""
            return torch.sigmoid(self.predict_logit(idx_a, idx_b, memory, query_time))


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _sample_negative(
    concepts: list[str],
    src: str,
    dst: str,
    max_tries: int = MAX_NEG_TRIES,
    positive_pairs: Optional[set[tuple[str, str]]] = None,
    rng: Optional[random.Random] = None,
) -> Optional[str]:
    """
    Uniformly sample a concept that is neither endpoint and does not form an
    observed pair with ``src``. When rejection sampling fails, sample uniformly
    from the full valid set (no fixed fallback). Returns None if none exist.
    """
    rng = rng or random
    positive_pairs = positive_pairs or set()

    def is_valid(candidate: str) -> bool:
        pair = (min(src, candidate), max(src, candidate))
        return candidate not in {src, dst} and pair not in positive_pairs

    for _ in range(max_tries):
        neg = rng.choice(concepts)
        if is_valid(neg):
            return neg
    valid = [c for c in concepts if is_valid(c)]
    return rng.choice(valid) if valid else None


def _event_tensors(events: list, concept_index: dict[str, int]):
    src = torch.tensor([concept_index[e.source_concept] for e in events], dtype=torch.long)
    dst = torch.tensor([concept_index[e.target_concept] for e in events], dtype=torch.long)
    times = torch.tensor([float(e.timestamp) for e in events])
    embs = []
    for e in events:
        emb = e.paper_embedding
        if emb is None or len(emb) != PAPER_EMB_DIM:
            emb = np.zeros(PAPER_EMB_DIM, dtype=np.float32)
        embs.append(np.asarray(emb, dtype=np.float32))
    paper = torch.from_numpy(np.stack(embs)) if embs else torch.zeros(0, PAPER_EMB_DIM)
    return src, dst, times, paper


def _batch_size(n_events: int) -> int:
    """At least ~10 chronological batches per epoch, between 10 and BATCH_SIZE events."""
    return int(max(10, min(BATCH_SIZE, n_events // 10)))


def _batches(n: int, size: int):
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


def _build_memory(model, events, concept_index, n_concepts) -> "NodeMemory":
    """Replay events chronologically (no gradients) to obtain the final memory."""
    memory = NodeMemory(n_concepts)
    if not events:
        return memory
    src, dst, times, paper = _event_tensors(events, concept_index)
    with torch.no_grad():
        for sl in _batches(len(events), _batch_size(len(events))):
            model.update_memory(memory, src[sl], dst[sl], paper[sl], times[sl])
    return memory


def _rank_auc(pos: np.ndarray, neg: np.ndarray) -> Optional[float]:
    """Mann–Whitney AUC with tie handling; None if either side is empty."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    scores = np.concatenate([pos, neg])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum = ranks[: len(pos)].sum()
    return float((rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _average_precision(pos: np.ndarray, neg: np.ndarray) -> Optional[float]:
    if len(pos) == 0 or len(neg) == 0:
        return None
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    hits = np.cumsum(labels)
    precision = hits / np.arange(1, len(labels) + 1)
    return float((precision * labels).sum() / labels.sum())


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────

def train_setgn(
    temporal_graph,
    concept_embeddings: dict[str, np.ndarray],
    n_epochs: int = TRAINING_EPOCHS,
    lr: float = LEARNING_RATE,
    seed: int = 42,
    training_events: Optional[list] = None,
    concept_names: Optional[list[str]] = None,
    validation: Optional[dict] = None,
    history: Optional[dict] = None,
) -> Optional[tuple["SETGN", "NodeMemory", dict[str, int]]]:
    """
    Train SE-TGN on chronologically ordered events.

    Parameters
    ----------
    temporal_graph     : TemporalGraph (sorted chronologically)
    concept_embeddings : unused by the model directly (paper embeddings carry the
                         semantic signal); kept for API compatibility
    n_epochs           : number of epochs (maximum when ``validation`` is given)
    training_events    : optional chronological subset (evaluation / validation)
    concept_names      : optional full concept universe
    validation         : optional {"pos": [(a,b)...], "neg": [(a,b)...], "query_time": t}
                         enables early stopping on validation AUC
    history            : optional dict filled with per-epoch loss / validation AUC

    Returns
    -------
    (model, memory, concept_index) with memory replayed over all training
    events, or None when training is not possible.
    """
    if not SETGN_AVAILABLE:
        return None

    events = list(temporal_graph.events if training_events is None else training_events)
    events.sort(key=lambda e: e.timestamp)
    if len(events) < MIN_EVENTS_FOR_TRAINING:
        logger.info("SE-TGN training skipped: only %d events (minimum %d).",
                    len(events), MIN_EVENTS_FOR_TRAINING)
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    concepts_set = set(temporal_graph.unique_concepts() if concept_names is None else concept_names)
    for event in events:
        concepts_set.add(event.source_concept)
        concepts_set.add(event.target_concept)
    concept_index = {concept: i for i, concept in enumerate(sorted(concepts_set))}
    concepts = list(concept_index)
    n_concepts = len(concepts)
    if n_concepts < 3:
        logger.info("SE-TGN training skipped: fewer than 3 concepts.")
        return None

    try:
        model = SETGN()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        bce = nn.BCEWithLogitsLoss()
        observed_pairs = {event.pair for event in events}
        src, dst, times, paper = _event_tensors(events, concept_index)

        best_state = None
        best_auc = -1.0
        stale = 0
        log = history if history is not None else {}
        log.setdefault("epochs", [])

        for epoch in range(n_epochs):
            model.train()
            memory = NodeMemory(n_concepts)
            previous: Optional[slice] = None
            epoch_loss = 0.0
            n_batches = 0

            for sl in _batches(len(events), _batch_size(len(events))):
                if previous is not None:
                    # Differentiable memory update with the previous batch.
                    model.update_memory(memory, src[previous], dst[previous],
                                        paper[previous], times[previous])

                b_src, b_dst, b_t = src[sl], dst[sl], times[sl]
                pos_logits = model.pair_logits(memory, b_src, b_dst, b_t)

                neg_idx = []
                keep = []
                for k in range(b_src.numel()):
                    s_name = concepts[int(b_src[k])]
                    d_name = concepts[int(b_dst[k])]
                    neg = _sample_negative(concepts, s_name, d_name,
                                           positive_pairs=observed_pairs, rng=rng)
                    if neg is not None:
                        neg_idx.append(concept_index[neg])
                        keep.append(k)
                loss = bce(pos_logits, torch.ones_like(pos_logits))
                if keep:
                    keep_t = torch.tensor(keep)
                    neg_logits = model.pair_logits(memory, b_src[keep_t],
                                                   torch.tensor(neg_idx), b_t[keep_t])
                    loss = loss + bce(neg_logits, torch.zeros_like(neg_logits))

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                memory.detach()
                previous = sl
                epoch_loss += float(loss.item())
                n_batches += 1

            entry = {"epoch": epoch + 1, "loss": round(epoch_loss / max(n_batches, 1), 6)}

            if validation and validation.get("pos") and validation.get("neg"):
                val_auc = _validation_auc(model, events, concept_index, n_concepts, validation)
                entry["validation_auc"] = None if val_auc is None else round(val_auc, 6)
                if val_auc is not None and val_auc > best_auc + 1e-4:
                    best_auc = val_auc
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    log["best_epoch"] = epoch + 1
                    stale = 0
                else:
                    stale += 1
                log["epochs"].append(entry)
                if stale >= EARLY_STOPPING_PATIENCE:
                    break
            else:
                log["epochs"].append(entry)

        if best_state is not None:
            model.load_state_dict(best_state)
            log["best_validation_auc"] = round(best_auc, 6)
        model.eval()
        memory = _build_memory(model, events, concept_index, n_concepts)
        return model, memory, concept_index

    except Exception as exc:
        logger.warning("SE-TGN training failed: %s", exc, exc_info=True)
        return None


def _score_pairs(model, memory, concept_index, pairs, query_time: float) -> np.ndarray:
    if not pairs:
        return np.zeros(0)
    a = torch.tensor([concept_index[p[0]] for p in pairs])
    b = torch.tensor([concept_index[p[1]] for p in pairs])
    q = torch.full((len(pairs),), float(query_time))
    model.eval()
    with torch.no_grad():
        return model.pair_logits(memory, a, b, q).numpy().astype(float)


def _validation_auc(model, events, concept_index, n_concepts, validation) -> Optional[float]:
    model.eval()
    memory = _build_memory(model, events, concept_index, n_concepts)
    q = float(validation["query_time"])
    pos = _score_pairs(model, memory, concept_index, validation["pos"], q)
    neg = _score_pairs(model, memory, concept_index, validation["neg"], q)
    return _rank_auc(pos, neg)


# ─────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────

def _score_all_pairs(trained, query_time: float) -> dict:
    model, memory, concept_index = trained
    pairs = list(combinations(sorted(concept_index), 2))
    logits = _score_pairs(model, memory, concept_index, pairs, query_time)
    scores = 1.0 / (1.0 + np.exp(-logits))
    return {
        "scores": {pair: float(s) for pair, s in zip(pairs, scores)},
        "logits": {pair: float(l) for pair, l in zip(pairs, logits)},
    }


def compute_setgn_scores(
    temporal_graph,
    concept_embeddings: dict[str, np.ndarray],
    query_time: Optional[int] = None,
    training_events: Optional[list] = None,
    concept_names: Optional[list[str]] = None,
) -> Optional[dict[tuple[str, str], float]]:
    """Train SE-TGN and score every concept pair at ``query_time`` (default: last year + 1)."""
    diagnostics = compute_setgn_score_diagnostics(
        temporal_graph, concept_embeddings, training_events, concept_names, query_time
    )
    if diagnostics is None:
        return None
    return {pair: round(score, 4) for pair, score in diagnostics["scores"].items()}


def compute_setgn_score_diagnostics(
    temporal_graph,
    concept_embeddings: dict[str, np.ndarray],
    training_events: Optional[list] = None,
    concept_names: Optional[list[str]] = None,
    query_time: Optional[float] = None,
) -> Optional[dict]:
    """Return raw logits and sigmoid scores from one leakage-scoped model run."""
    if not SETGN_AVAILABLE:
        return None
    trained = train_setgn(temporal_graph, concept_embeddings,
                          training_events=training_events, concept_names=concept_names)
    if trained is None:
        return None
    events = training_events if training_events is not None else temporal_graph.events
    if query_time is None:
        query_time = max((e.timestamp for e in events), default=0) + 1
    return _score_all_pairs(trained, float(query_time))


def _negative_pairs(
    universe: list[str],
    exclude: set[tuple[str, str]],
    count: int,
    seed: int,
) -> list[tuple[str, str]]:
    """Uniformly sample ``count`` canonical pairs from ``universe`` not in ``exclude``."""
    rng = random.Random(seed)
    all_pairs = [p for p in combinations(sorted(universe), 2) if p not in exclude]
    if len(all_pairs) <= count:
        return all_pairs
    return rng.sample(all_pairs, count)


def validate_and_score_setgn(
    temporal_graph,
    concept_embeddings: dict[str, np.ndarray],
    seed: int = 42,
) -> dict:
    """
    Train SE-TGN with a chronological validation gate and score all pairs.

    1. Hold out the last publication year as the validation period.
    2. Train on earlier years with early stopping on validation AUC
       (positives: concept pairs that first co-occur in the validation year,
       both concepts known before it; negatives: an equal-sized uniform sample
       of known-concept pairs never observed in any year).
    3. Compare against semantic-similarity and common-neighbour baselines on
       exactly the same validation pairs.
    4. Retrain on all events with the selected number of epochs and score
       every pair at query time = last year + 1.

    SE-TGN is marked ``validated`` only if its validation AUC is at least
    MIN_VALIDATION_AUC, beats every available baseline, and its final scores
    are not constant. Otherwise the scores are still returned for diagnostics
    but must not enter the ranking.
    """
    status: dict = {
        "available": bool(SETGN_AVAILABLE),
        "validated": False,
        "trained": False,
        "reason": "",
        "validation": None,
        "training_history": None,
    }
    if not SETGN_AVAILABLE:
        status["reason"] = "PyTorch is not installed."
        return {"status": status, "scores": None, "logits": None}

    events = sorted(temporal_graph.events, key=lambda e: e.timestamp)
    if len(events) < MIN_EVENTS_FOR_TRAINING:
        status["reason"] = (f"Only {len(events)} co-occurrence events "
                            f"(minimum {MIN_EVENTS_FOR_TRAINING}).")
        return {"status": status, "scores": None, "logits": None}

    years = sorted({e.timestamp for e in events})
    query_time = float(years[-1] + 1)
    epochs = TRAINING_EPOCHS

    if len(years) < 2:
        status["reason"] = (
            "All papers share one publication year, so no chronologically later "
            "period exists to validate temporal predictions."
        )
    else:
        val_year = years[-1]
        train_events = [e for e in events if e.timestamp < val_year]
        val_events = [e for e in events if e.timestamp == val_year]
        train_pairs = {e.pair for e in train_events}
        known = {c for e in train_events for c in e.pair}
        all_pairs_seen = {e.pair for e in events}
        pos = sorted({e.pair for e in val_events
                      if e.pair not in train_pairs and e.pair[0] in known and e.pair[1] in known})
        validation_info: dict = {
            "train_years": [years[0], years[-2]],
            "validation_year": val_year,
            "train_events": len(train_events),
            "validation_positive_pairs": len(pos),
        }
        if len(train_events) < MIN_EVENTS_FOR_TRAINING or len(pos) < MIN_VALIDATION_POSITIVES:
            status["reason"] = (
                f"Validation needs ≥{MIN_VALIDATION_POSITIVES} new concept pairs in {val_year} "
                f"between concepts seen earlier and ≥{MIN_EVENTS_FOR_TRAINING} earlier events; "
                f"found {len(pos)} pairs and {len(train_events)} events."
            )
            status["validation"] = validation_info
        else:
            neg = _negative_pairs(sorted(known), all_pairs_seen, len(pos), seed)
            validation = {"pos": pos, "neg": neg, "query_time": float(val_year)}
            history: dict = {}
            trained = train_setgn(temporal_graph, concept_embeddings, n_epochs=MAX_EPOCHS,
                                  seed=seed, training_events=train_events,
                                  concept_names=sorted(known), validation=validation,
                                  history=history)
            status["training_history"] = history
            if trained is None:
                status["reason"] = "Validation training failed."
            else:
                model, memory, index = trained
                pos_s = _score_pairs(model, memory, index, pos, val_year)
                neg_s = _score_pairs(model, memory, index, neg, val_year)
                auc = _rank_auc(pos_s, neg_s)
                ap = _average_precision(pos_s, neg_s)
                baselines = _validation_baselines(pos, neg, train_events, concept_embeddings)
                validation_info.update({
                    "validation_negative_pairs": len(neg),
                    "se_tgn_auc": None if auc is None else round(auc, 4),
                    "se_tgn_ap": None if ap is None else round(ap, 4),
                    "baselines": baselines,
                    "min_required_auc": MIN_VALIDATION_AUC,
                })
                status["validation"] = validation_info
                epochs = int(history.get("best_epoch") or TRAINING_EPOCHS)
                best_baseline = max(
                    (b["auc"] for b in baselines.values() if b.get("auc") is not None),
                    default=None,
                )
                if auc is None or auc < MIN_VALIDATION_AUC:
                    status["reason"] = (
                        f"Validation AUC {auc if auc is None else round(auc, 3)} is below "
                        f"the required {MIN_VALIDATION_AUC}."
                    )
                elif best_baseline is not None and auc <= best_baseline:
                    status["reason"] = (
                        f"Validation AUC {auc:.3f} does not beat the best simple baseline "
                        f"({best_baseline:.3f})."
                    )
                else:
                    status["validated"] = True

    final = train_setgn(temporal_graph, concept_embeddings, n_epochs=epochs, seed=seed)
    if final is None:
        status["validated"] = False
        status["reason"] = status["reason"] or "Final training failed."
        return {"status": status, "scores": None, "logits": None}
    status["trained"] = True
    status["epochs"] = epochs
    status["query_time"] = int(query_time)
    out = _score_all_pairs(final, query_time)
    std = float(np.std(list(out["scores"].values()))) if out["scores"] else 0.0
    status["score_std"] = round(std, 6)
    if status["validated"] and std < MIN_SCORE_STD:
        status["validated"] = False
        status["reason"] = f"Final scores are nearly constant (std {std:.2e})."
    if status["validated"]:
        status["reason"] = "Passed chronological validation."
    return {"status": status, **out}


def score_setgn_for_evaluation(
    train_events: list,
    val_events: list,
    vocabulary: list[str],
    pairs: list[tuple[str, str]],
    query_time: float,
    concept_embeddings: Optional[dict[str, np.ndarray]] = None,
    seed: int = 42,
) -> Optional[dict]:
    """
    Leakage-free SE-TGN scores for the evaluation test period.

    * The model sees only ``train_events`` during gradient updates; the
      vocabulary is fixed to ``vocabulary`` (training concepts only).
    * ``val_events`` select the number of epochs (early stopping on new pairs in
      the validation period) and are then replayed into memory without
      gradients, so the memory reflects all history before the test period.
    * Every pair in ``pairs`` is scored at ``query_time`` (start of test period).

    Returns {"scores", "logits", "training_history", "early_stopping"} or None.
    """
    if not SETGN_AVAILABLE:
        return None
    vocab = set(vocabulary)
    train = sorted((e for e in train_events if e.pair[0] in vocab and e.pair[1] in vocab),
                   key=lambda e: e.timestamp)
    val = sorted((e for e in val_events if e.pair[0] in vocab and e.pair[1] in vocab),
                 key=lambda e: e.timestamp)
    train_pairs = {e.pair for e in train}
    val_pos = sorted({e.pair for e in val if e.pair not in train_pairs})
    validation = None
    if len(val_pos) >= MIN_VALIDATION_POSITIVES:
        seen = train_pairs | {e.pair for e in val}
        neg = _negative_pairs(sorted(vocab), seen, len(val_pos), seed)
        if neg:
            validation = {"pos": val_pos, "neg": neg,
                          "query_time": float(min(e.timestamp for e in val))}

    history: dict = {}
    trained = train_setgn(None, concept_embeddings or {},
                          n_epochs=MAX_EPOCHS if validation else TRAINING_EPOCHS,
                          seed=seed, training_events=train, concept_names=sorted(vocab),
                          validation=validation, history=history)
    if trained is None:
        return None
    model, _, index = trained
    memory = _build_memory(model, train + val, index, len(index))
    scorable = [p for p in pairs if p[0] in index and p[1] in index]
    logits = _score_pairs(model, memory, index, scorable, float(query_time))
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    return {
        "scores": {p: float(s) for p, s in zip(scorable, probs)},
        "logits": {p: float(l) for p, l in zip(scorable, logits)},
        "training_history": history,
        "early_stopping": validation is not None,
    }


def _validation_baselines(pos, neg, train_events, concept_embeddings) -> dict:
    """Semantic-similarity and common-neighbour AUC on the same validation pairs."""
    import networkx as nx

    results: dict = {}
    graph = nx.Graph()
    graph.add_edges_from(e.pair for e in train_events)

    def cn(pair):
        a, b = pair
        if not graph.has_node(a) or not graph.has_node(b):
            return 0.0
        return float(len(list(nx.common_neighbors(graph, a, b))))

    cn_pos = np.array([cn(p) for p in pos])
    cn_neg = np.array([cn(p) for p in neg])
    results["common_neighbours"] = {"auc": _round(_rank_auc(cn_pos, cn_neg))}

    if concept_embeddings:
        def cos(pair):
            ea, eb = concept_embeddings.get(pair[0]), concept_embeddings.get(pair[1])
            if ea is None or eb is None:
                return 0.0
            na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
            return float(np.dot(ea, eb) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0

        results["semantic_similarity"] = {
            "auc": _round(_rank_auc(np.array([cos(p) for p in pos]),
                                    np.array([cos(p) for p in neg])))
        }
    return results


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def setgn_status_label(n_events: int = 0) -> str:
    """Human-readable status for the SE-TGN component."""
    if not SETGN_AVAILABLE:
        return "SE-TGN inactive (PyTorch not installed — pip install torch)"
    if n_events < MIN_EVENTS_FOR_TRAINING:
        return (f"SE-TGN inactive (only {n_events} events; "
                f"minimum {MIN_EVENTS_FOR_TRAINING} required)")
    return f"SE-TGN available ({n_events} training events)"


# Retained helpers (unused in the app; listed in the cleanup recommendation).
NEG_SAMPLE_RATIO = 1


def summarize_scores(values) -> dict[str, float]:
    """Descriptive statistics for model-score diagnostics."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {key: 0.0 for key in ("min", "max", "mean", "median", "std")}
    return {
        "min": round(float(array.min()), 6),
        "max": round(float(array.max()), 6),
        "mean": round(float(array.mean()), 6),
        "median": round(float(np.median(array)), 6),
        "std": round(float(array.std()), 6),
    }
