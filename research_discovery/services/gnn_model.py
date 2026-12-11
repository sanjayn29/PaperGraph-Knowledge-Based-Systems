"""
gnn_model.py
────────────
Experimental GCN link-prediction baseline for PaperGraph (static graph, no time).

What it does
────────────
A 2-layer GCN encoder (graph-autoencoder style) is trained on the concept
co-occurrence graph to predict edges: positive examples are observed edges,
negatives are uniformly sampled non-edges, loss is binary cross-entropy on the
dot product of node embeddings. Node features are degree, betweenness, term
frequency and the 384-d concept embedding (projected by the first layer).

Validation gate (audit finding HAL-03)
──────────────────────────────────────
15 % of edges are held out. The model is trained on the remaining graph with
early stopping on held-out AUC, and compared with common-neighbour and
semantic-similarity baselines on the same held-out edges and sampled
non-edges. Its scores may enter the candidate ranking only if held-out AUC is
≥ MIN_VALIDATION_AUC and beats every baseline. Untrained (random-weight)
encoders are never used for scoring.

Caveats: it predicts *static* co-occurrence, not future links, on a graph
built from 5–10 papers. It is labelled experimental in the UI.
"""

from __future__ import annotations

import logging
import random
from itertools import combinations
from typing import Optional

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

MIN_NODES_FOR_GNN = 4
MIN_HELD_OUT_EDGES = 5
HELD_OUT_FRACTION = 0.15
MAX_EPOCHS = 200
PATIENCE = 20
MIN_VALIDATION_AUC = 0.60
HIDDEN_DIM = 32

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    try:
        from torch_geometric.nn import GCNConv

        GNN_AVAILABLE = True
    except ImportError:  # pragma: no cover - depends on the environment
        GNN_AVAILABLE = False
except ImportError:  # pragma: no cover - depends on the environment
    GNN_AVAILABLE = False


if GNN_AVAILABLE:

    class _LightweightGCN(nn.Module):  # type: ignore[misc]
        """2-layer GCN encoder with an input skip connection."""

        def __init__(self, in_channels: int, hidden_dim: int = HIDDEN_DIM):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.input_skip = nn.Linear(in_channels, hidden_dim)

        def forward(self, x, edge_index):  # type: ignore[override]
            x = F.relu(self.conv1(x, edge_index) + self.input_skip(x))
            x = F.dropout(x, p=0.3, training=self.training)
            return self.conv2(x, edge_index) + x


def _node_features(G: nx.Graph, nodes: list[str], concept_embeddings) -> "torch.Tensor":
    degree = nx.degree_centrality(G)
    try:
        betweenness = nx.betweenness_centrality(G, normalized=True)
    except Exception:
        betweenness = {n: 0.0 for n in nodes}
    max_freq = max((G.nodes[n].get("frequency", 1) for n in nodes), default=1) or 1
    dim = 384
    rows = []
    for n in nodes:
        emb = concept_embeddings.get(n) if concept_embeddings else None
        emb = np.zeros(dim, dtype=np.float32) if emb is None or len(emb) != dim else emb
        rows.append(np.concatenate([
            [degree.get(n, 0.0), betweenness.get(n, 0.0), G.nodes[n].get("frequency", 1) / max_freq],
            np.asarray(emb, dtype=np.float32),
        ]))
    return torch.tensor(np.stack(rows), dtype=torch.float)


def _edge_index(edges: list[tuple[int, int]]) -> "torch.Tensor":
    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    both = edges + [(j, i) for i, j in edges]
    return torch.tensor(both, dtype=torch.long).t().contiguous()


def _rank_auc(pos: np.ndarray, neg: np.ndarray) -> Optional[float]:
    from services.se_tgn import _rank_auc as auc

    return auc(pos, neg)


def _pair_scores(emb: "torch.Tensor", pairs: list[tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.zeros(0)
    a = torch.tensor([p[0] for p in pairs])
    b = torch.tensor([p[1] for p in pairs])
    return (emb[a] * emb[b]).sum(dim=1).detach().numpy().astype(float)


def _train(x, train_edges, n_nodes, rng, val=None, epochs=MAX_EPOCHS, seed=42):
    """Train the encoder; returns (model, best_epoch, best_val_auc)."""
    torch.manual_seed(seed)
    model = _LightweightGCN(x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    ei = _edge_index(train_edges)
    edge_set = set(train_edges) | {(j, i) for i, j in train_edges}
    best_auc, best_epoch, best_state, stale = -1.0, epochs, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        emb = model(x, ei)
        negatives = []
        while len(negatives) < len(train_edges):
            i, j = rng.randrange(n_nodes), rng.randrange(n_nodes)
            if i != j and (i, j) not in edge_set:
                negatives.append((i, j))
        pos = torch.tensor(train_edges)
        neg = torch.tensor(negatives)
        pos_logit = (emb[pos[:, 0]] * emb[pos[:, 1]]).sum(1)
        neg_logit = (emb[neg[:, 0]] * emb[neg[:, 1]]).sum(1)
        loss = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit)) + \
            F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if val is not None:
            model.eval()
            with torch.no_grad():
                emb = model(x, ei)
            auc = _rank_auc(_pair_scores(emb, val[0]), _pair_scores(emb, val[1]))
            if auc is not None and auc > best_auc + 1e-4:
                best_auc, best_epoch, stale = auc, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, (best_auc if best_state is not None else None)


def validate_and_score_gcn(
    G: nx.Graph,
    concept_embeddings: Optional[dict[str, np.ndarray]] = None,
    seed: int = 42,
) -> dict:
    """
    Train the GCN with a held-out-edge validation gate and score all pairs.

    Returns {"status": {...}, "scores": {pair: score} | None}. ``status["validated"]``
    is True only when the gate passed; scores are returned for diagnostics either way
    (only when a model was actually trained).
    """
    status: dict = {"available": bool(GNN_AVAILABLE), "validated": False,
                    "trained": False, "reason": "", "validation": None}
    if not GNN_AVAILABLE:
        status["reason"] = "PyTorch Geometric is not installed."
        return {"status": status, "scores": None}

    nodes = sorted(G.nodes())
    n = len(nodes)
    if n < MIN_NODES_FOR_GNN:
        status["reason"] = f"Graph has {n} nodes (minimum {MIN_NODES_FOR_GNN})."
        return {"status": status, "scores": None}

    try:
        rng = random.Random(seed)
        index = {node: i for i, node in enumerate(nodes)}
        edges = sorted((min(index[u], index[v]), max(index[u], index[v])) for u, v in G.edges())
        n_held = int(len(edges) * HELD_OUT_FRACTION)
        x = _node_features(G, nodes, concept_embeddings or {})
        epochs = 100

        if n_held < MIN_HELD_OUT_EDGES:
            status["reason"] = (f"Only {len(edges)} edges; need ≥{MIN_HELD_OUT_EDGES} held-out "
                                "edges for validation.")
        else:
            shuffled = edges[:]
            rng.shuffle(shuffled)
            held, train_edges = shuffled[:n_held], shuffled[n_held:]
            edge_set = set(edges)
            non_edges = [p for p in combinations(range(n), 2) if p not in edge_set]
            if len(non_edges) < n_held:
                status["reason"] = "Graph is too dense to sample held-out non-edges."
            else:
                neg = rng.sample(non_edges, n_held)
                # Features must not leak held-out edges: recompute on the training graph.
                train_graph = nx.Graph()
                train_graph.add_nodes_from(G.nodes(data=True))
                train_graph.add_edges_from((nodes[i], nodes[j]) for i, j in train_edges)
                x_train = _node_features(train_graph, nodes, concept_embeddings or {})
                model, best_epoch, auc = _train(x_train, train_edges, n, rng, val=(held, neg), seed=seed)
                baselines = _baselines(train_graph, nodes, held, neg, concept_embeddings)
                best_baseline = max((b for b in baselines.values() if b is not None), default=None)
                status["validation"] = {
                    "held_out_edges": n_held,
                    "held_out_non_edges": len(neg),
                    "gcn_auc": None if auc is None else round(auc, 4),
                    "baselines": {k: (None if v is None else round(v, 4)) for k, v in baselines.items()},
                    "best_epoch": best_epoch,
                    "min_required_auc": MIN_VALIDATION_AUC,
                }
                epochs = best_epoch
                if auc is None or auc < MIN_VALIDATION_AUC:
                    status["reason"] = f"Held-out AUC {auc} is below {MIN_VALIDATION_AUC}."
                elif best_baseline is not None and auc <= best_baseline:
                    status["reason"] = (f"Held-out AUC {auc:.3f} does not beat the best simple "
                                        f"baseline ({best_baseline:.3f}).")
                else:
                    status["validated"] = True
                    status["reason"] = "Passed held-out edge validation."

        model, _, _ = _train(x, edges, n, rng, val=None, epochs=max(1, epochs), seed=seed)
        with torch.no_grad():
            emb = model(x, _edge_index(edges))
        pairs = list(combinations(range(n), 2))
        logits = _pair_scores(emb, pairs)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        scores = {(nodes[i], nodes[j]): round(float(s), 4) for (i, j), s in zip(pairs, probs)}
        status["trained"] = True
        status["epochs"] = int(max(1, epochs))
        return {"status": status, "scores": scores}
    except Exception as exc:
        logger.warning("GCN training failed: %s", exc, exc_info=True)
        status["reason"] = f"GCN training failed: {exc}"
        status["validated"] = False
        return {"status": status, "scores": None}


def _baselines(graph, nodes, held, neg, concept_embeddings) -> dict[str, Optional[float]]:
    def cn(pair):
        a, b = nodes[pair[0]], nodes[pair[1]]
        return float(len(list(nx.common_neighbors(graph, a, b))))

    out: dict[str, Optional[float]] = {
        "common_neighbours": _rank_auc(np.array([cn(p) for p in held]), np.array([cn(p) for p in neg]))
    }
    if concept_embeddings:
        def cos(pair):
            ea = concept_embeddings.get(nodes[pair[0]])
            eb = concept_embeddings.get(nodes[pair[1]])
            if ea is None or eb is None:
                return 0.0
            na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
            return float(np.dot(ea, eb) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0

        out["semantic_similarity"] = _rank_auc(np.array([cos(p) for p in held]),
                                               np.array([cos(p) for p in neg]))
    return out


def compute_gnn_scores(
    G: nx.Graph,
    concept_embeddings: Optional[dict[str, np.ndarray]] = None,
) -> Optional[dict[tuple[str, str], float]]:
    """Trained GCN link scores for all pairs (no validation gate), or None."""
    result = validate_and_score_gcn(G, concept_embeddings)
    return result["scores"]


def gnn_status_label(G: Optional[nx.Graph] = None) -> str:
    """Human-readable label for the GCN baseline status."""
    if not GNN_AVAILABLE:
        return "GCN baseline unavailable (PyTorch Geometric not installed)"
    if G is not None and G.number_of_nodes() < MIN_NODES_FOR_GNN:
        return f"GCN baseline inactive (graph has {G.number_of_nodes()} nodes)"
    return "GCN baseline available (experimental, validation-gated)"


# ─────────────────────────────────────────────────────────────
# Retained helpers (unused in the app; listed in the cleanup recommendation)
# ─────────────────────────────────────────────────────────────

def summarize_gnn_scores(scores: Optional[dict[tuple[str, str], float]]) -> dict[str, float]:
    """Descriptive statistics for GCN pair scores."""
    if not scores:
        return {key: 0.0 for key in ("min", "max", "mean", "median", "std")}
    values = np.asarray(list(scores.values()), dtype=float)
    return {
        "min": round(float(values.min()), 6),
        "max": round(float(values.max()), 6),
        "mean": round(float(values.mean()), 6),
        "median": round(float(np.median(values)), 6),
        "std": round(float(values.std()), 6),
    }


def se_tgn_status_label(n_events: int = 0) -> str:
    """Deprecated alias of services.se_tgn.setgn_status_label."""
    from services.se_tgn import setgn_status_label

    return setgn_status_label(n_events)
