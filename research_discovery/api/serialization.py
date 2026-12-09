"""
serialization.py
────────────────
Convert Python/NumPy/PyTorch/NetworkX objects into JSON-compatible values.

The pipeline result held in memory can contain NumPy scalars, arrays, tuple
keys and occasionally non-finite floats; history records loaded from disk are
already plain JSON. Both pass through ``to_jsonable`` before being returned.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np


def _key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return " + ".join(str(part) for part in key)
    return str(to_jsonable(key))


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, dict):
        return {_key(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)

    # Optional heavy types, only checked when present.
    try:  # pragma: no cover - depends on optional torch install
        import torch

        if isinstance(value, torch.Tensor):
            return to_jsonable(value.detach().cpu().numpy())
    except ImportError:  # pragma: no cover
        pass
    try:
        import networkx as nx

        if isinstance(value, nx.Graph):
            return to_jsonable(nx.node_link_data(value, edges="links"))
    except (ImportError, TypeError):  # pragma: no cover
        pass

    return str(value)
