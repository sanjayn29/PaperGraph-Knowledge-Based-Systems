"""
json_utils.py
─────────────
Safe JSON helpers for PaperGraph.

Provides:
- safe_json_load()   : load a JSON file without crashing
- safe_json_dump()   : write a JSON file atomically
- extract_json_from_llm_response() : parse JSON out of an LLM text response
  that may be wrapped in markdown code fences or contain extra prose
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def safe_json_load(path: str | Path) -> dict | list | None:
    """
    Load and parse a JSON file.
    Returns None (and logs a warning) on any error.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        logger.warning("JSON file not found: %s", path)
    except json.JSONDecodeError as exc:
        logger.warning("JSON parse error in %s: %s", path, exc)
    except OSError as exc:
        logger.warning("OS error reading %s: %s", path, exc)
    return None


def safe_json_dump(data: Any, path: str | Path, indent: int = 2) -> bool:
    """
    Write *data* to *path* as pretty-printed JSON.

    Uses a temp-file + rename strategy for atomicity so a crash during
    writing never leaves a partial file.

    Returns True on success, False on failure.
    """
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a sibling temp file first
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=".tmp_", suffix=".json"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=indent, ensure_ascii=False, default=str)
            # Atomic rename (on Windows this may overwrite the destination)
            os.replace(tmp_path, path)
        except Exception:
            # Clean up the temp file if something went wrong
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return True
    except Exception as exc:
        logger.error("Failed to write JSON to %s: %s", path, exc)
        return False


# ─────────────────────────────────────────────────────────────
# LLM response → JSON extraction
# ─────────────────────────────────────────────────────────────

# Matches ```json … ``` or ``` … ``` code fences
_CODE_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)```",
    re.IGNORECASE,
)

def _balanced_spans(text: str, open_ch: str, close_ch: str):
    """Yield every balanced {…} or […] span, respecting JSON strings and escapes."""
    for start, ch in enumerate(text):
        if ch != open_ch:
            continue
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            c = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
                continue
            if c == '"':
                in_string = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    yield text[start:idx + 1]
                    break


def extract_json_from_llm_response(response_text: str) -> dict | list | None:
    """
    Extract the first valid JSON object (or array) from an LLM response that may
    be wrapped in code fences or surrounded by prose. Uses a balanced-bracket
    scan instead of a greedy regex, so text such as "{a} … {b}" or several
    objects in one reply is handled correctly. Returns None if nothing parses.
    """
    if not response_text:
        return None

    fence_match = _CODE_FENCE_RE.search(response_text)
    if fence_match:
        result = _try_parse(fence_match.group(1).strip())
        if result is not None:
            return result

    stripped = response_text.strip()
    whole = _try_parse(stripped)
    if whole is not None:
        return whole

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        for span in _balanced_spans(response_text, open_ch, close_ch):
            result = _try_parse(span)
            if result is not None:
                return result

    logger.warning("Could not extract JSON from LLM response (length=%d)", len(response_text))
    return None


def _try_parse(text: str) -> dict | list | None:
    """Attempt to parse *text* as JSON; return None on failure."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try stripping trailing commas before closing braces/brackets (common LLM error)
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None

