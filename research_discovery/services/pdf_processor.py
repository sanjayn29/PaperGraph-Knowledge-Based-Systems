"""
pdf_processor.py
────────────────
Extracts structured metadata and full text from research PDFs using PyMuPDF.

Analogue of the "corpus ingestion" step in the base paper, but operating on
a tiny batch of 5–10 user-uploaded PDFs rather than a large historical corpus.

Output per paper follows the PaperGraph paper schema:
{
    "paper_id": "paper_001",
    "filename": "paper1.pdf",
    "title": "...",
    "abstract": "...",
    "year": 2024,             ← int or None
    "year_source": "...",     ← see YEAR_SOURCES
    "year_confidence": "...", ← 'high' | 'low' | 'none'
    "year_estimated": False,  ← True unless the year is user-confirmed or high confidence
    "authors": [...],
    "content_sha256": "...",  ← hash of the file bytes (duplicate detection)
    "page_count": 12,
    "pages_processed": 12,
    "research_signals": [...],← structural cues (abstract, references, …)
    "full_text": "...",
    "concepts": []            ← populated later by concept_extractor
}

Robustness (audit BUG-14/15/21/22, SEC-03):
* PDFs are opened from memory; encrypted or structurally invalid files are rejected.
* Text extraction stops after PAPERGRAPH_MAX_PDF_PAGES pages (default 60) or
  PAPERGRAPH_PDF_TIMEOUT_SECONDS seconds (default 60); a warning is recorded.
* Duplicate uploads are detected by content hash, not only by filename.
* PDF metadata creation dates are the date a file was produced, not
  necessarily the publication date: they are labelled 'pdf_creation_date'
  with low confidence and the user is asked to verify them.
"""

from __future__ import annotations

import hashlib
import html
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Optional PyMuPDF import — fail gracefully with a clear message
# ─────────────────────────────────────────────────────────────
try:
    import pymupdf as fitz  # PyMuPDF (new import style; 'import fitz' is deprecated)

    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False
    logger.warning(
        "PyMuPDF (fitz) is not installed. PDF processing will be unavailable. "
        "Install with: pip install PyMuPDF"
    )


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


MAX_PDF_PAGES = _int_env("PAPERGRAPH_MAX_PDF_PAGES", 60)
PDF_TIMEOUT_SECONDS = _int_env("PAPERGRAPH_PDF_TIMEOUT_SECONDS", 60)

# source → confidence. 'manual' means the user confirmed or corrected the year.
YEAR_SOURCES: dict[str, str] = {
    "manual": "high",
    "citation_header": "high",
    "arxiv_id": "high",
    "text_regex": "low",
    "pdf_creation_date": "low",
    "estimated": "none",
}

YEAR_SOURCE_LABELS: dict[str, str] = {
    "manual": "entered by user",
    "citation_header": "publication notice in the first page",
    "arxiv_id": "arXiv identifier",
    "text_regex": "most frequent year in the opening text (low confidence)",
    "pdf_creation_date": "PDF file creation date (low confidence — not a publication date)",
    "estimated": "not detected",
}

_RESEARCH_CUES = {
    "abstract": re.compile(r"(?im)^\s*abstract\b|\babstract[:.—–-]"),
    "introduction": re.compile(r"(?im)^\s*(?:\d+\.?\s*|i\.\s*)?introduction\b"),
    "references": re.compile(r"(?im)^\s*(?:references|bibliography|works cited)\s*:?\s*$"),
    "citations": re.compile(r"\[\d{1,3}(?:[,–-]\s*\d{1,3})*\]|\bet al\.|\(\w+,? (?:19|20)\d{2}\)"),
    "conclusion": re.compile(r"(?im)^\s*(?:\d+\.?\s*)?(?:conclusions?|discussion)\b"),
    "methods": re.compile(r"(?im)^\s*(?:\d+\.?\s*)?(?:methods?|methodology|experiments?|results)\b"),
}


def research_signals(full_text: str) -> list[str]:
    """Structural cues typical of research papers present in the text."""
    return [name for name, rx in _RESEARCH_CUES.items() if rx.search(full_text or "")]


def looks_like_research_paper(signals: list[str]) -> bool:
    """Heuristic: at least three cues, including references or citations."""
    return len(signals) >= 3 and bool({"references", "citations"} & set(signals))


def content_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def _open_pdf(file_bytes: bytes):
    """Open a PDF from memory; raise ValueError for invalid or encrypted files."""
    if not file_bytes.lstrip()[:5].startswith(b"%PDF-"):
        raise ValueError("not a PDF file (missing %PDF header)")
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")  # type: ignore[attr-defined]
    except Exception as exc:
        raise ValueError(f"PDF structure could not be parsed ({type(exc).__name__})") from exc
    if any(getattr(doc, attr, False) is True for attr in ("needs_pass", "is_encrypted")):
        doc.close()
        raise ValueError("PDF is password-protected or encrypted")
    if doc.page_count == 0:
        doc.close()
        raise ValueError("PDF has 0 pages")
    return doc


# ─────────────────────────────────────────────────────────────
# Regex patterns
# ─────────────────────────────────────────────────────────────

_YEAR_RE = re.compile(r"\b(19[89]\d|20[012]\d)\b")  # 1980–2029

_ABSTRACT_PATTERNS = [
    re.compile(r"(?i)abstract[\s\n:—–-]+(.{200,2000}?)(?:\n{2,}|\Z)", re.DOTALL),
    re.compile(r"(?i)abstract\n(.+?)(?:\n\n|\Z)", re.DOTALL),
]

_AUTHOR_LINE_RE = re.compile(
    r"(?i)(?:by|authors?)[:\s]+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?(?:\s*,\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)*)"
)


# ─────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────


YearOverride = Union[int, dict]


def process_pdf(
    file_bytes: bytes,
    filename: str,
    paper_index: int,
    year_override: Optional[YearOverride] = None,
) -> dict:
    """
    Extract structured data from a single PDF.

    ``year_override`` is either an int (a year the user entered → source
    'manual') or {"year": int, "source": str} (a year detected at upload time
    and shown to the user, kept with its original source).

    Never raises — on any error, returns a partial dict with a 'parse_error' key.
    """
    paper_id = f"paper_{paper_index + 1:03d}"
    base: dict[str, Any] = {
        "paper_id": paper_id,
        "filename": filename,
        "title": "",
        "abstract": "",
        "year": None,
        "year_source": "estimated",
        "year_confidence": "none",
        "year_estimated": True,
        "authors": [],
        "content_sha256": content_hash(file_bytes) if file_bytes else "",
        "page_count": 0,
        "pages_processed": 0,
        "extraction_truncated": None,
        "research_signals": [],
        "full_text": "",
        "concepts": [],
    }

    if not FITZ_AVAILABLE:
        base["parse_error"] = "PyMuPDF not installed"
        return base

    doc = None
    try:
        doc = _open_pdf(file_bytes)
        base["page_count"] = doc.page_count

        # ── Full text extraction (bounded pages and time) ─────
        pages_text: list[str] = []
        started = time.monotonic()
        limit = min(doc.page_count, MAX_PDF_PAGES)
        for page_num in range(limit):
            if time.monotonic() - started > PDF_TIMEOUT_SECONDS:
                base["extraction_truncated"] = "time limit"
                break
            try:
                pages_text.append(doc[page_num].get_text("text"))  # type: ignore[attr-defined]
            except Exception as exc:
                logger.debug("Page %d extraction error in %s: %s", page_num, filename, exc)
        base["pages_processed"] = len(pages_text)
        if base["extraction_truncated"] is None and doc.page_count > MAX_PDF_PAGES:
            base["extraction_truncated"] = "page limit"

        full_text = "\n".join(pages_text).strip()
        base["full_text"] = full_text
        if not full_text:
            base["parse_error"] = (
                "No extractable text — PDF may be a scanned image. "
                "OCR is not supported in this version."
            )
            return base

        meta = doc.metadata or {}
        base["title"] = _extract_title(meta, full_text, filename)
        base["authors"] = _extract_authors(meta, full_text)
        base["abstract"] = _extract_abstract(full_text)
        base["research_signals"] = research_signals(full_text)

        year, source = _resolve_year(year_override, meta, full_text)
        base["year"] = year
        base["year_source"] = source
        base["year_confidence"] = YEAR_SOURCES.get(source, "none")
        base["year_estimated"] = year is None or base["year_confidence"] != "high"
        return base

    except Exception as exc:
        logger.warning("Failed to process PDF '%s': %s", filename, exc)
        base["parse_error"] = str(exc)
        return base
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _resolve_year(year_override: Optional[YearOverride], meta: dict, full_text: str):
    if isinstance(year_override, dict) and year_override.get("year") is not None:
        source = year_override.get("source") or "manual"
        return int(year_override["year"]), source if source in YEAR_SOURCES else "manual"
    if isinstance(year_override, int) and not isinstance(year_override, bool):
        return int(year_override), "manual"
    return _extract_year_with_source(meta, full_text)


def process_pdfs(
    uploaded_files: list,
    year_overrides: Optional[dict[str, YearOverride]] = None,
) -> tuple[list[dict], list[str]]:
    """
    Process a list of uploaded file objects (anything exposing .name and .read()).

    ``year_overrides`` maps filename → year (user-entered) or
    {"year", "source"} (detected at upload). Returns (papers, warnings).
    Byte-identical duplicates are skipped.
    """
    papers: list[dict] = []
    warnings: list[str] = []
    seen_hashes: dict[str, str] = {}

    for idx, uploaded_file in enumerate(uploaded_files):
        filename = getattr(uploaded_file, "name", f"file_{idx}.pdf")
        try:
            file_bytes = uploaded_file.read()
            if not file_bytes:
                warnings.append(f"⚠️ '{filename}' appears to be empty and was skipped.")
                continue
            digest = content_hash(file_bytes)
            if digest in seen_hashes:
                warnings.append(
                    f"⚠️ '{filename}' has the same content as '{seen_hashes[digest]}' and was skipped."
                )
                continue

            year_ov = year_overrides.get(filename) if year_overrides else None
            paper = process_pdf(file_bytes, filename, len(papers), year_override=year_ov)

            if "parse_error" in paper:
                warnings.append(
                    f"⚠️ '{filename}': {paper['parse_error']}. "
                    "This file will be excluded from analysis."
                )
                continue

            seen_hashes[digest] = filename
            if paper.get("year") is None:
                warnings.append(
                    f"📅 '{filename}': publication year not detected. An estimated year will be "
                    "used for temporal ordering; correct it on the upload page for reliable results."
                )
            elif paper.get("year_confidence") == "low":
                warnings.append(
                    f"📅 '{filename}': year {paper['year']} comes from "
                    f"{YEAR_SOURCE_LABELS.get(paper['year_source'], paper['year_source'])}. "
                    "Please verify it."
                )
            if paper.get("extraction_truncated"):
                warnings.append(
                    f"ℹ️ '{filename}': text extracted from the first {paper['pages_processed']} of "
                    f"{paper['page_count']} pages ({paper['extraction_truncated']})."
                )
            if not looks_like_research_paper(paper.get("research_signals", [])):
                warnings.append(
                    f"⚠️ '{filename}' may not be a research paper (found only: "
                    f"{', '.join(paper.get('research_signals') or ['no typical sections'])}). "
                    "Its concepts are still included."
                )
            papers.append(paper)

        except Exception as exc:
            logger.exception("Unexpected error processing '%s'", filename)
            warnings.append(f"⚠️ '{filename}' could not be read ({type(exc).__name__}). Skipping.")

    return papers, warnings


def inspect_pdf(file_bytes: bytes, filename: str = "", preview_pages: int = 2) -> dict:
    """
    Lightweight upload-time inspection: validates structure and reads only the
    first ``preview_pages`` pages (no full-text extraction).

    Returns {"valid", "error", "page_count", "content_sha256", "detected_year",
    "year_source", "year_confidence", "preview": {title, authors, abstract},
    "research_signals"}.
    """
    out: dict[str, Any] = {
        "valid": False, "error": None, "page_count": 0,
        "content_sha256": content_hash(file_bytes) if file_bytes else "",
        "detected_year": None, "year_source": "estimated", "year_confidence": "none",
        "preview": {}, "research_signals": [],
    }
    if not FITZ_AVAILABLE:
        out["error"] = "PyMuPDF not installed"
        return out
    doc = None
    try:
        doc = _open_pdf(file_bytes)
        out["page_count"] = doc.page_count
        text = "\n".join(doc[i].get_text("text") for i in range(min(preview_pages, doc.page_count)))
        meta = doc.metadata or {}
        year, source = _extract_year_with_source(meta, text)
        abstract = _extract_abstract(text) if text.strip() else ""
        out.update(
            valid=True,
            detected_year=year,
            year_source=source,
            year_confidence=YEAR_SOURCES.get(source, "none"),
            research_signals=research_signals(text),
            preview={
                "title": _extract_title(meta, text, filename) if text.strip() else "",
                "authors": _extract_authors(meta, text)[:10],
                "abstract": abstract[:600] + ("…" if len(abstract) > 600 else ""),
            },
        )
        if not text.strip():
            out["preview"]["parse_error"] = "No extractable text on the first pages (scanned PDF?)."
    except ValueError as exc:
        out["error"] = str(exc)
    except Exception as exc:
        logger.debug("Failed to inspect %s: %s", filename, exc)
        out["error"] = f"PDF could not be read ({type(exc).__name__})"
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return out


def peek_pdf_year(file_bytes: bytes, filename: str = "") -> tuple[Optional[int], str]:
    """
    Quickly detect the publication year of a PDF from its metadata or first page text.
    Used by the UI to pre-populate the year editor with the detected year.

    Returns
    -------
    (year, source) e.g. (2021, 'pdf_creation_date') or (2023, 'text_regex') or (None, 'estimated')
    """
    if not FITZ_AVAILABLE or not file_bytes:
        return None, "estimated"

    doc = None
    try:
        doc = _open_pdf(file_bytes)
        meta = doc.metadata or {}
        first_page_text = ""
        if len(doc) > 0:
            first_page_text = doc[0].get_text("text") or ""
        return _extract_year_with_source(meta, first_page_text)
    except Exception as exc:
        logger.debug("Failed to peek year in %s: %s", filename, exc)
        return None, "estimated"
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass



# ─────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────


def _extract_title(meta: dict, full_text: str, filename: str) -> str:
    """
    Try (in order):
    1. fitz metadata 'title' field
    2. First non-empty line of full_text that looks like a title
    3. Filename without extension
    """
    # 1. Metadata
    title = html.unescape(meta.get("title") or "").strip()
    if title and len(title) > 5 and len(title) < 300:
        return title

    # 2. First substantial line of text
    for line in full_text.splitlines():
        line = line.strip()
        # A title is likely 10–200 chars, not starting with digits or special chars
        if 10 < len(line) < 250 and not line[0].isdigit() and not line.startswith(("©", "http")):
            # Skip lines that look like author lines, emails, or URLs
            if "@" not in line and "http" not in line.lower():
                return html.unescape(line)

    # 3. Filename fallback
    return Path(filename).stem.replace("_", " ").replace("-", " ").title()


def _extract_authors(meta: dict, full_text: str) -> list[str]:
    """
    Try fitz metadata 'author' field, then scan first ~500 chars of text.
    Returns a list of author name strings (may be empty).
    """
    # 1. Metadata
    meta_authors = (meta.get("author") or "").strip()
    if meta_authors:
        # Handle semicolon or comma-separated lists
        sep = ";" if ";" in meta_authors else ","
        parts = [p.strip() for p in meta_authors.split(sep) if p.strip()]
        if parts:
            return parts[:10]  # Cap at 10 authors

    # 2. Regex scan in first 500 characters
    snippet = full_text[:500]
    match = _AUTHOR_LINE_RE.search(snippet)
    if match:
        raw = match.group(1)
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        return parts[:10]

    return []


def _extract_year(meta: dict, full_text: str) -> Optional[int]:
    """
    Try fitz metadata dates, then regex scan of the full text.
    Returns an int year or None.

    Deprecated: use _extract_year_with_source() for richer output.
    """
    year, _ = _extract_year_with_source(meta, full_text)
    return year


def _extract_year_with_source(
    meta: dict, full_text: str
) -> tuple[Optional[int], str]:
    """
    Extract publication year prioritizing front-matter publication notices and arXiv
    identifiers, then PDF metadata, then body text patterns.

    Returns
    -------
    (year, source) where source is one of:
        'citation_header' — explicit copyright, conference, or publication header
        'arxiv_id'        — extracted from arXiv identifier (e.g. arXiv:1706.03762 -> 2017)
        'text_regex'      — most frequent year in the opening body text (low confidence)
        'pdf_creation_date' — PDF creationDate metadata (low confidence: the
                            date the file was produced, not necessarily published)
        'estimated'       — could not determine; year is None
    """
    snippet = full_text[:3500] if full_text else ""
    front_matter = snippet[:1500]

    # 1. Explicit publication / copyright / conference patterns in front matter
    pub_match = re.search(
        r"(?i)(?:published|proceedings|conference|journal|copyright|©|acm|ieee|elsevier|springer|accepted|appeared in)[\s\w,.:-]{0,50}\b(19[89]\d|20[012]\d)\b",
        front_matter,
    )
    if pub_match:
        try:
            yr = int(pub_match.group(1))
            if 1980 <= yr <= 2030:
                return yr, "citation_header"
        except (ValueError, IndexError):
            pass

    # 2. arXiv identifier pattern (e.g., arXiv:1706.03762 -> 2017, arXiv:2104.12345 -> 2021)
    arxiv_match = re.search(r"(?i)arxiv:(\d{2})\d{2}\.\d+", front_matter)
    if arxiv_match:
        try:
            yy = int(arxiv_match.group(1))
            yr = 2000 + yy if yy < 50 else 1900 + yy
            if 1990 <= yr <= 2030:
                return yr, "arxiv_id"
        except (ValueError, IndexError):
            pass

    # 3. PDF creation date (format D:YYYYMMDDHHmmSS) — low confidence: it is when the
    #    file was produced, not necessarily published. modDate is ignored (it
    #    changes whenever a file is re-saved).
    raw = (meta.get("creationDate") or "").strip()
    if raw.startswith("D:") and len(raw) >= 6:
        try:
            yr = int(raw[2:6])
            if 1980 <= yr <= 2030:
                return yr, "pdf_creation_date"
        except ValueError:
            pass

    # 4. Frequency of 4-digit years in body text, excluding references.
    body_text = full_text or ""
    references_match = re.search(
        r"(?im)^\s*(?:references|bibliography)\s*:?[ \t]*$",
        body_text,
    )
    if references_match:
        body_text = body_text[:references_match.start()]

    years = _YEAR_RE.findall(body_text[:2500])
    if years:
        from collections import Counter
        year_counts = Counter(int(y) for y in years)
        most_common_yr, count = year_counts.most_common(1)[0]
        if count >= 1:
            return most_common_yr, "text_regex"

    return None, "estimated"


def _extract_abstract(full_text: str) -> str:
    """
    Attempt to locate and extract the abstract section.
    Falls back to the first 500 characters of the text.
    """
    for pattern in _ABSTRACT_PATTERNS:
        match = pattern.search(full_text)
        if match:
            abstract = match.group(1).strip()
            # Trim to a reasonable length
            abstract = re.sub(r"\s+", " ", abstract)
            if len(abstract) > 100:
                return abstract[:2000]  # Cap at 2000 chars

    # Fallback: first paragraph after skipping the title line
    lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
    fallback_lines = lines[1:6] if len(lines) > 2 else lines
    fallback = " ".join(fallback_lines)
    return re.sub(r"\s+", " ", fallback)[:1000]
