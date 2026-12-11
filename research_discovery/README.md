# PaperGraph — AI Research Discovery System

> A temporal-graph and LLM framework for exploring candidate concept connections in a set of uploaded research papers, extended with **Research Gap Detection, Evidence Provenance, Human-in-the-Loop Personalization, Cross-Domain Discovery, and a corpus-grounded Research Assistant**.

[![Python](https://img.shields.io/badge/Python-3.11%2B%20(tested%203.13)-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/UI-React%20%2B%20Tailwind-61DAFB.svg)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-optional-EE4C2C.svg)](https://pytorch.org)
[![NetworkX](https://img.shields.io/badge/Graph-NetworkX-orange.svg)](https://networkx.org)

---

## ⚠️ Academic Disclaimer

> PaperGraph ranks **candidate relationships within the uploaded papers**. A ranking does not show that a relationship is new, promising or experimentally valid. Candidate scores are **uncalibrated ranking scores, not probabilities**. Research gaps are gaps **in the uploaded corpus only**, not in the wider literature. LLM output is checked against the corpus, but hallucinations are reduced, not eliminated: a human researcher must verify every claim.

---

## 📋 Overview

PaperGraph implements the core ideas of:

> *"Uncovering novel scientific insights with a synergistic GNN-LLM framework"*, **Knowledge-Based Systems, 2025**

It extends them with five research-oriented features (below). The learned models (SE-TGN and GCN) are used for ranking **only when they pass a validation gate** on the uploaded data. Otherwise the ranking uses graph and semantic heuristics, and the interface says so.

---

## 🏛️ Base Paper vs. PaperGraph

| Component | Base paper (KBS 2025) | PaperGraph |
|---|---|---|
| **Temporal dynamic graph** | Multi-year event streams | `TemporalEvent` stream and `TemporalGraph`, ordered by publication year |
| **SE-TGN** | TGN with semantic message passing | GRU node memory, sinusoidal time encoding and a link classifier, trained with truncated BPTT, early stopping and a validation gate |
| **CREF / GIC** | LLM rubric and insight generation | Gemini-based CREF scores and GIC insights; outputs are checked against the corpus, with a template fallback that makes no model claims |
| **Benchmarking** | AUC, AP, P@10, R@10, Hits@10, NDCG@10 | Leakage-free chronological evaluation against Random, Common-Neighbour, Static-Graph, Semantic, GCN (only if validated), SE-TGN and the combined PaperGraph ranking |
| **1. Research gaps** | — | Multi-factor *corpus-scope* gap scoring; components that cannot be computed are reported as "not computed" |
| **2. Evidence & provenance** | — | Verbatim excerpts (verified to contain the concept), graph evidence and a corpus-only evidence strength |
| **3. Personalisation** | — | 👍 ⭐ 👎 🔖 feedback with idempotent re-clicks, undo, and reranking without retraining |
| **4. Cross-domain discovery** | — | 10-domain taxonomy with an explicit **Uncertain** class; uncertain concepts are never treated as cross-domain |
| **5. Research assistant** | — | Retrieval-grounded answers; off-corpus questions are refused without calling the LLM |

---

## 🏗️ Pipeline

```
PDFs ─► text & metadata ─► concepts ─► embeddings ─► co-occurrence graph ─► temporal events
                                                                                  │
                     ┌────────────────────────────────────────────────────────────┘
                     ▼
     SE-TGN training + validation gate        GCN training + held-out-edge gate
                     └───────────────┬───────────────┘
                                     ▼
            Candidate ranking (single scoring module, weights stored with the result)
                                     │
             Domains ─► Research gaps ─► Provenance ─► Candidate enrichment ─► Cross-domain
                                     │
                          CREF + GIC (optional, Gemini)
                                     │
                Evaluation (separate, leakage-free) ─► History ─► Assistant / Personalisation
```

Every stage records its real status (`completed`, `skipped`, `not_validated`, `failed`) in `stage_status`. The frontend pipeline strip shows these values.

### How the candidate score is computed (`services/scoring.py`)

```
candidate_score = Σ wᵢ · signalᵢ / Σ wᵢ     over the active signals only
base weights:   graph 0.40 · semantic 0.30 · SE-TGN 0.30 · GCN 0.20
graph_score   = 0.45 × mean degree centrality + 0.30 × max betweenness + 0.25 × (1 − edge weight / max edge weight)
```

* A learned signal is **active only if** its model was trained and validated, and its scores are not constant.
* The weights actually used are stored in each result (`scoring`) and shown in the UI (Technical page, assistant explanations). For example, when neither model validates: `0.57 × graph + 0.43 × semantic`.
* Pairs that already co-occur in ≥ 3 papers and trivial pairs (synonyms, containment, morphological variants such as *Agent / Agentic* or *GPT / InstructGPT*) are excluded. The excluded counts are reported.

### Validation gates

| Model | Gate |
|---|---|
| **SE-TGN** | Train on all years except the last; validate on pairs that are new in the last year. Requires AUC ≥ 0.60, must beat the common-neighbour and semantic-similarity baselines, and the score standard deviation must be ≥ 1e-3. Training is seeded (seed 42). |
| **GCN** | 15% of edges are held out. Requires AUC ≥ 0.60 and must beat the common-neighbour and semantic baselines. |

Example (5 test PDFs, 2 publication years): SE-TGN validation AUC 0.41 and GCN 0.83 against a common-neighbour AUC of 0.94. **Neither was used**, and the ranking fell back to graph + semantic. This is the intended behaviour: a model is not used just because it produces varied scores.

### Evaluation protocol (`services/evaluator.py`)

* Needs papers from **at least 4 distinct publication years**. Otherwise evaluation is skipped and the reason is shown; no metric is reported.
* Chronological train / validation / test split by year.
* The **vocabulary comes from training-period concepts only**. The candidate universe is vocabulary pairs not seen in train or validation. Positives are pairs that first appear in the test period.
* Hits@K is OGB-style (it is reported as unavailable when there are fewer than K negatives). Constant-score methods are flagged.
* Ablations: `se_tgn_only`, `graph_only`, `semantic_only`.

---

## 🌟 Extensions

### 1. Research gap detection (`services/research_gap_detector.py`)
$$\text{GapScore} = \frac{\sum_k w_k \cdot c_k}{\sum_k w_k}\quad w = \{\text{semantic } 0.30,\ \text{temporal } 0.25,\ \text{structural } 0.20,\ \text{cross-domain } 0.15,\ \text{novelty } 0.10\}$$
The sum runs only over components that could be computed; there are no 0.5 placeholders. Scope: **the uploaded corpus**.

### Concept extraction (`services/concept_extractor.py`)
Regex heuristics over each paper's title, abstract and full text, followed by stop-word filtering, normalisation (singularisation, synonym and acronym mapping, de-capitalising heading words such as "REASONING", rejecting hyphen fragments such as "To-End") and de-duplication. This is not NER or a trained extraction model.

### 2. Evidence & provenance (`services/provenance.py`)
* Supporting papers, with excerpts copied verbatim from the PDF text and flagged `excerpt_verified`.
* Graph evidence: degrees, edge weight, shortest path, common neighbours.
* **Evidence strength** uses corpus evidence only, never the model score: `HIGH` = co-occur in ≥ 2 papers; `MEDIUM` = co-occur in 1 paper or share a neighbour; `EXPLORATORY` = neither.

### 3. Personalised ranking (`services/user_feedback.py`)
$$\text{Personalised} = 0.70\cdot\text{Original} + 0.15\cdot\text{Preference} + 0.15\cdot\text{FeedbackSimilarity}$$
Feedback is stored per analysis and per pair. Clicking the same rating again undoes it. A corrupt feedback file is backed up, never overwritten (the API returns 503).

### 4. Cross-domain discovery (`services/domain_analyzer.py`)
A concept gets a domain by keyword anchors or by centroid similarity (≥ 0.35, with a margin ≥ 0.03 over the runner-up); otherwise it is **Uncertain**.
$$\text{CrossDomain} = \frac{\sum_k w_k c_k}{\sum_k w_k},\quad w=\{\text{domain distance } 0.40,\ \text{semantic } 0.30,\ \text{gap } 0.20,\ \text{temporal } 0.10\}$$

### 5. Research assistant (`services/research_assistant.py`)
* Retrieves matching concepts, titles and abstracts.
* If the question's topics are not in the corpus, it answers *"I could not find sufficient evidence in the uploaded research corpus."* **without calling Gemini**.
* Corpus text is passed to Gemini as untrusted data, separately from the system instructions.
* Each reply is labelled `gemini`, `rule_based` or `insufficient_evidence`.

---

## 🚀 Quick Start

```powershell
cd research_discovery
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# optional learned models
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric scikit-learn
copy .env.example .env      # then fill in values; never commit .env
```

From the repository root, `npm install` then `npm run dev` starts both servers. Alternatively, run `uvicorn main:app --port 8000` in `research_discovery/` and `npm run dev` in `frontend/`. The app is at http://localhost:5173 and the API docs at http://localhost:8000/docs.

### Configuration (`.env`, see `.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Optional. Without it, CREF/GIC are skipped and the assistant is rule-based |
| `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS` | `gemini-3.8-flash` | Model ids (checked against Google's model list, Dec 2026) |
| `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_ATTEMPTS` | see example | Bounded LLM calls |
| `PAPERGRAPH_API_TOKEN` | empty (off) | If set, every `/api` request except `/api/health` needs `Authorization: Bearer <token>` (frontend: `VITE_API_TOKEN`) |
| `PAPERGRAPH_CORS_ORIGINS` | localhost:5173 | Allowed origins |
| `PAPERGRAPH_MAX_FILE_MB` / `PAPERGRAPH_MAX_REQUEST_MB` | 50 / 520 | Upload size limits (413 if exceeded) |
| `PAPERGRAPH_MAX_PDF_PAGES` / `PAPERGRAPH_PDF_TIMEOUT_SECONDS` | 60 / 60 | Pages processed per PDF and the per-PDF time budget (truncation is reported) |
| `PAPERGRAPH_RATE_LIMIT_PER_MINUTE` | 120 | Write requests per client per minute (429) |
| `PAPERGRAPH_MAX_QUEUED_JOBS` | 3 | Concurrent analysis jobs (429) |
| `PAPERGRAPH_HISTORY_RETENTION_DAYS` | 0 (keep forever) | Automatic history purge at startup |
| `PAPERGRAPH_STORE_EXCERPTS` | 1 | Set to 0 to omit PDF excerpts from saved results |
| `PAPERGRAPH_WARM_UP` | 1 | Load the embedding model in the background at startup |

Bind the backend to `127.0.0.1` unless `PAPERGRAPH_API_TOKEN` is set. Every response carries an `X-Request-ID`; 500 errors include an error id for log lookup.

### REST API (all under `/api`)

| Method & path | Purpose |
|---|---|
| `GET /health`, `GET /config` | Liveness; component status, limits, domains |
| `POST /papers/upload` | Upload PDFs. Rejects broken, encrypted or non-PDF files and duplicates (by content hash). Returns titles, years with their source and confidence, and research-paper signals |
| `GET /papers/{session_id}` | Current upload session |
| `PATCH /papers/{session_id}/metadata` | Correct publication years (an edited year is recorded as `manual`) |
| `DELETE /papers/{session_id}/files/{file_id}`, `DELETE /papers/{session_id}` | Remove one paper or the whole session |
| `POST /analysis/start`, `GET /analysis/jobs/{job_id}` | Start a background analysis; poll progress |
| `GET /analysis/{id}/{section}` | `results`, `overview`, `insights`, `predictions`, `personalized-ranking`, `research-gaps`, `cross-domain`, `provenance`, `graph`, `temporal`, `evaluation`, `papers`, `concepts`, `technical` |
| `POST /analysis/{id}/feedback`, `POST /analysis/{id}/feedback/remove` | Record or undo feedback |
| `POST /analysis/{id}/assistant` | Grounded research assistant |
| `GET /history`, `GET /history/{id}`, `DELETE /history/{id}` | Saved analyses (legacy records are readable) |

---

## 🧪 Tests

```bash
# from the repository root
.venv/Scripts/python.exe -m pytest research_discovery/tests -q     # 250 tests
cd frontend && npx vitest run                                       # 39 tests
```

The Gemini client is mocked in all tests, so no network or paid calls are made. A session fixture (`tests/conftest.py`) fails the run if any test modifies files in `data/`.

---

## 📁 Repository Structure

```
research_discovery/
├── main.py                 # FastAPI app: request ids, optional token, rate and size limits
├── api/                    # routes, schemas, upload/job state, response views
├── services/
│   ├── pdf_processor.py    # PDF validation, text, year source/confidence, content hash
│   ├── concept_extractor.py, embeddings.py, graph_builder.py, temporal_graph.py
│   ├── se_tgn.py           # SE-TGN with validation gate
│   ├── gnn_model.py        # GCN autoencoder with held-out-edge gate
│   ├── scoring.py          # single source of truth for candidate scores
│   ├── graph_analyzer.py   # candidate generation, exclusions, ranking
│   ├── domain_analyzer.py, research_gap_detector.py, provenance.py
│   ├── user_feedback.py, research_assistant.py, llm_service.py
│   ├── evaluator.py        # leakage-free metrics and baselines
│   ├── analysis_pipeline.py, history_service.py
├── utils/                  # text normalisation, JSON helpers
├── data/                   # local history and feedback (gitignored user data)
└── tests/
frontend/                   # React + Vite + Tailwind
```
## 👨‍💻 Author

**Sanjay N**
🚀 Freelancer  

🐙 Email: sanjayn29.aiml@gmail.com  

🌐 Portfolio: https://sanjayn.me  

💼 LinkedIn: https://linkedin.com/in/sanjayn29

---

## ⭐ Support

If you like this project, consider giving it a **star ⭐ on GitHub**.
