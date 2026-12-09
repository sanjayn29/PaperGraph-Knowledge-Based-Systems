# PaperGraph — AI Research Discovery System

> A synergistic **Temporal Graph Neural Network (SE-TGN) + Large Language Model (LLM)** framework extended with **Research Gap Detection, Evidence Provenance, Human-in-the-Loop Personalization, Cross-Domain Discovery, and an Interactive Research Assistant**.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/UI-React%20%2B%20Tailwind-61DAFB.svg)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org)
[![NetworkX](https://img.shields.io/badge/Graph-NetworkX-orange.svg)](https://networkx.org)
[![License: Academic](https://img.shields.io/badge/License-Academic%20B.Tech-lightgrey.svg)]()

---

## ⚠️ Academic Disclaimer

> This system identifies **potentially interesting relationships** within the uploaded research papers. It does **not** claim to prove that a relationship is experimentally validated. Results are exploratory and designed to assist human researchers in discovering novel cross-domain hypotheses.

---

## 📋 Overview

PaperGraph implements the core methodology from the research paper:

> *"Uncovering novel scientific insights with a synergistic GNN-LLM framework"*  
> **Knowledge-Based Systems, 2025**

And extends it with **five novel research-oriented contributions** designed to enhance transparency, interdisciplinary discovery, researcher agency, and interactive exploration.

---

## 🏛️ Base Paper vs. Our Proposed Extensions

| Component / Feature | Category | Base Paper (KBS 2025) | PaperGraph (Our Extended System) |
|---|---|---|---|
| **Temporal Dynamic Graph** | Base Methodology | Multi-year continuous event streams | Chronologically sorted `TemporalEvent` stream with `TemporalGraph` |
| **SE-TGN Architecture** | Base Methodology | TGN with semantic message passing | PyTorch `NodeMemory` (GRU) + `TimeEncode` (Sinusoidal) + Link Classifier |
| **CREF Rubric Evaluation** | Base Methodology | LLM scoring (Novelty, Impact, Plausibility, Interdisciplinarity) | Gemini-powered CREF prompt pipeline with normalized 1–5 scoring |
| **GIC Insight Generation** | Base Methodology | Research direction, questions, and hypotheses | Gemini-powered structured insight generation with limitations |
| **Quantitative Benchmarking**| Base Methodology | AUC, AP, P@10, Recall@10, Hits@10, NDCG@10 | `scikit-learn` evaluator comparing Random, Graph, GCN, and SE-TGN |
| **1. Research Gap Detection**| 🌟 **Our Contribution** | ❌ Not in base paper | Multi-factor gap scoring (semantic, structural, temporal, cross-domain, novelty) |
| **2. Evidence & Provenance** | 🌟 **Our Contribution** | ❌ Not in base paper | Complete citation traceability, graph topology proofs, and evidence strength |
| **3. Human-in-the-Loop Rerank**| 🌟 **Our Contribution** | ❌ Static ranking only | Interactive feedback (👍 ⭐ 👎 🔖) + real-time personalized reranking without retraining |
| **4. Cross-Domain Discovery**| 🌟 **Our Contribution** | ❌ Not in base paper | 10-domain taxonomy, centroid embeddings, & synergy filtering |
| **5. Research Assistant** | 🌟 **Our Contribution** | ❌ Not in base paper | Context-grounded conversational agent with strict anti-hallucination guardrails |

---

## 🏗️ End-to-End System Architecture

```
                            Temporal Events
                                  │
                                  ▼
                            Model Selection
                            /              \
                           ▼                ▼
                        SE-TGN          GCN fallback
                           │                │
                           └───────┬────────┘
                                  ▼
                          Candidate Ranking
                                  │
                  ┌─────────────────┼─────────────────┐
                  ▼                 ▼                 ▼
            Research Gap       Cross-Domain       Evidence /
             Detection          Discovery        Provenance
                                  │
                                  ▼
                            Candidate Enrichment
                                  │
                                  ▼
                              CREF + GIC
                                  │
                                  ▼
                       Personalization and Assistant
```

SE-TGN is the primary temporal model when active. The GCN is a separate,
lightweight fallback/baseline; its output is not fed into SE-TGN.

### Discovery and evaluation scope

Normal discovery may use the complete uploaded corpus for candidate generation.
The evaluation path is separate: SE-TGN is trained and scored using only the
chronological training events, and held-out test events do not update its memory
before prediction. Static graph evaluation and optional GCN evaluation use a
graph built from training events only. Validation events are reserved by the
temporal split but are not used for model selection.

---

## 🌟 Detailed Academic Extensions

### 1. Research Gap Detection (`services/research_gap_detector.py`)
Detects underexplored scientific gaps where concepts are semantically compatible and prominent, yet weakly connected in the literature:
$$\text{ResearchGapScore} = 0.30 \cdot \text{Semantic} + 0.25 \cdot \text{Temporal} + 0.20 \cdot \text{Structural} + 0.15 \cdot \text{CrossDomain} + 0.10 \cdot \text{Novelty}$$

### Concept Extraction (`services/concept_extractor.py`)
Concepts are extracted with lightweight regex heuristics over each paper's title,
abstract, and complete extracted full text. The existing stopword filtering,
normalization, synonym mapping, and deduplication are applied afterward. This is
not spaCy noun-phrase parsing, transformer NER, syntactic parsing, or a trained
concept extraction model.

### 2. Evidence & Provenance System (`services/provenance.py`)
Guarantees full traceability so no insight appears as an ungrounded LLM hallucination:
* **Supporting Papers:** Direct co-occurrences and contextual mentions with exact titles, years, and authors.
* **Graph Topology Evidence:** Degrees, direct edge weights, and common bridge concepts.
* **Evidence Strength:** Classified as `HIGH`, `MEDIUM`, or `EXPLORATORY`.

### 3. Human-in-the-Loop Personalized Ranking (`services/user_feedback.py`)
Allows researchers to rate recommendations (👍 Useful, ⭐ High Value, 👎 Irrelevant, 🔖 Save):
$$\text{PersonalizedScore} = 0.70 \cdot \text{OriginalScore} + 0.15 \cdot \text{UserPreferenceScore} + 0.15 \cdot \text{FeedbackSimilarityScore}$$
Maintains a local researcher profile and displays rank movements (e.g. `#7` $\rightarrow$ `#2`, ▲ +5).

### 4. Cross-Domain Discovery (`services/domain_analyzer.py`)
Classifies concepts into 10 scientific domains using keyword anchors and dense centroid embeddings:
$$\text{CrossDomainScore} = 0.40 \cdot \text{DomainDistance} + 0.30 \cdot \text{SemanticCompatibility} + 0.20 \cdot \text{GapScore} + 0.10 \cdot \text{TemporalEmergence}$$
Enables filtering by specific discipline pairs (e.g. `AI ↔ Healthcare`, `AI ↔ Biology`).

### 5. Interactive Research Assistant (`services/research_assistant.py`)
A conversational assistant grounded in the current analysis session:
* Answers queries regarding recommendation rationales, supporting papers, gaps, and research questions.
* **Anti-Hallucination Guardrail:** Explicitly states *"I could not find sufficient evidence in the uploaded research corpus"* when questions exceed corpus evidence.

---

## 🚀 Quick Start

### 1. Navigate to the project directory
```bash
cd research_discovery
```

### 2. Activate virtual environment and install dependencies
```powershell
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric scikit-learn
```

### 3. Configure Gemini API Key
Create `.env` in `research_discovery/`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Launch the backend and the frontend
One command, from the repository root (installs the frontend packages on first use, starts both servers, and `Ctrl+C` stops both):
```bash
npm install
npm run dev
```

Or in two terminals:
```bash
# Terminal 1, in research_discovery/
uvicorn main:app --reload --port 8000

# Terminal 2, in ../frontend/
npm install
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser. API documentation is at [http://localhost:8000/docs](http://localhost:8000/docs).

Optional backend settings (in `.env`, see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `PAPERGRAPH_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated origins allowed to call the API |
| `PAPERGRAPH_MAX_FILE_MB` | `50` | Maximum size of one uploaded PDF |
| `PAPERGRAPH_UPLOAD_TTL_MINUTES` | `120` | Unused upload sessions are discarded after this time |

### REST API

All endpoints are under `/api`. The frontend uses only these endpoints; the Gemini key stays on the server.

| Method & path | Purpose |
|---|---|
| `GET /health`, `GET /config` | Liveness; component status (SE-TGN, GCN, LLM), limits, domain list |
| `POST /papers/upload` | Upload PDFs (multipart `files`, optional `session_id`); returns detected titles and years |
| `GET /papers/{session_id}` | Current upload session |
| `PATCH /papers/{session_id}/metadata` | Correct publication years (`{"years": {"file_id": 2021}}`) |
| `DELETE /papers/{session_id}/files/{file_id}`, `DELETE /papers/{session_id}` | Remove one paper, or the whole session |
| `POST /analysis/start` | Start the pipeline for a session (runs in a background worker) |
| `GET /analysis/jobs/{job_id}` | Progress (step *n*/9), result id or error |
| `GET /analysis/{id}/{section}` | `results`, `overview`, `insights`, `predictions`, `personalized-ranking`, `research-gaps`, `cross-domain`, `provenance`, `graph`, `temporal`, `evaluation`, `papers`, `concepts`, `technical` |
| `POST /analysis/{id}/feedback` | Record Useful / High Value / Irrelevant / Save; returns the recomputed personalized ranking |
| `POST /analysis/{id}/assistant` | Ask the grounded research assistant |
| `GET /history`, `GET /history/{id}` | Saved analyses (legacy records included) |

---

## 🧪 Unit Testing Suite

The repository includes **155 passing tests** covering all base modules, the 5 extensions and the REST API (`tests/test_api.py`). The frontend has its own Vitest suite (`cd frontend && npm test`).

```bash
python -m pytest tests/ -v
```

```
tests/test_domain_analyzer.py ........ [PASS]
tests/test_research_gap_detector.py ... [PASS]
tests/test_provenance.py .............. [PASS]
tests/test_user_feedback.py ........... [PASS]
tests/test_research_assistant.py ...... [PASS]
tests/test_history_compatibility.py ... [PASS]
tests/test_temporal_graph.py .......... [PASS]
tests/test_se_tgn.py .................. [PASS]
tests/test_evaluator.py ............... [PASS]
tests/test_api.py ..................... [PASS]
============================= 155 passed =============================
```

---

## 📁 Repository Structure

```
research_discovery/
├── main.py                         # FastAPI entry point (uvicorn main:app)
├── api/                            # REST layer: routes, Pydantic schemas, upload/job state, views
├── requirements.txt                # Core and optional dependencies
├── services/
│   ├── pdf_processor.py            # PDF ingestion & metadata extraction
│   ├── concept_extractor.py        # Heuristic regex extraction over complete extracted text
│   ├── embeddings.py               # all-MiniLM-L6-v2 dense embeddings
│   ├── graph_builder.py            # NetworkX co-occurrence graph builder
│   ├── temporal_graph.py           # Temporal event stream & train/val/test splits
│   ├── se_tgn.py                   # PyTorch SE-TGN temporal network
│   ├── gnn_model.py                # Optional GCN structural baseline
│   ├── graph_analyzer.py           # 3-tier candidate scoring formula
│   ├── domain_analyzer.py          # [EXTENSION] 10-domain taxonomy & cross-domain engine
│   ├── research_gap_detector.py    # [EXTENSION] Underexplored research gap detector
│   ├── provenance.py               # [EXTENSION] Citation & graph evidence tracker
│   ├── user_feedback.py            # [EXTENSION] Human-in-the-loop personalized reranker
│   ├── research_assistant.py       # [EXTENSION] Context-grounded conversational agent
│   ├── llm_service.py              # Gemini CREF & GIC service
│   ├── evaluator.py                # Formal quantitative benchmarks
│   ├── analysis_pipeline.py        # End-to-end orchestration pipeline
│   └── history_service.py          # Backward-compatible JSON history persistence
└── tests/                          # 155 automated tests (incl. tests/test_api.py)

frontend/                           # React + Vite + Tailwind CSS user interface
├── src/pages/                      # Dashboard, Upload, History and the analysis pages
├── src/components/                 # Shared UI, charts (Recharts), knowledge graph (react-force-graph)
├── src/services/api.js             # Axios client for /api
└── src/test/                       # Vitest + Testing Library tests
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
