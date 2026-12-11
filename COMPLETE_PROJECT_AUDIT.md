# PaperGraph — Complete Project Audit

| | |
|---|---|
| **Audit date** | 2026-12-11 |
| **Branch / commit** | `v2` @ `95058bc` ("PaperGraph V2 - React frontend, FastAPI backend and architecture improvements") |
| **Scope** | Entire repository: `research_discovery/` (FastAPI backend + ML pipeline), `frontend/` (React SPA), `scripts/`, `tests/`, docs, `Documents/` sample corpus, `data/` stores, git history |
| **Mode** | Read-only. No application code, dependencies, databases or external services were modified. No commits, pushes, builds of release artifacts or deployments. The only file created is this report. |
| **LLM calls** | None. Gemini was deliberately **not** called (it would send the local API key to an external service and consume quota). All LLM behaviour below is verified with offline unit-level calls on the parsing code or is marked *Not Tested*. |

**Verification legend**

- **Confirmed**: reproduced by running code (tests, scripts, an end-to-end run, or inspection of stored data). The evidence column says how.
- **Potential**: established by reading the code but not executed.
- **Not Tested**: could not be verified in this audit. The reason is stated.

Line numbers refer to commit `95058bc`.

---

## 1. Executive Summary

PaperGraph runs well as software. The backend test suite (155 tests) and the frontend test suite (18 tests) pass. The production frontend build succeeds. `npm audit` reports 0 vulnerabilities, and the full upload → analyse → results flow completes end to end through the HTTP API (85 s for 5 PDFs).

**However, the analytical output, which is the product's core value, is largely not what the UI and docs claim it is.** In the end-to-end run and in all 20 stored history records:

1. **The SE-TGN temporal model has no discriminative power.** Only its link-predictor MLP is trained. The GRU memory and TimeEncode parameters never receive gradients (verified: they are bit-identical before and after training). The scores it outputs collapse to a constant for every candidate (0.5846 for all top-20 candidates in the end-to-end run, 1.0 for every pair in the latest stored record). SE-TGN is 50 % of the candidate score.
2. **The GCN baseline uses random, untrained weights**, yet it is weighted 30 % in the non-SE-TGN formula. Its scores were 0.995–1.0 for everything.
3. **Many "discoveries" are trivial surface variants of the same concept**, for example "Large Language Model + With Large Language Model", "End-User + End-Users", "Ai-Generated + Ai-Driven". Regex concept extraction has no stemming or plural handling and carries a filter bug.
4. **Domain classification is broken.** The embedding-centroid path always returns an empty dict (key-case mismatch), so ~90 % of concepts fall back to "Computer Science / 0.50". Keyword substring matching then misfires ("General Purpose" → Biology because it contains "gene").
5. **Cross-domain synergy uses a placeholder gap score (0.5) and always-empty supporting papers**, because it runs before the data it depends on is computed.
6. **The evaluation module has never produced metrics on real data.** All 20 stored records show `sufficient_data = False` because it needs ≥ 4 distinct publication years. Its design also leaks future information.
7. **The fallback text, the assistant and the UI make claims the data does not support.** They say "identified through SE-TGN temporal graph analysis", "high probability of emerging co-occurrence", "LLM evaluation active" and "replies that it could not find sufficient evidence". These appear regardless of whether SE-TGN or the LLM actually contributed.
8. **The year-source bug marks every paper's year as "manual"**, even when it was auto-detected. The test suite asserts this buggy behaviour.
9. **There is no authentication.** Any client that can reach the API can read every past analysis (which can include PII from uploaded documents), poison the global feedback profile, and submit unbounded uploads or analysis jobs.
10. **Running the backend test suite modifies the real, git-tracked `research_discovery/data/user_feedback.json`.** It happened during this audit and the file was restored with `git checkout`. On a decode error the feedback store can also silently wipe all contexts.

**Verdict: Not production-ready.** It is a working research prototype and demo. The engineering scaffolding (API, job runner, React UI, tests) is reasonable. The scientific outputs are currently not trustworthy, and parts of the UI and docs overstate them. See §17.

---

## 2. Project Overview and Architecture

PaperGraph is a "research discovery" tool. A user uploads 5–10 PDF papers. The system extracts concepts, builds a concept co-occurrence graph and a timestamped event stream, and ranks unseen concept pairs as candidate research directions. It does this with a semantic-similarity score, graph-structure score, temporal model (SE-TGN) and an optional GCN. It then enriches the top candidates with domain, research-gap, cross-domain, provenance and personalisation signals. It optionally asks Gemini to score (CREF) and explain (GIC) the top 3. Results are browsed in a multi-page React app with an assistant chat.

```
Browser (React 19 SPA, Vite dev server :5173)
   │  axios  /api/*  (Vite proxy)
   ▼
FastAPI app  (research_discovery/main.py, uvicorn 127.0.0.1:8000)
   ├── api/routes/*         HTTP layer (sessions, uploads, analyses, results, history, feedback, assistant, config, health)
   ├── api/state.py         In-memory UploadStore · JobManager (1 worker thread) · ResultStore (LRU)
   ├── api/views.py         Shapes stored records into per-page view models
   └── services/analysis_pipeline.py   ← the 13-step pipeline
          pdf_processor → concept_extractor → embeddings → graph_builder →
          temporal_graph → se_tgn → gnn_model → graph_analyzer.rank_candidates →
          domain_analyzer → research_gap_detector → (cross-domain) → provenance →
          user_feedback (personalisation) → llm_service (CREF/GIC, top 3) →
          evaluator → history_service (JSON file)
Persistence: data/history/*.json (git-ignored), research_discovery/data/user_feedback.json (tracked!)
External:    Google Gemini via google-genai (optional), HuggingFace model download (first run)
```

`scripts/dev.mjs` (`npm run dev`) finds Python, checks dependencies, starts uvicorn, waits for `/api/health`, then starts Vite.

---

## 3. Technology Stack

| Layer | Technology (installed version) |
|---|---|
| Runtime | Python 3.13.7 (`.venv`), Node (npm workspaces) |
| API | FastAPI 0.165, Starlette 1.6, Pydantic 2.13, Uvicorn |
| PDF | PyMuPDF 1.28 |
| NLP / embeddings | sentence-transformers 6.0, `all-MiniLM-L6-v2` (384-d) |
| Graph | NetworkX 3.6 |
| Temporal model | PyTorch 2.13 (CPU): custom SE-TGN (GRUCell memory, TimeEncode, MLP link predictor) |
| GNN baseline | torch-geometric 2.8 (GCNConv) |
| Metrics | scikit-learn 1.9 (AUC, AP) + custom P@K / Recall@K / Hits@K / NDCG@K |
| LLM | google-genai 2.20 (Gemini) |
| Frontend | React 19, Vite 8, Tailwind 4, react-router 7, axios, recharts, react-force-graph-2d, react-markdown |
| Tests | pytest (155 tests), Vitest 5 (18 tests) |
| Lint / types | **None configured** (no ESLint, ruff, flake8, mypy, TypeScript) |

Notes: `requirements.txt` has no upper bounds and there is no lock file. `torch` is commented out in `requirements.txt` but required at runtime for SE-TGN. Streamlit and plotly are installed in the venv as leftovers from the V1 UI.

---

## 4. Complete Folder and File Analysis

| Path | Purpose | Assessment |
|---|---|---|
| `package.json`, `scripts/dev.mjs` | Root workspace and dual-server launcher | Works. Windows child-process shutdown is *Not Tested*. |
| `README.md` | User docs | Claims 155 tests (correct). Describes SE-TGN GRU/TimeEncode as if they learn (inaccurate, see HAL-01). |
| `PROJECT_EXPLAINER.md`, `IMPLEMENTATION.md`, `INTERVIEW.md` | Narrative docs | Explainer says 130 tests (stale), refers to Streamlit "Tab 6/Tab 9" (stale UI), and calls the system a "strict anti-hallucination guardrail" (over-claim). |
| `.gitignore` | | Ignores `.env` and `data/history/*.json`. Does **not** ignore `research_discovery/data/user_feedback.json` (tracked runtime data). |
| `Documents/` (≈ 61 MB) | Sample PDFs committed to git | Includes a publisher-copyright base paper. `bs3.pdf` ≡ `bs4.pdf` and `bs9.pdf` ≡ `bs10.pdf` (byte-identical). Bloats the repo. |
| `research_discovery/main.py` | App factory, CORS, exception handler, router mount | OK. No auth, no body-size limit. |
| `research_discovery/api/config.py` | Settings (5–10 papers, 50 MB/file, years 1950–2030, TTL 120 min) | OK. |
| `research_discovery/api/state.py` | Upload/job/result in-memory stores | Several bugs (BUG-01, BUG-14, PERF-04/05). |
| `research_discovery/api/views.py` | View-model shaping | Hard-coded formulas, double query, misleading `llm_available`. |
| `research_discovery/api/routes/*.py` | Endpoints | Thin and consistent. |
| `research_discovery/api/schemas/__init__.py` | Pydantic models | `ErrorResponse` unused. |
| `research_discovery/api/serialization.py`, `dependencies.py` | Helpers | OK. |
| `research_discovery/services/analysis_pipeline.py` | Orchestrator (≈ 720 lines) | Ordering bug, misleading fallback text, duplicate helper. |
| `research_discovery/services/pdf_processor.py` | Text, title and year extraction | Year from creation metadata; no page or time limits. |
| `research_discovery/services/concept_extractor.py` | Regex noun-phrase concepts | Inverted filter, top-N bias, no normalisation. |
| `research_discovery/services/embeddings.py` | MiniLM wrapper | `is_available` optimistic; not thread-safe. |
| `research_discovery/services/graph_builder.py` | Co-occurrence graph and events | `frequency` ≡ `paper_count`; unused helpers. |
| `research_discovery/services/graph_analyzer.py` | Candidate ranking | Weighted formula dominated by constant or random terms. |
| `research_discovery/services/temporal_graph.py` | Event stream and temporal split | OK; needs ≥ 4 years for evaluation. |
| `research_discovery/services/se_tgn.py` | SE-TGN model | Memory and time encoder never trained; biased negatives. |
| `research_discovery/services/gnn_model.py` | GCN baseline | Untrained random weights. |
| `research_discovery/services/evaluator.py` | Link-prediction metrics | Never runs on realistic corpora; leakage. |
| `research_discovery/services/llm_service.py` | Gemini CREF/GIC | Fragile parsing, no timeout, trusts LLM IDs. |
| `research_discovery/services/research_assistant.py` | Chat assistant | Rule-based fallback overclaims; never says "insufficient evidence". |
| `research_discovery/services/domain_analyzer.py` | Domain classification and cross-domain | Centroid bug, substring misfires. |
| `research_discovery/services/research_gap_detector.py` | Gap detection | Template text overclaims. |
| `research_discovery/services/provenance.py` | Evidence strength | Threshold inflated by saturated scores. |
| `research_discovery/services/user_feedback.py` | Personalisation store | Global, non-atomic, data-loss path. |
| `research_discovery/services/history_service.py` | JSON history | Prefix-glob lookup; double parse. |
| `research_discovery/utils/text_utils.py`, `json_utils.py` | Helpers | Duplicate dict key; greedy JSON regex. |
| `research_discovery/data/user_feedback.json` | Runtime feedback store (tracked) | Mutated by tests (TEST-01). |
| `data/history/` | Saved analyses (git-ignored, 20 files) | Contain PII from non-research uploads (SEC-03). |
| `research_discovery/models/README.md` | Placeholder | No model weights are persisted; SE-TGN retrains on every analysis. |
| `tests/` (15 files, 155 tests) | Backend tests | Pass. One test enshrines a bug; one writes real data. |
| `frontend/src/` | React SPA (pages, components, contexts, hooks, utils) | Builds. No ErrorBoundary; several misleading labels. |
| `frontend/src/**/*.test.jsx` (6 files, 18 tests) | Frontend tests | Pass. 8 analysis pages untested. |
| `frontend/.gitignore` | | Contains ineffective Python and `research_discovery/...` patterns copied from the root. |

---

## 5. Application Workflow and Data Flow

1. `POST /api/sessions` creates an upload session. This also triggers `UploadStore.sweep()` of expired sessions; it is the only place sweeping happens.
2. `POST /api/sessions/{id}/files`: extension and `%PDF-` magic checks (`state.py:192`), a duplicate-filename check (`state.py:200`), the file written to a temp dir, then a **full `process_pdf` preview** to detect title and year.
3. `PATCH` year overrides (optional) → `POST /api/analyses` → `JobManager.start` queues on a **single worker thread**. `year_overrides` is built for **all** files (`state.py:405`).
4. Pipeline (`analysis_pipeline.py`):
   - Text → concepts (`top_n=80`) → embeddings (cold MiniLM load ≈ 29 s) → graph → events.
   - SE-TGN training (≈ 64 s for 5 papers) → GCN (random weights).
   - `rank_candidates` (top 20) → domains → gaps (threshold 0.45).
   - **Cross-domain (line 307)**, then provenance and personalisation, then **candidate enrichment that adds `research_gap` (line 340+)**. Cross-domain runs before the enrichment it needs.
   - LLM CREF/GIC on the top 3, or `_build_fallback_result` (line 415).
   - Evaluation (needs ≥ 4 years) → save to `data/history/analysis_*.json`.
5. The frontend polls `GET /api/analyses/{job}` every second, then navigates to `/analysis/{id}/*`. Each page calls a view endpoint (`views.py`) that reshapes the stored record. The graph view **rebuilds the NetworkX graph on every request** (`views.py:366`).
6. Feedback: `POST /api/feedback` → `user_feedback.json` (global, keyed by `created_at`).
7. Assistant: `POST /api/assistant` → Gemini or rule-based fallback. The history is kept in browser localStorage.

---

## 6. Feature-wise Working Status

| Feature | Status | Evidence |
|---|---|---|
| Session and PDF upload | **Works** with gaps | E2E: 201 on valid PDFs, 400 on `.txt`, 404 on unknown session; path traversal name `../../evil.pdf` sanitised to `evil.pdf`. Junk non-PDF bytes starting with `%PDF-` accepted. Duplicate-content PDFs accepted. |
| Year auto-detection | **Partially works** | E2E detected 2026/2026/2026/2026/2025 via citation header. Accuracy against true publication years *Not Tested*. Falls back to PDF `creationDate` (file creation, not publication). |
| Year source reporting | **Broken** | Every paper reported as `manual` (BUG-01). |
| Analysis job runner | **Works** | E2E job completed in 85.4 s; status polling OK. Single worker; no cancellation. |
| Concept extraction | **Works, low quality** | Produces 38–57 concepts per paper; trivial and duplicate variants; paper-order bias (BUG-05/06). |
| Knowledge graph view | **Works** | 0.04 s, 193 KB. "Frequency" stat duplicates "Papers". |
| SE-TGN scoring | **Runs, not meaningful** | Constant scores (HAL-02). |
| GCN baseline | **Runs, not meaningful** | Random weights (HAL-03). |
| Candidate ranking | **Works mechanically** | Ranking effectively driven by graph and semantic terms only. |
| Domain classification | **Broken** | Centroids `{}`; 71 of 80 concepts → Computer Science in E2E. |
| Research gaps | **Works mechanically** | 0 gaps in many stored records; template text overclaims. |
| Cross-domain discovery | **Partially broken** | Placeholder gap 0.5, empty supporting papers (BUG-03). |
| Provenance / evidence strength | **Works, uninformative** | Uniform HIGH or MEDIUM across all candidates. |
| Personalisation / feedback | **Works, unsafe** | Global store, stacking clicks, data-loss path (BUG-11/12). |
| LLM CREF / GIC | *Not Tested live* | Parsing verified offline: crashes on string scores, defaults to 3, accepts hallucinated IDs. 2 of 20 stored records show `llm_available=True` with `novelty=None` (silent LLM failure). |
| Template fallback insight | **Works, misleading** | Claims SE-TGN/temporal evidence regardless (HAL-04). |
| Evaluation / ablation | **Never produced metrics on real data** | `sufficient_data=False` in all 20 records and in E2E. Unit tests pass on synthetic data. |
| History list / load | **Works**, with bug | Prefix-glob match (BUG-09). No delete route. |
| Research assistant | **Works, misleading fallback** | "quantum gravity" question returned the paper list, not "insufficient evidence". |
| Technical page | **Works, partly inaccurate** | Formula strings hard-coded; `gnn_active` uses the current server environment. |
| Dark mode, routing, layout | *Not Tested* in a browser | Covered only by Vitest render tests. |

---

## 7. Unused Files, Components and Code

Found by a static cross-reference script (definition vs. reference across `research_discovery/` and `frontend/src`) and confirmed with grep.

| ID | Item | File : Line | Notes |
|---|---|---|---|
| UNUSED-01 | `clean_text()` | `research_discovery/utils/text_utils.py:199` | Never called. |
| UNUSED-02 | `get_top_concepts()`, `build_temporal_events()` wrapper | `research_discovery/services/graph_builder.py` | Not referenced outside tests or the module. |
| UNUSED-03 | `math` import | `research_discovery/services/graph_analyzer.py:38` | |
| UNUSED-04 | `math` import; `NEG_SAMPLE_RATIO`; `summarize_scores()`; `compute_setgn_scores()` (tests only) | `research_discovery/services/se_tgn.py:56` and module | `query_time` param (`se_tgn.py:493`) only used to compute a value that does not affect scores. |
| UNUSED-05 | `PyGData`, `GATConv` imports; `summarize_gnn_scores()`; `se_tgn_status_label()` | `research_discovery/services/gnn_model.py:50-51` | |
| UNUSED-06 | `field` import | `research_discovery/services/temporal_graph.py:31` | |
| UNUSED-07 | `os`, `nx` imports; `full_prompt` variable; `active_candidate` param never supplied by API | `research_discovery/services/research_assistant.py:18,20,156` | |
| UNUSED-08 | `os` import; `delete_analysis()` (no route) | `research_discovery/services/history_service.py:17` | |
| UNUSED-09 | `os` import; `custom_profile` param; `already_known` / `not_my_area` weights unreachable from UI/API | `research_discovery/services/user_feedback.py:21,40` | |
| UNUSED-10 | `evaluator_status()` | `research_discovery/services/evaluator.py` | |
| UNUSED-11 | `ACADEMIC_STOPWORDS` import; `source` param | `research_discovery/services/concept_extractor.py` | |
| UNUSED-12 | `_extract_year()` (deprecated, tests only) | `research_discovery/services/pdf_processor.py` | |
| UNUSED-13 | `ErrorResponse` schema | `research_discovery/api/schemas/__init__.py` | |
| UNUSED-14 | `disclaimer`, `assistant_greeting` in config payload | `research_discovery/api/views.py` (`config_payload`) | Frontend hard-codes its own copies in `Assistant.jsx`. |
| UNUSED-15 | `pct` export | `frontend/src/utils/format.js:4` | |
| UNUSED-16 | `api.health` client method | `frontend/src/api` | Only `scripts/dev.mjs` hits `/api/health`. |
| UNUSED-17 | Python and `research_discovery/…` patterns | `frontend/.gitignore` | Ineffective in that folder. |
| UNUSED-18 | Duplicate PDFs `bs4.pdf`, `bs10.pdf` | `Documents/` | Byte-identical to `bs3.pdf`, `bs9.pdf`. |
| UNUSED-19 | Streamlit and plotly in venv | `.venv` | V1 leftovers; not in `requirements.txt`. Not removed (no permission). |
| UNUSED-20 | Duplicate `distribution()` helper | `research_discovery/services/analysis_pipeline.py:40` and `:586` | Same logic defined twice. |

---

## 8. Bugs and Root Causes

| Issue ID | Issue | Severity | File Path | Line | Root Cause | Evidence | Impact | Solution | Verification |
|---|---|---|---|---|---|---|---|---|---|
| BUG-01 | Every paper's `year_source` is reported as "manual", even when auto-detected | High | `research_discovery/api/state.py` | 405 | `year_overrides` is built from **all** files, not just ones the user edited; `pdf_processor.py:157` then sets `year_source="manual"` | E2E (E7): all 5 papers "manual" despite citation-header detection at upload; all API-era history records "manual"; `tests/test_api.py` ≈ 373 asserts `{"manual"}` | Users and provenance cannot tell detected years from user-entered ones; UI Papers page shows "Manual" everywhere | Track a `year_edited` flag per file and only send overrides for edited files; fix the test | Confirmed |
| BUG-02 | Domain embedding centroids are always empty | High | `research_discovery/services/domain_analyzer.py` | 204 | Lowercase domain keywords looked up in a dict keyed by Title-Case concept names (`if kw in concept_embeddings`) | V4: `build_domain_centroid_embeddings` returned `{}`; history: ≈ 90 % of concepts "Computer Science" at 0.50 | Domain labels, cross-domain distances and synergy are essentially meaningless | Normalise keys (lowercase both sides) or embed the domain keyword lists directly | Confirmed |
| BUG-03 | Cross-domain synergy uses placeholder gap 0.5 and empty supporting papers | High | `research_discovery/services/analysis_pipeline.py` | 307 (call) vs 340–361 (enrichment) | `extract_cross_domain_discoveries` runs before candidates get `research_gap` / `supporting_papers`; `domain_analyzer.py:288` defaults to 0.5, `:310` to `[]` | History: every cross-domain `supporting_papers` empty; E2E E12: `[0]` | 20 % of synergy is a constant; UI shows unsupported discoveries | Move cross-domain extraction after enrichment, or pass gap and paper data explicitly | Confirmed |
| BUG-04 | Keyword substring matching misclassifies domains | High | `research_discovery/services/domain_analyzer.py` | 157 | `if kw in concept_lower` substring test ("gene"⊂"general", "rna"⊂"internal", "api"⊂"rapid") | V3: "General Purpose", "Internal Representation", "Alternative Approach" → Biology & Bioinformatics (0.65); "Policy Gradient" → Mathematics; "Spinning Disk" → Physics | False cross-domain "discoveries" | Word-boundary or token-set matching | Confirmed |
| BUG-05 | Inverted acronym filter in `_is_candidate` | Medium | `research_discovery/services/concept_extractor.py` | 201 | `if words.intersection(_NON_CONCEPT_ACRONYMS): return True` accepts phrases it should reject | V5: `_is_candidate` True for "IEEE Transactions", "ACM Computing Surveys", "GPU Cluster Usa" | Venue names and boilerplate become concepts | Return `False` there; add a regression test | Confirmed |
| BUG-06 | `top_n=80` concept cut biased by paper order | High | `research_discovery/services/concept_extractor.py` | 309 | Global frequency sort with ties broken by insertion order (first papers first) | V6: synthetic 5-paper corpus → concepts kept per paper `[40, 40, 0, 0, 0]` | Later papers can be silently dropped from the analysis | Per-paper quotas or TF-IDF ranking with deterministic tie-break | Confirmed |
| BUG-07 | No plural, stem or prefix normalisation; duplicate `SYNONYM_MAP` key | High | `research_discovery/utils/text_utils.py` | 124–125, 181 | `normalize_concept` only title-cases and applies a small synonym map; the same key appears twice | E10: top candidates "Large Language Model + With Large Language Model", "End-User + End-Users", "Ai-Generated + Ai-Driven" | Top "discoveries" are trivial near-duplicates | Lemmatise, strip leading function words, merge by embedding similarity > threshold, skip pairs with high string overlap | Confirmed |
| BUG-08 | `.title()` mangles acronyms | Low | `research_discovery/utils/text_utils.py` | 181 | `str.title()` on hyphenated acronyms | Stored concepts like "Se-Tgn", "Oop", "Ai-Driven" | Cosmetic; also defeats synonym matching | Preserve all-caps tokens | Confirmed |
| BUG-09 | `load_analysis` uses a prefix glob | Medium | `research_discovery/services/history_service.py` | 163 | `glob(f"{analysis_id}*.json")` takes the first match | V10: `load_analysis('analysis_2026')` returned an arbitrary record | Wrong record can be served for a malformed or partial ID | Exact filename match and ID format validation | Confirmed |
| BUG-10 | CREF parsing crashes on string scores; defaults missing scores to 3 | High | `research_discovery/services/llm_service.py` | 290 | `int(max(1, min(5, parsed.get("novelty", 3))))` with no type coercion; default 3 | V7: `"4"` → `TypeError`; V9: `{}` → all scores 3 | Valid LLM answers discarded, or fabricated mid-scores presented as LLM judgements | Coerce with `int(float(x))` in try/except; mark missing fields as `None` and treat as failed evaluation | Confirmed |
| BUG-11 | Feedback store can wipe all contexts | High | `research_discovery/services/user_feedback.py` | 57–67, 90 | Loader returns an empty profile on JSON error; next save overwrites the file; writes are non-atomic | Code path read; `safe_json_dump` (atomic) exists in `json_utils.py` but is not used here | Permanent loss of all users' feedback after one corrupt write | Atomic write; on decode error back up the bad file and refuse to overwrite | Potential |
| BUG-12 | Feedback is global, not idempotent, no undo | Medium | `research_discovery/services/user_feedback.py` | module; `clear_user_profile` at 159 | Single file for all users; each click adds weight; `clear_user_profile()` with no ID overwrites everything | Code read; `Predictions.jsx` allows repeat submissions | Personalisation easily skewed or poisoned | Per-user/session scoping; dedupe per (context, pair); toggle semantics | Potential |
| BUG-13 | Assistant query duplicated in prompt | Low | `research_discovery/api/views.py` / `research_discovery/services/research_assistant.py` | 508 / 150–155 | View appends the query to history; service appends `User: {query}` again | Code read | Wasted tokens; may bias LLM | Append in one place only | Potential |
| BUG-14 | Upload check-then-act race | Low | `research_discovery/api/state.py` | 200 | Lock released before the file is written and registered | Code read | Concurrent same-name uploads can both pass, and the 10-file limit can be exceeded | Hold the lock or re-check on insert | Potential |
| BUG-15 | `embeddings.is_available()` optimistic; `get_model()` not thread-safe | Medium | `research_discovery/services/embeddings.py` | 93, 47–58 | Availability = package importable, not model loadable; lazy global init without a lock | Code read; cold load ≈ 29 s observed | Offline first run fails mid-pipeline instead of degrading; concurrent requests may double-load | Try-load at startup; lock initialisation | Potential |
| BUG-16 | SE-TGN negative sampling biased | Medium | `research_discovery/services/se_tgn.py` | 480 | When the random draw is invalid it falls back to the **first** valid concept | Profiling: fallback used 6,338 of 13,233 events | Training signal skewed toward one negative | Resample with bounded retries; uniform over valid set | Confirmed |
| BUG-17 | GIC turns string `research_questions` into characters; trusts LLM paper IDs | High | `research_discovery/services/llm_service.py` | 358, 360 | `list(str)`; IDs from LLM not validated against corpus | V8: `['W','h','a','t',…]`; `paper_999` accepted | Garbage UI or fabricated citations | Validate types; intersect IDs with the real corpus | Confirmed |
| BUG-18 | Best LLM result selected by summed CREF scores including defaults | Low | `research_discovery/services/analysis_pipeline.py` | 402 | Sums `novelty+impact`; defaults of 3 compete with real scores | Code read | A failed parse can win | Exclude incomplete evaluations | Potential |
| BUG-19 | `technical_view` reports `gnn_active` from the current server environment | Low | `research_discovery/api/views.py` | 469 | Uses `GNN_AVAILABLE` import flag, not the stored record | Code read | Old records display the wrong formula | Store the formula and flags in the record | Potential |
| BUG-20 | `assistant_reply` reports `llm_available` from configuration, not actual use | Medium | `research_discovery/api/views.py` | 514 | `LLMService().is_available` instead of the reply's source | Code read; `Assistant.jsx:76` uses global status | UI labels rule-based answers as "Gemini" after a silent LLM failure | Return `source: "llm" | "fallback"` per reply | Potential |
| BUG-21 | History record `created_at` regenerated at save; `personalized_candidates` duplicates `candidates` | Low | `research_discovery/services/history_service.py` | save path | | Stored JSON inspection | Feedback context IDs and timestamps mismatch; file 244 KB | Keep one timestamp; store a reference or diff | Confirmed |
| BUG-22 | Undecoded HTML entities in titles | Low | `research_discovery/services/pdf_processor.py` | title extraction | No `html.unescape` | E18: a title contains `&#x2013;` | Cosmetic | Unescape metadata titles | Confirmed |
| BUG-23 | Upload polling stops on a transient network error | Medium | `frontend/src/pages/Upload.jsx` | polling effect | Error handler clears job tracking; interval recreated every tick | Code read | User loses track of a running job | Retry with backoff; keep job ID in state or URL | Potential |
| BUG-24 | No React ErrorBoundary | High | `frontend/src/` (App and router) | — | None defined (grep: 0 matches) | grep | Any render error (e.g. malformed LLM data) blanks the whole app | Add route-level ErrorBoundary | Confirmed (absence) |
| BUG-25 | `useResource` caches errors, unbounded | Medium | `frontend/src/hooks/useResource` | — | Global Map without eviction; errors stored like data | Code read | Failed fetch never retried until reload; memory growth | Don't cache errors; LRU limit | Potential |
| BUG-26 | Assistant sends the greeting as history; localStorage chat unbounded | Low | `frontend/src/pages/analysis/Assistant.jsx` | — | | Code read | Token waste; storage quota | Exclude greeting; cap history | Potential |
| BUG-27 | Non-research documents accepted and processed | Medium | `research_discovery/api/state.py` / pipeline | 192 | Only magic bytes and extension checked | History: résumé, class list, interview guides processed | Garbage results; PII retention (SEC-03) | Heuristic research-paper check and warning | Confirmed |
| BUG-28 | Duplicate-content PDFs accepted | Medium | `research_discovery/api/state.py` | 200 | Duplicate check on filename only | E5: identical `bs3.pdf` and `bs4.pdf` both accepted | Inflated co-occurrence counts | Hash content | Confirmed |

---

## 9. Hallucinated, Fake or Inaccurate Data and Outputs

| Issue ID | Issue | Severity | File Path | Line | Root Cause | Evidence | Impact | Solution | Verification |
|---|---|---|---|---|---|---|---|---|---|
| HAL-01 | SE-TGN GRU memory and TimeEncode are never trained | Critical | `research_discovery/services/se_tgn.py` | 177, 436 | Memory updates run under `torch.no_grad()` and are `.detach()`ed, so no gradient reaches `gru.*` or `time_encoder.*`; only `link_predictor.*` learns | V1: parameter snapshot before and after `train_setgn` — all `gru.*` and `time_encoder.freq` unchanged; `link_predictor.*` changed | The "temporal graph network" is effectively a static MLP over random-initialised memory; README, About and Technical pages describe a working temporal model | Compute memory updates inside the graph (truncated BPTT per batch) or rename and describe honestly | Confirmed |
| HAL-02 | SE-TGN scores saturate to a constant | Critical | `research_discovery/services/se_tgn.py` / `graph_analyzer.py` | `graph_analyzer.py:207` | Over-fit link predictor on tiny data; no calibration; 50 % weight in `candidate_score` | E2E: 0.5846 for all top-20; latest history record 1.0 for every pair (std 3e-06, logit ≈ 85.5); others all 0.5 or 0.5193 | Half the score is a constant; displayed as "future link probability" | Calibrate or validate; drop the term when variance ≈ 0; report honestly | Confirmed |
| HAL-03 | GCN baseline uses random untrained weights but contributes 30 % | High | `research_discovery/services/gnn_model.py` | module | Model never trained | History and E2E: GCN 0.995–1.0 for all pairs | Score noise presented as a learned signal | Train it or remove it from the formula | Confirmed |
| HAL-04 | Fallback insight claims SE-TGN and temporal evidence regardless | Critical | `research_discovery/services/analysis_pipeline.py` | 659–717 (e.g. 691) | Static template text | E14: fallback contains "potentially emerging relationship … temporal co-occurrence patterns" and "identified through SE-TGN temporal graph analysis" with constant SE-TGN | Users read fabricated justification | Generate text from actual signals; omit absent components | Confirmed |
| HAL-05 | Assistant rule-based fallback asserts "high probability of emerging co-occurrence" | High | `research_discovery/services/research_assistant.py` | 192 | Hard-coded sentence | E17 | Fabricated confidence | Derive wording from scores; say when a signal is uninformative | Confirmed |
| HAL-06 | Assistant never returns "insufficient evidence"; any query containing "paper" returns the paper list | High | `research_discovery/services/research_assistant.py` | 195 | Keyword routing with no relevance check; UI claims otherwise (`Assistant.jsx:164`) | E18: "How many papers discuss quantum gravity?" → paper list | Off-topic questions get confident, irrelevant answers | Retrieval check on concepts and text; explicit "not found" path | Confirmed |
| HAL-07 | Assistant may print `None` for the SE-TGN score | Low | `research_discovery/services/research_assistant.py` | 190 | `.get('setgn_score','N/A')` returns `None` when key present with `None` | Code read | Cosmetic | Format missing values | Potential |
| HAL-08 | UI claims "SE-TGN temporal link prediction" and "CREF/GIC LLM evaluation" by default | High | `frontend/src/pages/analysis/Insights.jsx`; `AnalysisLayout.jsx`; `components/research/PipelineStrip.jsx` | 33; 89; 13 | Labels keyed off `llm_available` (key configured), not off what actually produced the result | History: 2 records with `llm_available=True` and `novelty=None` | UI says LLM evaluation was active when it silently failed | Store and display per-stage `used` flags | Confirmed |
| HAL-09 | Assistant badge shows "Gemini" based on global config | Medium | `frontend/src/pages/analysis/Assistant.jsx` | 76 | Uses `config.status.llm`; `m.llm` per message never shown | Code read | Rule-based answers shown as Gemini | Use per-reply source | Potential |
| HAL-10 | Predictions page shows "Predicted link horizon" and labels SE-TGN as temporal link prediction | Medium | `frontend/src/pages/analysis/Predictions.jsx` | 272 | `prediction_time` is computed but not used by the model | `se_tgn.py:493-536` | Implied temporal forecast that doesn't exist | Remove or implement | Confirmed (code) |
| HAL-11 | About and Technical pages describe a trained "Continuous GRU NodeMemory + TimeEncode" | Medium | `frontend/src/pages/About.jsx`; `Technical.jsx`; `README.md` | About 5 | Docs not aligned with HAL-01 | V1 | Over-claim to users | Correct text | Confirmed |
| HAL-12 | Cross-domain page formula implies a real gap score | Medium | `frontend/src/pages/analysis/CrossDomain.jsx` | 91 | Shows "0.20 × gap score" although always 0.5 (BUG-03) | History | Misleading | Fix BUG-03 or show the placeholder | Confirmed |
| HAL-13 | Research-gap explanation says "high semantic compatibility" at any score | Medium | `research_discovery/services/research_gap_detector.py` | 158 | Fixed adjective | Code read; stored gaps at ≈ 0.45 | Misleading | Grade adjectives by score | Confirmed (code) |
| HAL-14 | Evidence strength uniform (all HIGH or all MEDIUM) | Medium | `research_discovery/services/provenance.py` | 181 | Threshold on `candidate_score ≥ 0.70`, inflated by saturated SE-TGN/GCN | History; E16 all MEDIUM | Badge conveys nothing | Base on independent evidence (paper counts, excerpts) | Confirmed |
| HAL-15 | Upload shows "PDF metadata" year in a green success tone | Medium | `frontend/src/pages/Upload.jsx` | 18 | `creationDate` is a file timestamp, not the publication year | Code read | Wrong years look trustworthy | Warning tone and confirm prompt | Confirmed (code) |
| HAL-16 | Missing CREF fields silently become 3/5 | High | `research_discovery/services/llm_service.py` | 290 | Default value | V9 | Fabricated LLM ratings | See BUG-10 | Confirmed |
| HAL-17 | LLM-returned supporting paper IDs not validated | High | `research_discovery/services/llm_service.py` | 360 | See BUG-17 | V8 | Fabricated citations | Validate against corpus | Confirmed |
| HAL-18 | Evaluation has future-information leakage, and the "full" ablation is SE-TGN only | Medium | `research_discovery/services/evaluator.py` | 223 | Concept universe and embeddings built from all papers; variant naming | Code read | Metrics, when produced, overstate performance | Build train-only vocabulary and embeddings; rename variant | Potential |
| HAL-19 | Evaluator docstring contradicts code | Low | `research_discovery/services/evaluator.py` | 33, 48 | Says "<10 events"; code uses `_MIN_TEST_POSITIVES = 3`; "random unseen pairs" vs all non-test pairs | Code read | Misleading for maintainers | Update docstring | Confirmed |
| HAL-20 | Hits@k computed as a single binary per list | Low | `research_discovery/services/evaluator.py` | 148 | `1.0 if top_k.sum() > 0` | Code read | Not the standard per-query Hits@k | Document or compute per positive | Confirmed (code) |
| HAL-21 | Docs over-claim: "strict anti-hallucination guardrail", 130 tests, Streamlit tabs, unimplemented LLM concept refinement and per-paper embeddings | Low | `PROJECT_EXPLAINER.md`; `concept_extractor.py:20`; `embeddings.py:7`; `graph_builder.py` (frequency docstring) | — | Stale docs | Test run shows 155; code read | Reader misinformed | Update docs | Confirmed |
| HAL-22 | Trivial or junk "discoveries" surfaced as top recommendations | Critical | Pipeline (BUG-05/06/07) | — | Combination of extraction and scoring issues | History: "Why + What", "Hands-On + Oop", pairs with embedded newlines; E10 | The product's main output is not credible | Fix extraction and normalisation; filter near-duplicate pairs | Confirmed |

---

## 10. Security Vulnerabilities

| Issue ID | Issue | Severity | File Path | Line | Root Cause | Evidence | Impact | Solution | Verification |
|---|---|---|---|---|---|---|---|---|---|
| SEC-01 | No authentication or authorisation on any endpoint | Critical if exposed (Medium on localhost) | `research_discovery/main.py`, `api/routes/*` | — | Not implemented | Code read; E2E TestClient calls succeed with no credentials | Anyone reaching the port reads all history, writes feedback, starts jobs | Auth (session or token), per-user data scoping. The default bind to 127.0.0.1 is the only mitigation. | Confirmed |
| SEC-02 | No request-body, file-count or job-rate limits before work | High | `research_discovery/main.py`; `api/state.py` | — | Starlette parses multipart fully; full `process_pdf` at upload; unbounded job queue | Code read | Memory, disk and CPU DoS | Body-size limit at proxy and app; rate limiting; queue cap | Potential |
| SEC-03 | PII from uploaded documents retained indefinitely in history and served unauthenticated | High | `research_discovery/services/history_service.py`; `provenance.py` | `history_service.py:9` | Excerpts and concepts stored; no retention or deletion route; docs say text is "NEVER stored" | Local history contains a résumé and a student class list (contents not reproduced here) | Privacy exposure; contradicts docs | Retention policy, delete endpoint, consent notice, redact excerpts | Confirmed |
| SEC-04 | Untrusted PDFs parsed with no page or time limit | Medium | `research_discovery/services/pdf_processor.py` | — | Full-document extraction in-process | Code read | Decompression-bomb or very large PDFs stall the single worker | Page cap, timeout, subprocess isolation | Potential |
| SEC-05 | Prompt injection via PDF text | Medium | `research_discovery/services/llm_service.py`; `research_assistant.py` | — | Paper text and excerpts concatenated into prompts; system prompt merged into user prompt | Code read | Manipulated scores or explanations | Use the system-instruction field; delimit and escape untrusted text; validate outputs | Potential |
| SEC-06 | Feedback poisoning | Medium | `research_discovery/services/user_feedback.py` | — | Global file, no identity, unlimited clicks | Code read | Rankings for all users manipulable | See BUG-12 | Potential |
| SEC-07 | Copyrighted publisher PDF committed to the repo | Medium (legal) | `Documents/` | — | | File inspection | Redistribution risk if the repo is public | Remove from tree and history (with owner approval); link instead | Confirmed |
| SEC-08 | Runtime data file tracked in git | Low | `research_discovery/data/user_feedback.json`, `.gitignore` | — | Not ignored | `git ls-files` | User preferences committed; test pollution shows in diffs | Ignore it and ship an empty template | Confirmed |
| SEC-09 | No LLM request timeout | Medium | `research_discovery/services/llm_service.py` | 211 | `generate_content` called without timeout | Code read | Hung jobs block the single worker | Client timeout and total budget | Potential |
| SEC-10 | Generic 500 handler | Low | `research_discovery/main.py` | — | | Code read | Fine (no stack traces leaked); errors only logged | Keep; add request IDs | Confirmed (code) |
| — | Positive findings | — | — | — | — | No secrets in git history (0 key-pattern hits across 17 commits; `.env` never committed); `npm audit` 0 vulnerabilities; filename path traversal sanitised (E1); Markdown renderer safe (`skipHtml`, images dropped, `noopener`); CORS restricted to localhost by default | — | — | Confirmed |

The Python dependency vulnerability scan (`pip-audit`) was **Not Tested**: the tool is not installed, and installing it was not permitted.

---

## 11. Performance Issues

| Issue ID | Issue | Severity | File Path | Line | Root Cause | Evidence | Impact | Solution | Verification |
|---|---|---|---|---|---|---|---|---|---|
| PERF-01 | SE-TGN retrained from scratch on every analysis | High | `research_discovery/services/se_tgn.py` | `train_setgn` | No persisted model; per-event Python loop | Profile: `train_setgn` 63.6 s of 103 s for 5 papers | Slow analyses; scales with event count (4,842 events for 5 papers) | Batch events, cap epochs or events, early stopping; or persist a pretrained model | Confirmed |
| PERF-02 | Cold embedding model load ≈ 29 s on the first job | Medium | `research_discovery/services/embeddings.py` | 47–58 | Lazy load inside the job | Profile step 3 | First-run latency | Warm up at startup | Confirmed |
| PERF-03 | Single worker thread for all jobs | Medium | `research_discovery/api/state.py` | `JobManager` | Design | Code read | Jobs queue serially; one hung LLM call blocks everyone | Worker pool or task queue | Potential |
| PERF-04 | Upload performs a full `process_pdf` preview | Medium | `research_discovery/api/state.py` | `add_file` / `_preview_pdf` | Full extraction to read title and year | E5: 2.5 s for 5 files | Work duplicated in the pipeline | Use `peek_pdf_year` / first pages only | Confirmed |
| PERF-05 | `_jobs` and `ResultStore._unsaved` never pruned; sweep only on new session | Medium | `research_discovery/api/state.py` | 140, 286 | No eviction | Code read | Memory growth in long-running servers | TTL eviction on a timer | Potential |
| PERF-06 | History list parses every file twice per request | Medium | `research_discovery/services/history_service.py` | 117 | `get_history_stats` calls `list_analyses` again | Code read; files ≈ 244 KB each | O(n) disk and JSON per page load | Index file or cached metadata | Potential |
| PERF-07 | Graph view rebuilds NetworkX graph per request | Low | `research_discovery/api/views.py` | 366 | No caching | E19: 0.04 s for 5 papers | Fine now; grows with corpus | Cache per record | Confirmed |
| PERF-08 | `_prefer_long_phrases` is O(n²) | Low | `research_discovery/services/concept_extractor.py` | 213 | Pairwise substring check | Code read; extraction 1.6 s | Grows quadratically | Trie or sorted check | Potential |
| PERF-09 | Large payloads | Low | `/results`; history files | — | Duplicate candidate lists; excerpts | E21–22: 169 KB response, 244 KB file | Bandwidth and disk | Trim duplicates | Confirmed |
| PERF-10 | Frontend bundle chunks 170–370 kB | Low | `frontend/` build | — | recharts, force-graph, markdown | Build output: `ChartFrame` 369.67 kB, `index` 358.31 kB | Slower first load | Further code-splitting | Confirmed |
| PERF-11 | Upload polling interval recreated every second | Low | `frontend/src/pages/Upload.jsx` | — | Effect dependencies | Code read | Minor churn | Stable interval or ref | Potential |

Load testing was **Not Tested**.

---

## 12. Code Quality and Architectural Problems

| Issue ID | Issue | Severity | File Path | Line | Root Cause | Evidence | Impact | Solution | Verification |
|---|---|---|---|---|---|---|---|---|---|
| CQ-01 | No linter or type checker configured | Medium | repo root, `frontend/` | — | Not set up | No ESLint, ruff or mypy config; unused imports listed in §7 | Dead code and bugs slip through | Add ruff + mypy (backend) and ESLint (frontend) | Confirmed |
| CQ-02 | Scoring formulas duplicated as hard-coded strings | Medium | `research_discovery/api/views.py`; `graph_analyzer.py` | 471–475 | Text not derived from code | Code read | Docs and UI drift from the real computation | Single source of truth for weights | Confirmed |
| CQ-03 | Pipeline is one ≈ 720-line orchestrator with order-dependent mutation of candidate dicts | Medium | `research_discovery/services/analysis_pipeline.py` | — | Dict mutation across stages | BUG-03 is a direct consequence | Fragile ordering | Typed stage outputs (dataclasses or Pydantic) | Confirmed |
| CQ-04 | Constants duplicated across backend and frontend (greeting, disclaimer) | Low | `api/views.py`; `Assistant.jsx` | — | | Code read | Drift | Use the config endpoint | Confirmed |
| CQ-05 | Dependencies unpinned; torch missing from requirements; no lock file | Medium | `requirements.txt` | — | | File read | Non-reproducible installs; SE-TGN silently disabled on fresh install | Pin and lock; declare torch | Confirmed |
| CQ-06 | Default Gemini model names unverified and inconsistent with `.env.example` | Medium | `research_discovery/services/llm_service.py`; `.env.example` | 58 | `gemini-3.8-flash` default vs `gemini-1.5-flash` example | File read | Possible silent fallback to template | Verify and align | Not Tested (would require a live call) |
| CQ-07 | `load_dotenv()` at import time | Low | `research_discovery/services/llm_service.py` | 40 | Side effect on import | Code read | Tests and env leak between modules | Load in the app factory | Potential |
| CQ-08 | Greedy JSON extraction regex | Low | `research_discovery/utils/json_utils.py` | — | `\{.*\}` greedy | Code read | Fails on multi-object replies | Use a JSON-mode response or a balanced parser | Potential |
| CQ-09 | `frequency` node attribute equals `paper_count` | Low | `research_discovery/services/graph_builder.py` | — | Docstring says otherwise | Graph inspection; UI shows both | Redundant stat | Compute true term frequency or drop | Confirmed |
| CQ-10 | Hand-assigned domain distance matrix with default 0.9 | Medium | `research_discovery/services/domain_analyzer.py` | — | Manual constants; docstring lists 11 domains, code has 10 | Code read | Arbitrary synergy | Derive from embeddings or document as heuristic | Confirmed |
| CQ-11 | Stale V1 artefacts | Low | docs, venv, `frontend/.gitignore` | — | | §7 | Confusion | Clean up | Confirmed |

---

## 13. Testing and Verification Results

### 13.1 Executed

| Check | Command (summary) | Result |
|---|---|---|
| Backend tests | `pytest` in `.venv` | **155 passed**, 49 warnings, 91.8 s. Warnings: Starlette httpx deprecation, `torch.jit.script` deprecation, torch_geometric `typing._eval_type`. |
| Frontend tests | `vitest run` | **6 files, 18 tests passed** |
| Frontend build | `vite build --outDir <scratch>` | **Succeeded** (≈ 3 s). Built to a temp directory; no `frontend/dist` created. |
| npm audit | prod + full | **0 vulnerabilities** |
| Git history secret scan | regex for Google API keys across 17 commits; check for `.env` / history JSON ever committed | **0 hits**; never committed |
| End-to-end API run | FastAPI TestClient, 5 sample PDFs, isolated history and feedback paths, Gemini key blanked, HF offline | Completed in 85.4 s. Results in §6 and §8–§11 (E1–E22). Project data folders verified unchanged (checksums) afterwards. |
| Logic probes V1–V10 | Targeted scripts in the scratchpad | See BUG-02/04/05/06/09/10/17, HAL-01/02 |
| Profiling | cProfile over the pipeline | Embeddings ≈ 29 s (cold), SE-TGN 63.6 s, PDF 1.9 s, concepts 1.6 s |
| Stored data analysis | Parsed all 20 `data/history/*.json` | See HAL-02/03/08/14/22, BUG-01/03 |

### 13.2 Test-suite defects

| Issue ID | Issue | Severity | File Path | Line | Root Cause | Evidence | Impact | Solution | Verification |
|---|---|---|---|---|---|---|---|---|---|
| TEST-01 | Test writes to the real, git-tracked feedback file | Critical | `tests/test_user_feedback.py` | 22 | `clear_user_profile()` called without patching `_FEEDBACK_FILE` | During this audit `git status` showed `M research_discovery/data/user_feedback.json` after pytest; restored with `git checkout` | Running tests can destroy real user feedback | Patch the path with `tmp_path` fixture for all feedback tests | Confirmed |
| TEST-02 | Test asserts the year-source bug | High | `tests/test_api.py` | ≈ 373 | Asserts `{p["year_source"]} == {"manual"}` | Test read and passes | Bug locked in | Assert detected sources survive | Confirmed |
| TEST-03 | No tests for SE-TGN gradient flow, score variance, domain centroids, cross-domain ordering, supporting papers, LLM type coercion, `_is_candidate` acronyms, per-paper concept coverage | High | `tests/` | — | Coverage gaps | grep across tests | All Critical/High findings above pass CI | Add regression tests per finding | Confirmed |
| TEST-04 | 8 analysis pages lack frontend tests (Insights, Evidence, Graph, Evaluation, CrossDomain, Gaps, History, Dashboard) | Medium | `frontend/src` | — | | File list | UI regressions undetected | Add render tests with fixture records | Confirmed |
| TEST-05 | Deprecation warnings (Starlette httpx, `torch.jit.script`) | Low | tests and dependencies | — | Upstream deprecations | pytest output | Future breakage | Track upgrades | Confirmed |

### 13.3 Not Tested (explicit)

- Live Gemini calls, CREF/GIC output quality, and whether the configured model names exist.
- Manual browser testing of the UI (layout, dark mode, graph interaction, accessibility).
- `scripts/dev.mjs` child-process shutdown on Windows.
- Production deployment, reverse-proxy configuration, HTTPS.
- Accuracy of detected publication years against ground truth.
- Load, concurrency and soak testing.
- Python dependency CVE scan (`pip-audit` not installed).
- Behaviour with the HuggingFace model absent and no network (only run with the cached model).

---

## 14. Recommended Solutions (by theme)

1. **Make the science honest first.**
   - Fix SE-TGN training (gradient through memory, or redesign).
   - Detect degenerate score variance and exclude that component from the formula.
   - Train or remove the GCN.
   - Until then, remove SE-TGN, GCN, "emerging" and "high probability" claims from templates, assistant text, UI labels and docs.
2. **Fix concept quality.**
   - Correct `_is_candidate`.
   - Add lemmatisation and plural folding, strip leading function words, and merge near-duplicates by embedding similarity.
   - Use per-paper quotas instead of a global top-80.
   - Reject candidate pairs whose strings overlap heavily.
3. **Fix the data-flow ordering.**
   - Run cross-domain extraction after enrichment.
   - Fix the domain centroid key case and use word-boundary keyword matching.
4. **Record provenance of every stage.**
   - Store per-stage `used: true/false` and `source` (LLM vs fallback).
   - Drive the UI labels from these flags (Insights, PipelineStrip, Assistant badge, Technical formula).
5. **Harden LLM parsing.**
   - Coerce types, treat missing fields as failure (not 3), and validate paper IDs against the corpus.
   - Add timeouts and use the system-instruction field.
6. **Protect data.**
   - Add authentication and per-user scoping.
   - Make feedback writes atomic and stop overwriting on a decode error.
   - Untrack `user_feedback.json`.
   - Add retention and delete for history, and stop storing excerpts or make them opt-in.
   - Remove the copyrighted PDF (with owner approval).
7. **Fix BUG-01** (send overrides only for edited years) and update `test_api.py`.
8. **Fix the tests.** Isolate the feedback file, and add regression tests for every Confirmed finding.
9. **Operational limits.** Add body-size, page-count and job-queue limits, a PDF parse timeout, model warm-up, and eviction for in-memory stores.
10. **Frontend.** Add an ErrorBoundary, stop caching errors, add polling retry, use per-reply LLM source, and make feedback toggles idempotent.
11. **Tooling.** Add ruff, mypy and ESLint, pin dependencies, declare torch, and remove dead code (§7).

---

## 15. Prioritised Improvement Roadmap

| Phase | Items | Rationale |
|---|---|---|
| **P0 — Immediately (before any further development or demo)** | TEST-01, BUG-11 (stop data loss); HAL-04/05/06/08/11 (remove false claims); HAL-01/02/03 (fix or disable SE-TGN and GCN in scoring); BUG-05/06/07, HAL-22 (concept quality); SEC-01/03 if the app is reachable by anyone else | Output credibility and data integrity |
| **P1 — Next** | BUG-01 + TEST-02; BUG-02/03/04 (domains and cross-domain); BUG-10/17, HAL-16/17 (LLM parsing); SEC-02/04/05/09 (limits, timeouts); BUG-24 (ErrorBoundary); TEST-03 regression tests; CQ-05 (pin deps, torch) | Correctness of secondary features; robustness |
| **P2 — Then** | Evaluation leakage and minimum-year handling (HAL-18); PERF-01/02/03/05/06; BUG-09/12/15/20/23/25/28; SEC-06/07/08; CQ-01/02/03 | Scalability and maintainability |
| **P3 — Later** | All Low items: UNUSED-*, BUG-08/13/14/18/19/21/22/26, PERF-07–11, CQ-04/07–11, TEST-04/05, doc refresh | Hygiene |

---

## 16. Production Readiness Assessment

| Dimension | Rating | Notes |
|---|---|---|
| Builds and tests | Good | 155 + 18 tests pass; build OK; 0 npm vulnerabilities |
| Functional plumbing (upload → results) | Good | E2E verified |
| Output correctness and scientific validity | **Poor** | Constant SE-TGN, random GCN, trivial discoveries, broken domains, evaluation never runs |
| Truthfulness of UI and docs | **Poor** | Multiple unsupported claims (§9) |
| Security | **Poor** if exposed; acceptable on localhost | No auth, no limits, PII retention |
| Data integrity | **Poor** | Tests overwrite tracked data; non-atomic feedback |
| Performance | Fair | ≈ 85–100 s per 5-paper job; single worker |
| Maintainability | Fair | Clear module split; no lint or types; dead code; order-dependent pipeline |
| Observability / operations | Fair–Poor | Logging only; no metrics, no persistence of jobs, no limits |

**Overall: NOT production-ready.** It is suitable as a local single-user research prototype or demo, *provided* the output is presented as exploratory and the misleading claims are removed.

---

## 17. Final Conclusion

PaperGraph's software foundation is sound. The FastAPI and React architecture is clean, the job flow works end to end, the tests and build pass, and no secrets or dependency vulnerabilities were found.

The product's central promise is temporal-graph-based discovery of new research directions, and the current code does not deliver it. The temporal model's memory never learns and its scores are constant. The GCN is random. The concept pipeline produces near-duplicate "discoveries". Domain and cross-domain signals rest on a broken centroid lookup and placeholder values. The evaluation that would expose these problems has never run on real data. On top of this, the fallback text, assistant and UI present these outputs with confident, specific justifications they do not have.

**Must fix immediately:**
- Isolate the test that writes real feedback data, and make feedback writes safe.
- Remove or correct every claim that SE-TGN, GCN, the LLM or "temporal emergence" contributed when it did not.
- Fix SE-TGN training or drop it from scoring.
- Fix concept extraction and normalisation.
- If the app will be reachable by anyone other than the developer, add authentication and stop retaining PII.

**Can wait:** performance tuning, evaluation redesign, dead-code removal, dependency pinning, frontend test coverage and documentation refresh (P1–P3 in §15).

---

*Audit side effect disclosed:* running the backend test suite modified the tracked file `research_discovery/data/user_feedback.json` (TEST-01). It was restored with `git checkout -- research_discovery/data/user_feedback.json`, and `git status` was clean afterwards. All temporary scripts and outputs were kept in the session scratchpad outside the repository.
