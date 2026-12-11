# PaperGraph V2 — Bug Fixing and Scientific Accuracy Report

**Branch:** `v2-fixes` (working tree only; nothing committed, pushed, merged or deployed)
**Date:** 2026-12-11
**Baseline:** HEAD `95058bc` and the audit `COMPLETE_PROJECT_AUDIT.md`
**Environment:** Windows 11, Python 3.13 (`.venv`), Node with Vite 8, React 19, Vitest

> **Path note.** The audit refers to `data/history` and `tests/`. The real locations are `research_discovery/data/history` and `research_discovery/tests`.

---

## 1. Original problems

The audit found 107 issues: 28 bugs, 22 hallucination and misleading-claim issues, 10 security, 11 performance, 11 code-quality, 5 test-suite and 20 unused-code findings. The most serious:

* **SE-TGN never learned (HAL-01, HAL-02).** The GRU memory and time encoder received no gradients, so scores saturated to near-constant values. Yet the UI presented them as "temporal link prediction".
* **The GCN used random, untrained weights (HAL-03)** but contributed 30 % of the candidate score.
* **Fabricated or default values were presented as findings:**
  * gap score 0.5 placeholders (BUG-03);
  * missing CREF fields set to 3/5 (HAL-16);
  * fallback insights claiming SE-TGN evidence (HAL-04);
  * "high probability of emerging co-occurrence" (HAL-05).
* **Evaluation leaked future information (HAL-18).** The "full" ablation was actually SE-TGN only, and Hits@K was computed incorrectly (HAL-20).
* **Data integrity:**
  * a test wrote to the real feedback file (TEST-01);
  * the feedback store could be wiped (BUG-11);
  * every year was labelled "manual" (BUG-01).
* **Junk discoveries (HAL-22):** trivial and synonym pairs, and heading words, appeared as top recommendations.
* **No authentication, limits, timeouts or retention controls** (SEC-01 to SEC-04, SEC-09).

## 2. Root causes

| Area | Root cause |
|---|---|
| SE-TGN | Memory updates were detached before the loss, so the GRU and time encoder never received gradients. No validation split, no early stopping, no seed. Negatives were sampled with a bias. |
| GCN | Built and scored without any training step. |
| Scoring | Formulas were hard-coded in several places (pipeline, views, UI strings). No record of which signals were actually used. |
| Concepts | No singularisation or morphological normalisation. An inverted acronym filter. `.title()` broke acronyms. The top-N cut depended on paper upload order. All-caps heading words were treated as acronyms. |
| Domains / gaps | Centroids were never computed. Keywords matched as substrings. Missing components were filled with 0.5. |
| LLM | String or missing scores were coerced to defaults. LLM-returned paper ids were trusted. No timeout. The same query was sent twice. |
| Evaluation | Vocabulary and graph were built from all years, including test. The positive definition included pairs already seen. |
| Data / API | No process lock or corruption handling on the feedback store. Prefix-glob history lookup. No size, rate or token controls. The year source was overwritten on save. |
| Frontend | No ErrorBoundary. Errors were cached forever. The polling interval was recreated every second and stopped on the first error. Badges were derived from configuration rather than from what actually ran. |

## 3. Solutions (by phase)

**Phase 1 — Data integrity and tests**
* A session fixture (`tests/conftest.py`) checksums `research_discovery/data` and fails the run if any test changes it.
* All feedback and history tests use temporary directories.
* The feedback store is lock-protected, written atomically, and isolated per analysis and per pair.
* A corrupt store is backed up (`user_feedback.corrupt-*.json`) and never overwritten; the API returns 503.
* Re-clicking a rating is idempotent; a second click undoes it (`/feedback/remove`).

**Phase 2 — SE-TGN (`services/se_tgn.py`)**
* Gradients now flow through memory (truncated BPTT; memory is detached only between batches).
* Training is seeded (42), negatives are sampled uniformly, and early stopping runs on a validation split.
* **Validation gate.** Train on every year except the last, then validate on pairs that are new in the last year. The model is used only if all three hold:
  * AUC ≥ 0.60;
  * it beats the common-neighbour and semantic-similarity baselines;
  * score std ≥ 1e-3.
* Otherwise it is excluded from ranking, and the reason is stored and shown.
* No random variation is added to any score.
* `score_setgn_for_evaluation` trains on the evaluation's training period only.

**Phase 3 — GCN and a single scoring source**
* The GCN is now a trained graph autoencoder with a 15 % held-out-edge gate (AUC ≥ 0.60, must beat the same baselines).
* `services/scoring.py` is the only place the candidate score is computed:
  * base weights: graph 0.40, semantic 0.30, SE-TGN 0.30, GCN 0.20;
  * weights are renormalised over the *active* signals;
  * a signal with constant scores is dropped.
* The result stores `scoring` (formula, weights used, `score_type: "uncalibrated_ranking_score"`).
* Views and UI read the stored scoring. Legacy records are described with `legacy_scoring_from_record`.
* Scores are never called probabilities.

**Phase 4 — Concepts (`utils/text_utils.py`, `services/concept_extractor.py`, `services/graph_analyzer.py`)**
* Normalisation:
  * singularisation and the synonym/acronym map (duplicate key removed);
  * acronym-safe title-casing;
  * all-caps words that look like ordinary words ("REASONING") are de-capitalised and no longer accepted as acronyms;
  * hyphen fragments ("To-End") are rejected.
* Concept selection takes turns across papers, so upload order no longer matters.
* Trivial pairs are excluded and counted: synonyms, containment, morphological variants (*Agent/Agentic*, *GPT/InstructGPT*, *Engine/Engineering*) and long shared stems (*SelfCheckGPT/SelfCheckNLI*).
* Pairs that co-occur in ≥ 3 papers are also excluded and counted.

**Phase 5 — Domains and gaps**
* Domain centroids are computed once per run.
* Keywords are matched as token sequences, not substrings.
* Concepts are classified **Uncertain** unless one of these holds:
  * a keyword match without a tie;
  * centroid similarity ≥ 0.35 with a margin ≥ 0.03 over the runner-up.
* Uncertain concepts never form cross-domain pairs.
* Gap and cross-domain scores use only computable components, with weights renormalised over them. No 0.5 placeholders remain; missing components are reported as "not computed".
* Cross-domain discovery runs after gaps and provenance, so it uses real gap scores and supporting papers.
* Gaps are labelled `scope: "corpus"`.

**Phase 6 — Hallucination grounding**
* The fallback insight (`source: "template"`) makes no SE-TGN or "emerging" claims, has `hypothesis: None`, and lists only the signals used.
* Evidence strength uses corpus evidence only. Excerpts are verbatim, and each is flagged `excerpt_verified`.
* The assistant retrieves the corpus first. Off-corpus questions return the fixed insufficient-evidence sentence **without** an LLM call.
* Corpus text is sent to Gemini as untrusted data, separate from the system instructions.
* Every reply is labelled `gemini`, `rule_based` or `insufficient_evidence`.

**Phase 7 — Gemini**
* CREF and GIC outputs are validated:
  * string scores are parsed;
  * missing fields make the result invalid (no defaults);
  * paper ids not in the corpus are removed and reported;
  * `research_questions` given as a string is handled.
* JSON extraction is balanced, not greedy.
* Timeout uses `http_options.timeout` (milliseconds); the number of attempts is bounded; fallback models are supported.
* All Gemini tests use a fake client. **No external or paid calls were made.**
* Default model ids were checked against Google's published model list:
  * default `gemini-3.8-flash`;
  * `gemini-2.5-flash` is deprecated (shutdown Dec 1, 2026);
  * `gemini-3.8-flash-lite` does not exist.
* `.env.example` documents every setting, using placeholders only.

**Phase 8 — Evaluation (`services/evaluator.py`, `analysis_pipeline._run_evaluation`)**
* Requires ≥ 4 publication years; otherwise evaluation is skipped with a reason and no metrics.
* Chronological split by year.
* Vocabulary comes from **training-period concepts only**. The universe is vocabulary pairs not seen in train or validation; positives are pairs that are new in the test period.
* Diagnostics are stored: vocabulary size, pairs excluded as already seen, test pairs with unseen concepts, SE-TGN early-stopping info.
* Hits@K is OGB-style, or `None` when there are fewer than K negatives. Ranking uses a stable sort. Constant scores are flagged.
* Baselines: Random, Common Neighbours, Static Graph, Semantic, Independent GCN (only if validated), SE-TGN, and **PaperGraph Ranking** (the stored scoring weights applied to evaluation signals).
* Ablations: `se_tgn_only`, `graph_only`, `semantic_only` (the misleading `full` name is retired).
* The requirements were not lowered.

**Phase 9 — Remaining bugs**
* **Year detection:**
  * year source and confidence are kept: `citation_header` / `arxiv_id` = high, `pdf_creation_date` / `text_regex` = low, `estimated` = none;
  * the PDF creation date is labelled as such and never treated as the publication date; `modDate` is ignored;
  * an edited year is recorded as `manual`, and a confirmed detected year keeps its source.
* **PDF validation:**
  * the `%PDF` header is checked; files open from memory; encrypted and broken PDFs are rejected;
  * duplicates are detected by SHA-256 content hash;
  * a single inspection pass runs at upload;
  * non-research documents get a warning badge, based on research cues.
* `html.unescape` is applied to titles.
* History ids are exact (no prefix glob).
* The embedding model loads in a thread-safe way.
* `created_at` is preserved and `saved_at` is added. Personalised candidates are no longer duplicated into history.

**Phase 10 — Security (`main.py`, `api/`)**
* **Requests:**
  * an optional bearer token (`PAPERGRAPH_API_TOKEN`, compared with `hmac.compare_digest`; `/api/health` stays open);
  * a sanitised `X-Request-ID` header;
  * a Content-Length limit (413) and a per-client write rate limit (429);
  * a queued-job limit (429).
* **PDFs:** page and time budgets, with truncation reported.
* **Data:**
  * `DELETE /history/{id}`;
  * opt-in retention purge;
  * `PAPERGRAPH_STORE_EXCERPTS=0` to omit excerpts.
* **Errors:** 500 responses include an error id.
* **Deployment:** the docs say to bind to localhost unless a token is set.

**Phase 11 — Performance:** see section 7.
* The embedding model is warmed up in a background thread at startup.
* The graph view uses an LRU cache.
* The history list parses each file once.
* Jobs and results are pruned.
* Upload runs one inspection pass.

**Phase 12 — Frontend (design preserved)**
* **Reliability:**
  * an ErrorBoundary per route;
  * `useResource` no longer caches errors and is bounded (LRU of 60);
  * stable polling that tolerates 10 failures and offers retry;
  * the assistant greeting is never sent, stored chat is capped at 50 messages, and 8 messages of history are sent.
* **Status:**
  * the pipeline strip shows the real `stage_status`;
  * the LLM badge is based on `llm_used`;
  * per-reply source badges in the assistant.
* **Formulas and labels:**
  * formulas come from the backend;
  * "SE-TGN (not used)" labels; the horizon is shown only if SE-TGN is active;
  * gap details are shown only if detected; year-source labels;
  * delete and feedback-undo controls.
* **Tests:** new tests for Insights, Evidence, Graph, Evaluation, CrossDomain, Gaps, History and Dashboard (`Pages.test.jsx`).

**Phase 13 — Docs**
* `README.md`, `research_discovery/README.md`, `PROJECT_EXPLAINER.md`, `INTERVIEW.md` and `IMPLEMENTATION.md` were updated: validation gates, scoring, evaluation protocol, security variables and real test counts.
* Streamlit references and over-claims were removed. The docs state that hallucinations are reduced, not eliminated.

## 4. Files modified

69 tracked files modified (+5,698 / −3,208 lines) and 7 new files. Nothing was deleted.

* **Backend services:**
  * `analysis_pipeline.py` (rewritten)
  * `se_tgn.py`, `gnn_model.py`, `scoring.py` (new), `graph_analyzer.py`
  * `concept_extractor.py`, `graph_builder.py`, `embeddings.py`
  * `domain_analyzer.py`, `research_gap_detector.py`, `provenance.py`
  * `llm_service.py`, `research_assistant.py`, `evaluator.py`
  * `pdf_processor.py`, `history_service.py`, `user_feedback.py`
* **Backend utils:** `utils/text_utils.py`, `utils/json_utils.py`
* **API:** `main.py`, `api/config.py`, `api/state.py`, `api/views.py`, `api/schemas/__init__.py`, `api/routes/analysis.py`, `api/routes/history.py`
* **Backend tests:**
  * new: `conftest.py`, `test_llm_service.py`, `test_gnn_model.py`
  * modified: `test_analysis_pipeline.py`, `test_api.py`, `test_concept_extractor.py`, `test_domain_analyzer.py`, `test_evaluator.py`, `test_graph_builder.py`, `test_pdf_processor.py`, `test_provenance.py`, `test_research_assistant.py`, `test_research_gap_detector.py`, `test_se_tgn.py`, `test_user_feedback.py`
* **Frontend:**
  * components: `ErrorBoundary.jsx` (new), `EvidencePanel`, `EvidenceStrength`, `FeedbackButtons`, `HistoryList`, `PipelineStrip`
  * hooks and services: `useResource.js`, `services/api.js`
  * layout and top-level pages: `AppLayout`, `About`, `Dashboard`, `History`, `Upload`
  * analysis pages: `AnalysisLayout`, `Assistant`, `CrossDomain`, `Evaluation`, `Insights`, `Papers`, `Predictions`, `ResearchGaps`, `Technical`
  * tests: `Pages.test.jsx` (new), plus Upload, Assistant, Predictions and useResource tests
* **Config and docs:** `.gitignore`, `research_discovery/.env.example`, `README.md`, `research_discovery/{README,PROJECT_EXPLAINER,INTERVIEW,IMPLEMENTATION}.md`

`research_discovery/data/**` and `.env` were **not modified**. All 22 baseline checksums match (`user_feedback.json`, the 20 history files and `.env`, which was checksummed but never read or printed).

## 5. Issue-by-issue status

Status legend:
* **Fixed and verified:** fixed, with an automated test or a measured E2E result as evidence.
* **Fixed, not fully verified:** fixed, but the evidence is code-level only, or no adversarial or browser check was done.
* **Mitigated:** the risk is reduced but not removed.
* **Requires approval:** needs an action you have not yet approved.

No manual browser session was run; the frontend evidence is Vitest plus a successful production build.

### Bugs
| ID | Issue | Status | Evidence |
|---|---|---|---|
| BUG-01 | year_source always "manual" | Fixed and verified | `test_api` (edited→manual, confirmed→citation_header); E2E years all `citation_header` |
| BUG-02 | Empty domain centroids | Fixed and verified | domain tests; E2E 37 concepts classified by embedding |
| BUG-03 | Placeholder gap 0.5 / empty papers | Fixed and verified | gap and cross-domain tests; gap `None` + "not computed" |
| BUG-04 | Keyword substring matching | Fixed and verified | token-sequence matching; domain tests |
| BUG-05 | Inverted acronym filter | Fixed and verified | concept tests incl. new heading-caps tests |
| BUG-06 | top_n biased by paper order | Fixed and verified | round-robin selection; E2E every paper keeps 21–37 concepts |
| BUG-07 | No plural/stem normalisation; dup key | Fixed and verified | `singularize`, morphological-variant rule, tests (heuristic, see §10) |
| BUG-08 | `.title()` mangles acronyms | Fixed and verified | normalisation tests (BERT, SE-TGN, GraphRAG) |
| BUG-09 | Prefix-glob history lookup | Fixed and verified | E2E prefix id → 404; API test |
| BUG-10 | CREF string/missing scores | Fixed and verified | `test_llm_service` |
| BUG-11 | Feedback store can wipe contexts | Fixed and verified | corrupt store → 503, file not overwritten (API test) |
| BUG-12 | Feedback global, not idempotent | Fixed and verified | feedback tests; undo test; frontend Predictions tests |
| BUG-13 | Query duplicated in prompt | Fixed and verified | API test asserts the question is sent once |
| BUG-14 | Upload check-then-act race | Fixed, not fully verified | checks + write under one lock; no concurrent stress test |
| BUG-15 | Embedding availability / thread safety | Fixed, not fully verified | locked lazy load; no concurrency test |
| BUG-16 | Biased SE-TGN negatives | Fixed, not fully verified | uniform sampler; no statistical test of the distribution |
| BUG-17 | GIC string questions; trusts LLM ids | Fixed and verified | `test_llm_service` (hallucinated ids removed) |
| BUG-18 | Best LLM result uses default scores | Fixed, not fully verified | invalid CREF has no defaults; selection = CREF sum + candidate score; no dedicated test |
| BUG-19 | `gnn_active` from current env | Fixed and verified | technical view uses stored scoring (API test) |
| BUG-20 | `llm_available` from config | Fixed and verified | `llm_used` / `source` in API tests |
| BUG-21 | `created_at` regenerated; duplicated candidates | Fixed, not fully verified | code review; no dedicated test |
| BUG-22 | HTML entities in titles | Fixed, not fully verified | `html.unescape`; no dedicated test |
| BUG-23 | Polling stops on transient error | Fixed and verified | `Upload.test.jsx` |
| BUG-24 | No ErrorBoundary | Fixed, not fully verified | wired in `AppLayout`; no dedicated test |
| BUG-25 | `useResource` caches errors, unbounded | Fixed and verified | `useResource.test.jsx` |
| BUG-26 | Greeting sent; chat unbounded | Fixed and verified | `Assistant.test.jsx` |
| BUG-27 | Non-research documents processed | Mitigated | warning + badge (heuristic); documents are not rejected |
| BUG-28 | Duplicate-content PDFs | Fixed and verified | API test; E2E bs4 rejected as a duplicate of bs3 |

### Hallucination and misleading claims
| ID | Issue | Status | Evidence |
|---|---|---|---|
| HAL-01 | SE-TGN memory never trained | Fixed and verified | gradient-flow tests in `test_se_tgn.py` |
| HAL-02 | SE-TGN scores saturate | Fixed and verified | std gate; E2E std 0.011 (still not validated, so not used) |
| HAL-03 | Untrained GCN contributes 30 % | Fixed and verified | `test_gnn_model.py`; E2E GCN failed its gate, so not used |
| HAL-04 | Fallback claims SE-TGN evidence | Fixed and verified | pipeline test (no SE-TGN/"emerging" claims, hypothesis None) |
| HAL-05 | "high probability" in assistant | Fixed and verified | `test_research_assistant` |
| HAL-06 | Assistant never says insufficient evidence | Fixed and verified | API test; E2E off-corpus question refused, no LLM call |
| HAL-07 | Assistant prints `None` SE-TGN | Fixed and verified | E2E: "SE-TGN: not used in this ranking" |
| HAL-08 | UI claims SE-TGN/CREF by default | Fixed and verified | `analysis_mode` + `llm_used` badges; Pages and Dashboard tests |
| HAL-09 | Assistant "Gemini" badge from config | Fixed and verified | `Assistant.test.jsx` source badges |
| HAL-10 | "Predicted link horizon" always shown | Fixed and verified | `Predictions.test.jsx` |
| HAL-11 | About/Technical describe trained GRU | Fixed, not fully verified | wording reviewed; Technical shows the validation status |
| HAL-12 | Cross-domain formula implies a real gap score | Fixed and verified | formula from backend; Pages test |
| HAL-13 | "High semantic compatibility" at any score | Fixed and verified | gap tests (explanations derived from values) |
| HAL-14 | Evidence strength uniform | Fixed and verified | corpus-only rule; E2E 17 MEDIUM / 3 HIGH; provenance tests |
| HAL-15 | PDF-metadata year in green | Fixed, not fully verified | source labels and low-confidence tone; Upload tests cover the labels only |
| HAL-16 | Missing CREF fields → 3/5 | Fixed and verified | `test_llm_service` |
| HAL-17 | LLM paper ids not validated | Fixed and verified | `test_llm_service` |
| HAL-18 | Evaluation leakage; "full" ablation | Fixed and verified | no-leakage pipeline test; ablation rename test. **Not exercised on real ≥ 4-year data** |
| HAL-19 | Evaluator docstring contradicts code | Fixed and verified | docstring rewritten to match the protocol |
| HAL-20 | Hits@K binary per list | Fixed and verified | evaluator tests (OGB-style) |
| HAL-21 | Docs over-claim | Fixed and verified | docs rewritten; grep confirms no Streamlit/old test counts |
| HAL-22 | Trivial/junk discoveries at top | **Mitigated** | E2E top-10 has no synonym, sub-word or heading-caps pairs; broad generic pairs remain (see §6, §10) |

### Security
| ID | Issue | Status | Evidence |
|---|---|---|---|
| SEC-01 | No authentication | Mitigated | optional token (API test); **off by default**; localhost binding documented |
| SEC-02 | No body/rate/job limits | Fixed and verified | 413 / 429 API tests; queue limit |
| SEC-03 | PII retained indefinitely | Mitigated | delete endpoint (tested); opt-in retention; excerpt toggle. Existing history files untouched (see §12) |
| SEC-04 | No PDF page/time limit | Fixed, not fully verified | page/time budgets; not tested with a malicious PDF |
| SEC-05 | Prompt injection via PDF text | Mitigated | untrusted-data wrapping, id validation, off-corpus refusal; cannot be fully prevented |
| SEC-06 | Feedback poisoning | Mitigated | per-analysis, idempotent, rate-limited |
| SEC-07 | Copyrighted PDF in repo | **Requires approval** | removing it from git needs your decision |
| SEC-08 | Runtime data file tracked | **Requires approval** | `.gitignore` updated; needs `git rm --cached research_discovery/data/user_feedback.json` (the local file is kept) |
| SEC-09 | No LLM timeout | Fixed and verified | `test_llm_service` (millisecond timeout) |
| SEC-10 | Generic 500 handler | Fixed and verified | error id + request id (API test) |

### Performance
| ID | Issue | Status | Evidence |
|---|---|---|---|
| PERF-01 | SE-TGN retrained every analysis | Mitigated | still retrains per corpus (required); stage measured 62.1 s → 7.4 s, see §7 |
| PERF-02 | Cold embedding load | Mitigated | startup warm-up thread; cold load still ≈ 31 s in batch runs; warm-up **not benchmarked** |
| PERF-03 | Single worker | Pending (by design) | still one worker, to bound memory; a queue limit was added |
| PERF-04 | Full preview at upload | Fixed, not fully verified | single `inspect_pdf` pass; 5 PDFs uploaded in 0.6 s (no "before" measurement) |
| PERF-05 | Jobs/results never pruned | Fixed, not fully verified | `prune()`; no long-running test |
| PERF-06 | History parsed twice | Fixed, not fully verified | parsed once; 15 ms with 1 record (no "before" measurement) |
| PERF-07 | Graph rebuilt per request | Fixed and verified | E2E: 20 ms first call, 8 ms cached |
| PERF-08 | O(n²) `_prefer_long_phrases` | Fixed, not fully verified | token index; not benchmarked separately |
| PERF-09 | Large payloads | Mitigated | personalised list not persisted; results 204 kB, saved file 292 kB |
| PERF-10 | Bundle chunks 170–370 kB | Pending | unchanged (largest chunk 370 kB) |
| PERF-11 | Polling interval recreated | Fixed and verified | `Upload.test.jsx` |

### Code quality
| ID | Issue | Status | Evidence |
|---|---|---|---|
| CQ-01 | No linter/type checker | Requires approval | needs new dev dependencies (ruff/mypy, eslint config) |
| CQ-02 | Formulas duplicated as strings | Fixed and verified | `scoring.py`, `GAP_WEIGHTS`, `CROSS_DOMAIN_WEIGHTS` served by the API; UI reads them |
| CQ-03 | 720-line orchestrator | Mitigated | rewritten with explicit stages and `_stage` status; still one module |
| CQ-04 | Constants duplicated backend/frontend | Pending | greeting and disclaimer still duplicated |
| CQ-05 | Unpinned deps; torch missing | Requires approval | no dependency changes made |
| CQ-06 | Unverified Gemini model names | Fixed and verified | checked against Google's list; `.env.example` aligned |
| CQ-07 | `load_dotenv()` at import | Mitigated | only in `main.py`, with an explicit path |
| CQ-08 | Greedy JSON regex | Fixed and verified | balanced-span parser; `test_llm_service` |
| CQ-09 | `frequency` == `paper_count` | Fixed, not fully verified | `frequency` is now term frequency (documented) |
| CQ-10 | Hand-assigned domain distance matrix | Mitigated | centroid distance used when available; the table is the fallback only |
| CQ-11 | Stale V1 artefacts | Pending | listed in §13 (cleanup); not deleted |

### Tests
| ID | Issue | Status | Evidence |
|---|---|---|---|
| TEST-01 | Test writes the real feedback file | Fixed and verified | `conftest.py` checksum guard on every run; data checksums unchanged |
| TEST-02 | Test asserted the year-source bug | Fixed and verified | tests now assert the correct source |
| TEST-03 | Missing model and LLM tests | Fixed and verified | gradient, variance, centroid, ordering, coercion, acronym and coverage tests added |
| TEST-04 | 8 pages without frontend tests | Fixed and verified | `Pages.test.jsx` (14 tests) |
| TEST-05 | Deprecation warnings | Pending | 138 warnings remain (`torch.jit.script` in PyG, Starlette TestClient, `typing._eval_type`), all from third-party packages |

### Unused code (UNUSED-01 … UNUSED-20)
**Not applicable for this phase.** As instructed, nothing was deleted. Each item is listed in §13 for your review.

## 6. Model behaviour before and after

All runs below use the same 5 test PDFs (`bs1`, `bs2`, `bs3`, `bs5`, `bs6`; 2 publication years) with no LLM.

| Aspect | Before (HEAD 95058bc) | After |
|---|---|---|
| SE-TGN training | GRU and time encoder received no gradient | trained with gradients, seeded, early stopping |
| SE-TGN use | always contributed to ranking | validation AUC **0.41** < 0.60, so **excluded** from ranking |
| GCN | random weights, always 30 % | trained; held-out AUC **0.83** < common-neighbour **0.94**, so **excluded** |
| Formula used | fixed, including both models | `0.57 × graph + 0.43 × semantic` (stored, shown in UI) |
| Excluded pairs | none reported | 95 strong-edge, 12 trivial |
| Domains | mostly a forced assignment | 38 Uncertain, 37 by embedding, 5 by keyword |
| Evaluation | ran with leakage | skipped: only 2 publication years (reason shown) |
| Final insight | claimed SE-TGN and emerging evidence | `template`, no model claims, hypothesis `None` |
| Evidence strength | uniform | 3 HIGH, 17 MEDIUM, from corpus evidence |

**Top-10 after the final concept fixes:**
1. Decision-Making + Decision-Support (0.601)
2. Inference + Reasoning
3. Architecture + Engineering
4. Decision-Making + Problem-Solving
5. LangChain + Language Model
6. IPI + NLI
7. Inference + Knowledge Graph
8. Decision-Making + Reasoning
9. Assessment + Validation
10. Problem-Solving + Reasoning

The earlier junk pairs (AGENT + AGENTIC, GPT + InstructGPT, End-User + To-End, and all-caps heading words) are gone. The remaining pairs are mostly broad, generic concepts. That is a limitation of heuristic ranking on a 5-paper, 2-year corpus, not evidence of discovery.

**SE-TGN fragility.** During this work SE-TGN once passed its gate *marginally* (AUC 0.601 against a semantic baseline of 0.540). After the concept-normalisation changes it failed (0.41) on the same PDFs. This shows the model is unstable on small corpora, and the gate is what prevents that instability from reaching the ranking. **No claim is made that SE-TGN is accurate.**

## 7. Performance before and after

Script `pg_stage_timing.py` ran the full pipeline in-process on the same machine with the same 5 PDFs, no LLM and no history save. "Before" is HEAD `95058bc`, extracted with `git archive`.

| Stage | Before | After (final code, 2 runs) |
|---|---|---|
| Total | 100.5 s | 46.3 s / 46.1 s |
| Embedding model cold load (step 3→4) | ≈ 32.5 s | 31.7 s / 31.4 s |
| SE-TGN + GCN (step 6→7) | 62.1 s | 7.4 s / 7.4 s (includes validation and both gates) |
| Rest (PDF, concepts, enrichment) | ≈ 6 s | ≈ 7 s |

**Caveats:**
* This is not a like-for-like model-speed comparison. The "after" run also has a different concept set (80 concepts, 2,597 events), and early stopping ends training sooner.
* The embedding cold load is now the dominant cost. The startup warm-up should hide it in the API, but the warm-up was **not benchmarked**.

**API (E2E, TestClient):**
* upload of 5 PDFs: 0.6 s;
* analysis job: 15.6 s (embedding model already loaded in that process);
* graph endpoint: 20 ms, then 8 ms cached;
* history list: 15 ms;
* results payload: 204 kB; saved file: 292 kB.

**Frontend:** `vite build` takes 2.0 s. Bundle chunk sizes are unchanged (largest 370 kB).

## 8. Hallucination prevention

These measures **reduce** the risk of unsupported claims. **They do not eliminate hallucinations.**

1. **Model claims are gated.** SE-TGN and GCN text appears only when the model passed validation; otherwise the UI says "not used".
2. **LLM output is validated:**
   * required CREF fields must be present (no defaults);
   * scores are parsed and bounded;
   * paper ids not in the corpus are removed and counted;
   * if GIC fails, CREF + template is used; if both fail, the template alone.
3. **Source labelling.** Insights and assistant replies carry `source` (`gemini`, `gemini_cref+template`, `template`, `rule_based`, `insufficient_evidence`), and the UI shows it.
4. **Assistant retrieval:**
   * off-corpus questions are refused without an LLM call;
   * corpus text is passed as untrusted data inside tags, separately from instructions.
5. **Provenance.** Excerpts are verbatim and verified to contain the concept; evidence strength uses only corpus evidence.
6. **Wording.** Scores are "uncalibrated ranking scores, not probabilities". Gaps are "in the uploaded corpus".

**Remaining risk.** When Gemini is enabled, its free-text rationale can still contain unsupported statements. Only paper ids and scores are checked mechanically. No Gemini call was made during this work, so live-LLM behaviour is **untested**.

## 9. Actual test results (2026-12-11)

| Suite | Command | Result |
|---|---|---|
| Backend | `.venv/Scripts/python.exe -m pytest research_discovery/tests -q -p no:cacheprovider` | **250 passed**, 0 failed, 138 warnings (third-party deprecations), 39.3 s |
| Frontend | `cd frontend && npx vitest run` | **39 passed** (7 files), 14.1 s |
| Build | `npx vite build` (output to a temporary folder) | success, 2.0 s |
| E2E | TestClient + real PDFs, temporary data dir, no LLM | all checks below passed |
| Data integrity | md5 of 22 data files vs baseline | 22/22 OK |

**E2E checks:**
* broken PDF with a path-traversal filename → 400;
* non-PDF → 400;
* prefix id → 404;
* duplicate PDF rejected;
* job completed;
* off-corpus question refused;
* graph cache works.

## 10. Remaining scientific limitations

* **Small corpora.** With 5–10 papers over 2–3 years, the learned models usually fail their gates and the ranking is heuristic (graph + semantic). The gates prevent unvalidated models from being used; they do not make the models work.
* **Validation size.** The gate validates on about 38 positive and 38 negative pairs, so the AUC has wide uncertainty. A marginal pass (e.g. 0.601) is weak evidence.
* **Evaluation untested on real data.** The leakage-free evaluation was verified with unit tests only. No available test corpus spans ≥ 4 years, and no metric was invented to fill the gap.
* **Concept extraction is heuristic** (regex plus rules), not NER. Generic concepts (Inference, Reasoning, Architecture) still rank highly. The morphological and shared-stem rules can also exclude legitimate pairs (e.g. *Graph / Paragraph* would be treated as a variant).
* **Domain classification** depends on hand-written keyword lists and a 0.35 similarity threshold. Many concepts are Uncertain (38/80 in the E2E run), which reduces cross-domain coverage.
* **Year detection** relies on citation headers and arXiv ids. Low-confidence years are flagged but still used.
* **Research gaps** are gaps in the uploaded corpus only. They say nothing about the wider literature.
* **Scores are uncalibrated.** Their magnitudes are comparable only within one analysis.

## 11. Security improvements

| Control | Setting / location | Default |
|---|---|---|
| Bearer token (constant-time compare) | `PAPERGRAPH_API_TOKEN`, `VITE_API_TOKEN` | off |
| Request id (sanitised, echoed, in 500 errors) | `main.py` | on |
| Request body limit (413) | `PAPERGRAPH_MAX_REQUEST_MB` | 520 MB |
| Per-file limit | `PAPERGRAPH_MAX_FILE_MB` | 50 MB |
| Write rate limit (429) | `PAPERGRAPH_RATE_LIMIT_PER_MINUTE` | 120/min |
| Concurrent job limit (429) | `PAPERGRAPH_MAX_QUEUED_JOBS` | 3 |
| PDF page and time budget | `PAPERGRAPH_MAX_PDF_PAGES`, `_HARD`, `PAPERGRAPH_PDF_TIMEOUT_SECONDS` | 60 / 300 / 60 s |
| PDF validation (header, encryption, in-memory open, content hash) | `pdf_processor.py` | on |
| History deletion | `DELETE /api/history/{id}` + UI button with confirmation | — |
| Retention purge | `PAPERGRAPH_HISTORY_RETENTION_DAYS` | 0 (off) |
| Excerpt storage toggle | `PAPERGRAPH_STORE_EXCERPTS` | 1 |
| LLM timeout and bounded attempts | `GEMINI_TIMEOUT_SECONDS`, `GEMINI_MAX_ATTEMPTS` | see `.env.example` |
| Prompt-injection hardening | system instruction separate from `<corpus>` data | on |
| Corrupt feedback store protection | backup + 503 | on |

Authentication is **off by default**, for local development. Do not expose the backend beyond localhost without setting a token.

## 12. Unresolved issues

1. **SEC-07: copyrighted publisher PDF in the repo.** Requires your approval to remove it from git history or the index.
2. **SEC-08: `user_feedback.json` still tracked.** Requires approval to run `git rm --cached research_discovery/data/user_feedback.json`. The local file is kept.
3. **SEC-03: existing history files.** Some contain personal data from non-research uploads (e.g. a résumé and a class roll). They were not touched. Deleting them requires your explicit approval; the new Delete button can do it.
4. **CQ-01 / CQ-05.** Linting, type checking and dependency pinning (including torch) need new or changed dependencies. Requires approval.
5. **PERF-03 / PERF-10 / CQ-04 / TEST-05** remain pending, as listed in §5.
6. **HAL-22.** Mitigated only: generic-concept pairs still rank highly.
7. **Live Gemini behaviour is untested** (no API calls were made).
8. **No manual browser session** was run against the updated UI.

## 13. Next steps

**Recommended:**
1. Review the diff and decide on SEC-07 and SEC-08, and on the personal-data history records.
2. Run one approved Gemini smoke test (1–2 calls) to confirm the model id, timeout and validation paths against the live API.
3. Build a ≥ 4-year test corpus (e.g. 10–15 open-access papers from 2019–2025) so the evaluation runs on real data, then report its numbers as they come out.
4. Do a manual browser pass over Upload → Analysis → all pages → History delete.
5. With approval, add ruff, mypy and eslint, and pin dependencies (`requirements.txt` plus torch extras).
6. Add an IDF or generality penalty so broad concepts ("Inference", "Architecture") rank lower, and measure its effect against the evaluation.

**Cleanup recommendation.** Review only; nothing has been deleted.

| Item | Location | Recommendation |
|---|---|---|
| `clean_text()` (UNUSED-01) | `utils/text_utils.py` | remove if no external use |
| `get_top_concepts()`, `build_temporal_events()` wrapper (UNUSED-02) | `services/graph_builder.py` | remove |
| unused `math` imports (UNUSED-03/04) | `graph_analyzer.py`, `se_tgn.py` | check, then remove |
| `NEG_SAMPLE_RATIO`, `summarize_scores()`, `compute_setgn_scores()` wrapper (UNUSED-04) | `services/se_tgn.py` | remove after migrating the tests to the new API |
| `PyGData`/`GATConv` imports, `summarize_gnn_scores()`, `se_tgn_status_label()`, `compute_gnn_scores()` wrapper (UNUSED-05) | `services/gnn_model.py` | remove |
| `field` import (UNUSED-06) | `services/temporal_graph.py` | remove |
| `active_candidate` param (UNUSED-07) | `services/research_assistant.py` | keep or wire up |
| `os` imports, `delete_analysis()` (UNUSED-08/09) | `history_service.py`, `user_feedback.py` | **now used** (data dir, retention, `DELETE /history/{id}`); keep |
| `already_known` / `not_my_area` weights (UNUSED-09) | `services/user_feedback.py` | remove or expose in the UI |
| `evaluator_status()` (UNUSED-10) | `services/evaluator.py` | remove |
| `ACADEMIC_STOPWORDS` import, `source` param (UNUSED-11) | `services/concept_extractor.py` | remove |
| `_extract_year()`, `peek_pdf_year()` (UNUSED-12) | `services/pdf_processor.py` | remove after migrating the tests to `inspect_pdf` |
| `ErrorResponse` schema (UNUSED-13) | `api/schemas` | remove or use |
| `disclaimer`, `assistant_greeting`, `default_year` in config payload (UNUSED-14) | `api/views.py`, `api/config.py` | remove, or make the frontend use them (also fixes CQ-04) |
| `pct` export, `api.health` (UNUSED-15/16) | `frontend/src` | remove |
| Python patterns in `frontend/.gitignore` (UNUSED-17) | `frontend/.gitignore` | remove |
| Duplicate PDFs `bs4.pdf` (= bs3), `bs10.pdf` (UNUSED-18) | `Documents/Test Papers` | delete duplicates (needs approval) |
| `Documents/` folder (≈ 61 MB, includes the publisher PDF) | repo root | move out of the repo (needs approval, see SEC-07) |
| `research_discovery/.streamlit/config.toml`, Streamlit/plotly in venv (UNUSED-19) | repo / `.venv` | remove (dependency change needs approval) |
| Comments that reference the former `app.py` | `api/views.py`, `api/config.py` | reword |
| Audit path errors (`data/history`, `tests/`) | `COMPLETE_PROJECT_AUDIT.md` | correct to `research_discovery/...` |

## 14. Production verdict

**Not production-ready. Suitable for local, single-user exploratory use.**

What has improved:
* The system no longer presents untrained or unvalidated models as predictions.
* It no longer fabricates scores, defaults or evidence.
* It labels heuristic and template output honestly.
* It protects user data, and it has basic request limits and optional authentication.

Before any shared or public deployment, the following are still required:
* enable authentication;
* resolve SEC-03, SEC-07 and SEC-08;
* pin dependencies;
* run a live Gemini check and a browser pass;
* evaluate on a real multi-year corpus.

On realistic small uploads, the learned components usually do not pass validation, so PaperGraph currently behaves as a transparent **heuristic** discovery aid rather than a validated temporal link predictor.
