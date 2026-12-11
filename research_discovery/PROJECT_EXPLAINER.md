# 🧠 PaperGraph — Complete Technical Explainer & Viva Defense Guide

> A comprehensive reference for **PaperGraph** — detailing both the **Base Paper Methodology** (KBS 2025) and our **Five Novel Academic Extensions**, complete with mathematical formulations, structured data examples, architecture diagrams, and a viva demonstration script.

---

## 🏛️ 1. Base Paper vs. Our Proposed Extensions

| Category | Component | Base Paper (KBS 2025) | PaperGraph (Our Extension) |
|---|---|---|---|
| **Base Methodology** | **Temporal Graph Modeling** | Continuous timestamped co-occurrences | `TemporalEvent` stream with `TemporalGraph` engine |
| **Base Methodology** | **SE-TGN Architecture** | Temporal GNN with semantic message passing | PyTorch `NodeMemory` (GRU) + `TimeEncode` (Sinusoidal) + Link Classifier; truncated BPTT, seeded, early stopping, **validation gate** |
| **Base Methodology** | **CREF & GIC Layer** | Multi-dimension rubric + hypothesis generation | Gemini-powered CREF scores and structured insight generation |
| **Base Methodology** | **Formal Benchmarking** | AUC, AP, P@10, Recall@10, Hits@10, NDCG@10 | Leakage-free chronological evaluation: Random, Common Neighbours, Static Graph, Semantic, GCN (if validated), SE-TGN, PaperGraph Ranking |
| **🌟 Our Extension 1** | **Research Gap Detection** | ❌ Not in base paper | Multi-factor gap scoring (semantic, structural, temporal, cross-domain, novelty) |
| **🌟 Our Extension 2** | **Evidence & Provenance** | ❌ Not in base paper | Complete citation traceability, graph topology proofs, and evidence strength |
| **🌟 Our Extension 3** | **Human-in-the-Loop Rerank** | ❌ Static ranking only | Interactive feedback (👍 ⭐ 👎 🔖) + real-time personalized reranking without retraining |
| **🌟 Our Extension 4** | **Cross-Domain Discovery** | ❌ Not in base paper | 10-domain taxonomy, centroid embeddings, & synergy filtering |
| **🌟 Our Extension 5** | **Interactive Research Assistant** | ❌ Not in base paper | Context-grounded conversational agent with strict anti-hallucination guardrails |

---

## 🗺️ 2. High-Level Architecture

```
PDFs ─► text/metadata ─► concepts ─► embeddings ─► graph ─► temporal events
                                                               │
          SE-TGN (validation gate)      GCN (held-out-edge gate)
                         └──────────┬──────────┘
                                    ▼
             Candidate ranking (services/scoring.py, weights stored per result)
                                    │
        Domains ─► Gaps ─► Provenance ─► Enrichment ─► Cross-domain ─► CREF/GIC (optional)
                                    │
                    Evaluation (separate) ─► History ─► Assistant / Personalisation
```

**Candidate score** = weighted mean of the *active* signals (base weights: graph 0.40, semantic 0.30, SE-TGN 0.30, GCN 0.20, renormalised). It is an **uncalibrated ranking score, not a probability**.

A learned model is active only when it passes its gate:
* **SE-TGN:** validation AUC ≥ 0.60 on pairs that are new in the last year; must beat the common-neighbour and semantic baselines; score std ≥ 1e-3.
* **GCN:** held-out-edge AUC ≥ 0.60; must beat the same baselines.

If neither passes, the ranking is graph + semantic only, and every page says so.

**Evaluation** is independent of discovery:
* At least 4 publication years are required.
* The vocabulary comes from training years only.
* Candidates are vocabulary pairs not seen before the test period; positives are pairs that are new in the test period.
* Hits@K is OGB-style.
* Constant-score methods are flagged.

---

## 🔬 3. Deep-Dive Mathematical Formulations

### Feature 1: Research Gap Detection (`services/research_gap_detector.py`)
Identifies concept pairs $(u, v)$ that have strong latent compatibility but minimal direct co-occurrence **in the uploaded corpus** (not the wider literature). Only computable components are used, and the weights are renormalised over them; missing components are reported as "not computed":

$$\text{ResearchGapScore}(u, v) = 0.30 \cdot S_{\text{sem}}(u, v) + 0.25 \cdot S_{\text{temp}}(u, v) + 0.20 \cdot S_{\text{struct}}(u, v) + 0.15 \cdot S_{\text{domain}}(u, v) + 0.10 \cdot S_{\text{nov}}(u, v)$$

* **$S_{\text{sem}}(u, v)$:** Cosine similarity of dense embeddings $\frac{\mathbf{e}_u \cdot \mathbf{e}_v}{\|\mathbf{e}_u\| \|\mathbf{e}_v\|}$.
* **$S_{\text{temp}}(u, v)$:** Temporal emergence score based on recent publication year distribution.
* **$S_{\text{struct}}(u, v)$:** High individual node centrality with low direct edge weight:
  $$S_{\text{struct}}(u, v) = 0.6 \cdot \frac{C_d(u) + C_d(v)}{2} + 0.4 \cdot (1 - \text{EdgePenalty}(u, v))$$
* **$S_{\text{domain}}(u, v)$:** Interdisciplinary distance between assigned domains.
* **$S_{\text{nov}}(u, v)$:** Novelty potential ($1 - \frac{\text{Weight}(u, v)}{5}$).

---

### Feature 2: Evidence & Provenance Tracking (`services/provenance.py`)
Provides verifiable evidence cards linking candidate predictions back to raw corpus data:
* **Supporting Papers:** Identifies papers containing $u$, $v$, or both, with exact titles, years, and authors.
* **Graph Proof:** Reports shortest path length, direct co-occurrence frequency, and common intermediate bridge concepts.
* **Excerpts** are copied verbatim from the PDF text and flagged `excerpt_verified` only when the sentence contains the concept.
* **Evidence Strength Classification** (corpus evidence only; the model score is never used):
  - `HIGH`: the concepts co-occur in ≥ 2 papers.
  - `MEDIUM`: they co-occur in 1 paper, or share a neighbouring concept.
  - `EXPLORATORY`: neither.

---

### Feature 3: Human-in-the-Loop Personalized Ranking (`services/user_feedback.py`)
Enables researchers to iteratively guide recommendations without retraining the SE-TGN network:

$$\text{PersonalizedScore}(u, v) = 0.70 \cdot \text{Score}_{\text{original}}(u, v) + 0.15 \cdot \text{Score}_{\text{pref}}(u, v) + 0.15 \cdot \text{Score}_{\text{sim}}(u, v)$$

* **$\text{Score}_{\text{pref}}$:** Explicit boosts from user ratings (+1.0 for ⭐ High Value, +0.6 for 👍 Useful, -0.8 for 👎 Irrelevant).
* **$\text{Score}_{\text{sim}}$:** Semantic affinity to previously favored concept embeddings.
* **UI Features:** Live rank delta badges (e.g. `▲ +5 (Orig #7)`) and plain-English explanation of movements.

---

### Feature 4: Cross-Domain Discovery (`services/domain_analyzer.py`)
Classifies concepts into 10 scientific domains (keyword anchors, or centroid similarity ≥ 0.35 with a margin ≥ 0.03). Concepts that meet neither rule are **Uncertain** and never form a cross-domain pair. Weights are renormalised over the available components:

$$\text{CrossDomainScore}(u, v) = 0.40 \cdot \text{Dist}(\text{Dom}_u, \text{Dom}_v) + 0.30 \cdot S_{\text{sem}}(u, v) + 0.20 \cdot \text{GapScore}(u, v) + 0.10 \cdot S_{\text{temp}}(u, v)$$

Disciplines supported:
1. Artificial Intelligence & Machine Learning
2. Computer Science & Systems
3. Healthcare & Medicine
4. Biology & Bioinformatics
5. Chemistry & Materials
6. Physics & Quantum Science
7. Mathematics & Statistics
8. Environmental & Climate Science
9. Engineering & Robotics
10. Social Sciences & Economics

---

### Feature 5: Interactive Research Assistant (`services/research_assistant.py`)
A context-grounded conversational engine grounded in the uploaded analysis:
* **Grounded Reasoning:** Retrieves matching concepts, titles and abstracts, plus the stored candidate scores, gaps and CREF results. Corpus text goes to Gemini as untrusted data, separate from the system instructions.
* **Source labels:** every reply is marked `gemini`, `rule_based` or `insufficient_evidence`. Off-corpus questions are refused **without** an LLM call. This reduces hallucination risk but does not eliminate it.
* **Strict Anti-Hallucination Guardrail:** Explicitly states:
  > *"I could not find sufficient evidence in the uploaded research corpus."*
  whenever a query seeks information outside the uploaded papers.
* **Preset Accelerators:** Instant buttons for *"Why recommended?"*, *"Supporting papers?"*, *"Why is this a gap?"*, and *"Research questions?"*.

---

## 🎤 4. Viva Defense & Demonstration Guide

When presenting this project to an examiner or review committee, use this step-by-step demonstration flow:

### Step 1: Explain the Base Paper
> *"Our project is based on the 2025 Knowledge-Based Systems paper, which introduced a synergistic GNN-LLM framework for scientific discovery. We implemented their core pipeline: temporal dynamic graph modeling, continuous SE-TGN link prediction with GRU memory, and LLM rubric evaluation using CREF and GIC."*

### Step 2: Highlight Our 5 Academic Contributions
> *"While the base paper focused purely on algorithmic link prediction, we identified five critical limitations in practical research discovery and extended the system with:*
> 1. *Research Gap Detection — to find missing links between prominent concepts.*
> 2. *Evidence Provenance — to make every AI recommendation auditable back to source papers.*
> 3. *Human-in-the-Loop Personalization — allowing researchers to steer rankings in real-time.*
> 4. *Cross-Domain Discovery — identifying interdisciplinary connections across 10 domains.*
> 5. *Interactive Research Assistant — a grounded conversational interface with anti-hallucination guardrails."*

### Step 3: Live UI Demonstration (React app)
1. **Upload:** show the detected years and their source and confidence (e.g. *citation header, high*). Correct a year; show the duplicate and "may not be a research paper" warnings.
2. **Overview / pipeline strip:** show the real stage statuses. A model that failed validation shows *not validated*.
3. **Insights:** source label (Gemini, Gemini CREF + template, or Template); citation check of the paper ids.
4. **Predictions:** give a ⭐ High Value rating, switch to the personalised ranking, and click again to undo.
5. **Research gaps:** the components and weights used; scope = uploaded corpus.
6. **Cross-domain:** the formula as returned by the backend; Uncertain concepts are excluded.
7. **Evidence:** verbatim excerpts and the corpus-only evidence strength.
8. **Assistant:** ask an off-corpus question to show the refusal and the source badge.
9. **Technical / Evaluation:** the signals used and their weights, model validation results, excluded pairs, and the benchmark (or the reason it was skipped, e.g. fewer than 4 years).

Be explicit with examiners: **a varied score is not evidence of accuracy.** Report the validation AUCs against the baselines, including when a model fails its gate.

---

## 🧪 5. Automated Testing Verification

From the repository root: `.venv/Scripts/python.exe -m pytest research_discovery/tests -q`. Result on 2026-12-11: **250 passed**. Frontend: `cd frontend && npx vitest run`, **39 passed**. Gemini is mocked in every test.
