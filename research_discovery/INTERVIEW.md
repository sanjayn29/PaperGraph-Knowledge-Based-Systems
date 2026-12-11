# PaperGraph Interview Guide

## Project overview and structure

**PaperGraph** is a web application (FastAPI backend, React frontend) that helps researchers explore possible
connections between concepts found in a collection of research-paper PDFs. It
extracts text and concepts, builds semantic and graph representations of the
papers, ranks candidate relationships, and presents supporting evidence and
research-oriented insights. It is a discovery aid: its scores rank pairs but
are not probabilities, and its recommendations are
exploratory and do not prove scientific novelty or experimental validity.

### How the project is organized

```text
research_discovery/
├── main.py                 # FastAPI entry point
├── api/                    # REST routes, request validation, upload and job state
├── services/               # Analysis components and application services
│   ├── analysis_pipeline.py # Coordinates the end-to-end analysis
│   ├── pdf_processor.py    # Extracts PDF text and paper metadata
│   ├── concept_extractor.py# Finds and normalizes concepts in paper text
│   ├── embeddings.py       # Creates semantic concept embeddings
│   ├── graph_builder.py    # Builds the NetworkX concept co-occurrence graph
│   ├── temporal_graph.py   # Creates timestamped concept events and data splits
│   ├── se_tgn.py           # Optional temporal graph model and link prediction
│   ├── gnn_model.py        # Optional GCN structural baseline
│   ├── graph_analyzer.py   # Candidate scoring and ranking
│   ├── research_gap_detector.py # Scores potential underexplored connections
│   ├── domain_analyzer.py  # Domain classification and cross-domain discovery
│   ├── provenance.py       # Paper citations and graph-based evidence
│   ├── user_feedback.py    # Feedback-based personalization
│   ├── llm_service.py      # LLM-based CREF evaluation and GIC insights
│   ├── research_assistant.py # Corpus-grounded question answering
│   ├── evaluator.py        # Link-prediction benchmark metrics
│   └── history_service.py  # Persists and retrieves analysis history
├── utils/                  # Shared text and JSON helpers
├── data/                   # Local feedback and saved analysis history
├── models/                 # Model-related documentation; no trained GNN checkpoint
└── tests/                  # Automated tests for services and analysis behavior
```

### End-to-end flow

1. A user uploads research PDFs in the React interface, which sends them to the FastAPI backend.
2. The pipeline extracts text and metadata, then extracts and normalizes
   candidate concepts.
3. It computes concept embeddings when the embedding dependency is available.
4. It creates a NetworkX graph: concepts are nodes, and concepts found together
   in a paper are connected by weighted edges. Paper years are also used to
   create temporal events.
5. SE-TGN and a GCN are trained, but each is used for ranking only if it
   passes a validation gate (AUC ≥ 0.60 and better than common-neighbour and
   semantic baselines). Candidates are ranked by one scoring module that
   combines the active signals and stores the weights it used. The score is
   an uncalibrated ranking score, not a probability.
6. Extensions score possible research gaps, identify cross-domain connections,
   and attach provenance such as supporting papers and graph relationships.
7. The LLM service can produce CREF rubric scores and GIC-style research
   directions. Feedback can rerank recommendations, and the assistant answers
   questions in the context of the current analysis.
8. Results can be displayed in the app and saved locally for later review.

The evaluation path is separate from normal discovery: it uses chronological
training data and held-out test events for prediction rather than allowing test
events to update model memory before prediction. Optional PyTorch/PyTorch
Geometric components are not required for the lightweight graph path. The
project does not enforce a particular Python version.

## Top 10 interview questions and sample answers

### 1. What problem does PaperGraph solve?

**Sample answer:** PaperGraph helps researchers explore potentially useful
relationships across a collection of research papers. Instead of reading each
paper in isolation, it extracts concepts, models their co-occurrences and
semantic relationships, and ranks candidate connections that a researcher can
investigate further. It is decision support, not a system that proves a
hypothesis or guarantees novelty.

### 2. Can you walk me through the architecture?

**Sample answer:** The application is divided into a React presentation layer
(`frontend/`), a thin FastAPI layer (`main.py` and `api/`), and a `services`
layer. The React app handles uploads and renders analysis results through REST
endpoints; the API layer validates requests, stores uploads in per-session
temporary folders, runs the pipeline in a background worker, and serializes
results. `analysis_pipeline.py` coordinates PDF processing, concept
extraction, embeddings, graph construction, prediction, enrichment, and
persistence. Individual services own focused responsibilities such as
provenance, gap detection, domain analysis, and evaluation. Shared helpers are
in `utils`, and automated tests are in `tests`.

### 3. What happens after a user uploads PDFs?

**Sample answer:** The PDF processor extracts readable text and metadata,
including publication-year information where available. The concept extractor
identifies and normalizes concepts from the extracted text. The pipeline then
computes embeddings if that capability is available, builds a concept
co-occurrence graph and temporal events, and passes those representations to
the ranking and analysis services. The resulting recommendations and evidence
are shown in the React interface and can be saved in the local history.

### 4. How do you represent the research corpus as a graph?

**Sample answer:** Each unique concept is represented as a node. Two concepts
are connected when they appear together in a paper; the edge weight records
how many papers support that co-occurrence, and the edge also retains the
supporting paper IDs. This graph makes structural signals available, such as
concept degree, direct connection strength, and paths through bridge concepts.
The graph is built from the uploaded corpus, so its evidence is bounded by the
papers provided.

### 5. Why use both a temporal graph and SE-TGN?

**Sample answer:** A static graph captures which concepts are related in the
corpus, but it does not represent when those relationships appeared. The
temporal graph turns paper co-occurrences into events ordered by publication
year. SE-TGN can use that event sequence and temporal state for link
prediction, which is useful for exploring possible future connections. The
temporal model is used only if it beats simple baselines on held-out
data from the last year. On a small 2-year test corpus it did not (AUC 0.41),
so the ranking fell back to graph + semantic signals, and the UI shows that.

### 6. How does the research-gap detector decide what to recommend?

**Sample answer:** It combines several normalized signals rather than relying
on one score. The documented weighting is 30% semantic compatibility, 25%
temporal emergence, 20% structural opportunity, 15% cross-domain potential,
and 10% novelty potential. For example, a pair may be interesting if its
concepts are semantically compatible and individually connected to the
literature but have limited direct co-occurrence. The output is a candidate
gap in the uploaded corpus, not evidence that no researcher has studied the
topic.

### 7. How do you make recommendations explainable and reduce unsupported claims?

**Sample answer:** The provenance service links recommendations to available
paper metadata and graph evidence, such as co-occurring papers, edge weights,
and bridge concepts. The application can also present evidence-strength
categories. The research assistant is intended to answer in the context of
the current corpus and state when it cannot find sufficient supporting
evidence. These mechanisms improve traceability, but they do not independently
verify the scientific correctness of a recommendation.

### 8. What role does the LLM play, and what is CREF/GIC?

**Sample answer:** The graph and ranking services identify and organize
candidate connections; the LLM is used for higher-level evaluation and
structured insight generation. CREF evaluates candidates across rubric
dimensions such as novelty, impact, plausibility, and interdisciplinarity.
GIC-style generation turns selected results into research directions,
questions, or hypotheses. I treat this output as an aid for human review and
keep it tied to the corpus evidence rather than presenting generated text as
established fact.

### 9. How does user feedback affect the results?

**Sample answer:** A researcher can label recommendations as useful,
high-value, irrelevant, or saved (clicking the same rating again undoes it). The feedback service uses those preferences
to rerank recommendations without retraining the temporal model. This gives
the user a way to steer the current discovery experience, while keeping the
original score available for comparison. Feedback is stored locally by the
application.

### 10. How do you evaluate the system, and what are its main limitations?

**Sample answer:** The evaluator compares Random, Common-Neighbour,
Static-Graph, Semantic, GCN (if validated), SE-TGN and the combined ranking
using AUC, average precision, precision/recall at K, OGB-style Hits@K and
NDCG@10. It needs at least four publication years. The vocabulary is built
from training years only, candidates are pairs unseen before the test period,
and positives are pairs that first appear in the test period, so there is no
leakage from test data. If a method gives constant scores, the evaluator flags
it. A key limitation is that the supplied corpus can be small, which
makes extracted concepts and benchmark metrics sensitive to the selected
papers. PDF text extraction and heuristic concept extraction can also miss
context. I would improve this by evaluating on larger, curated datasets,
reviewing extraction quality with domain experts, and reporting uncertainty
alongside recommendations.

## Interview delivery tip

Be precise about what is implemented versus what is aspirational: describe
recommendations as **candidate connections supported by the uploaded corpus**,
and explain that the human researcher must validate their novelty, plausibility,
and scientific value.
