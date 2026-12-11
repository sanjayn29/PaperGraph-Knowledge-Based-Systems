# Implementation Corrections

This file lists only statements from the original implementation section that needed correction. All other statements remain supported by the repository.

| Original statement | Correct value |
|---|---|
| "PaperGraph is a local Python 3.11 application" (original UI wording) | The UI is now React with a FastAPI backend. The repository does not enforce a Python version. The current verified environment is Python 3.13.7. Describe Python 3.11 as a target environment only if that is the environment used for deployment or testing. |
| "The models/ directory is empty by design." | The `models/` directory contains `README.md`; it contains no trained GNN checkpoint. |
| "MEDIUM: at least 2 contextual papers." | **MEDIUM:** the two concepts co-occur in exactly 1 uploaded paper, **or** share a neighbouring concept in the graph. (HIGH = co-occur in ≥ 2 papers; EXPLORATORY = neither.) The model score is not used. |

## Corrected Replacement Text

Use the following wording in the paper:

> PaperGraph is a local application with a Python FastAPI backend and a React frontend. The repository does not pin or enforce a specific Python version; the current verification environment uses Python 3.13.7. PyTorch and PyTorch Geometric are optional, and the application falls back to graph and semantic scoring when the optional neural components are unavailable. No GPU is required. Embedding weights are downloaded to the sentence-transformers cache. The `models/` directory contains documentation but no trained GNN checkpoint. `GEMINI_API_KEY` and the optional `GEMINI_MODEL` are loaded from `research_discovery/.env`, which is gitignored.

> For provenance cards, evidence strength uses corpus evidence only: HIGH means the two concepts co-occur in at least two uploaded papers, MEDIUM means they co-occur in one paper or share a neighbouring concept, and EXPLORATORY means neither. This indicates corpus-supported evidence but does not establish scientific novelty.

> SE-TGN and the GCN contribute to the candidate score only if they pass a validation gate (AUC ≥ 0.60 and better than common-neighbour and semantic-similarity baselines). The candidate score is an uncalibrated ranking score, not a probability, and the weights used are stored with every result. Formal evaluation requires at least four publication years and builds its vocabulary from training years only.
