"""Focused tests for full-text concept extraction."""

from services.concept_extractor import extract_concepts_from_paper


def test_extract_concepts_from_complete_full_text():
    paper = {
        "title": "Early Title Concept.",
        "abstract": "Neural Network.",
        "full_text": "x" * 3001 + "\nLate Corpus Concept",
    }

    concepts = extract_concepts_from_paper(paper)

    assert "Early Title Concept" in concepts
    assert "Neural Network" in concepts
    assert "Late Corpus Concept" in concepts


def test_rejects_document_boilerplate_and_reference_regions():
    paper = {
        "title": "Graph Neural Networks for Retrieval",
        "abstract": "Temporal Graph Networks improve Link Prediction.",
        "full_text": (
            "We study Retrieval-Augmented Generation and Knowledge Graphs.\n"
            "Advances in Neural Information Processing Systems\n"
            "Journal Volume 4 Workshop\n"
            "Appendix\n"
            "International Conference on Machine Learning\n"
            "References\n"
            "Zhang Chen Proceedings Journal\n"
        ),
    }

    concepts = extract_concepts_from_paper(paper)

    assert "Graph Neural Network" in concepts
    assert "Temporal Graph Network" in concepts
    assert "Link Prediction" in concepts
    assert "Retrieval-Augmented Generation" in concepts
    assert "Knowledge Graph" in concepts
    assert not {
        "Advances", "In Advances", "Journal", "Long Papers", "Workshop",
        "Appendix", "International Conference", "Neural Information Processing Systems",
    } & set(concepts)


def test_preserves_acronyms_and_technical_single_words():
    paper = {
        "title": "BERT, SBERT, GraphRAG, and Self-RAG",
        "abstract": "Attention and Reasoning support Embeddings and Optimization.",
        "full_text": "Finally, English, Here, and This are ordinary words.",
    }

    concepts = extract_concepts_from_paper(paper)

    assert {"BERT", "SBERT", "GraphRAG", "Self-RAG", "Attention", "Embedding"} <= set(concepts)
    assert not {"Finally", "English", "Here", "This"} & set(concepts)


def test_rejects_sentence_starters_and_reference_names():
    paper = {
        "title": "GraphRAG for Scientific Discovery",
        "abstract": "This paper studies Knowledge Graphs and Link Prediction.",
        "full_text": (
            "Our method uses Retrieval-Augmented Generation.\n"
            "Finally, Zhang and Chen are cited below.\n"
            "References\n"
            "Zhang Chen. Journal of Machine Learning Research.\n"
        ),
    }

    concepts = extract_concepts_from_paper(paper)

    assert "Retrieval-Augmented Generation" in concepts
    assert not {"This", "Our", "Finally", "Zhang", "Chen", "Journal"} & set(concepts)


def test_rejects_pdf_methodology_and_layout_fragments():
    paper = {
        "title": "Graph Neural Networks",
        "abstract": "Natural Language Processing with Retrieval-Augmented Generation.",
        "full_text": (
            "Introduction Retrieval End-To-End Mini-Batch Feed-Forward Element-Wise\n"
            "See Appendix Rouge-L Two-Layer Left-To-Right State-Of-The-Art\n"
            "Temporal Graph Networks remain useful scientific concepts.\n"
        ),
    }

    concepts = extract_concepts_from_paper(paper)

    assert "Natural Language Processing" in concepts
    assert "Retrieval-Augmented Generation" in concepts
    assert "Temporal Graph Network" in concepts
    assert not {
        "Introduction Retrieval", "End-To-End", "Mini-Batch", "Feed-Forward",
        "Element-Wise", "See Appendix", "Rouge-L", "Two-Layer",
        "Left-To-Right", "State-Of-The-Art",
    } & set(concepts)


def test_rejects_observed_venue_and_malformed_pdf_terms():
    paper = {
        "title": "Natural Language Processing for Graphs",
        "abstract": "Large Language Models and Long Short-Term Memory.",
        "full_text": (
            "Arxiv Gpu Usa Lstms\n"
            "Long Beach Neural Information Processing Systems\n"
            "See Section Computer Science Experiments We\n"
            "Retrieval-Augmented Generation remains useful.\n"
        ),
    }

    concepts = extract_concepts_from_paper(paper)

    assert "Large Language Model" in concepts
    assert "Long Short-Term Memory" in concepts
    assert "Retrieval-Augmented Generation" in concepts
    assert not {
        "Arxiv", "Gpu", "Usa", "Lstms", "Long Beach",
        "Neural Information Processing Systems", "See Section",
        "Computer Science", "Experiments We",
    } & set(concepts)

# ─────────────────────────────────────────────────────────────
# Regression tests for audit findings BUG-05/06/07/08, HAL-22, CQ-09
# ─────────────────────────────────────────────────────────────

from services.concept_extractor import _is_candidate, extract_all_concepts  # noqa: E402
from utils.text_utils import SYNONYM_MAP, normalize_concept  # noqa: E402


def test_venue_and_location_acronym_phrases_are_rejected():
    for phrase in ("IEEE Transactions", "ACM Computing Surveys", "GPU Cluster Usa"):
        assert _is_candidate(phrase) is False, phrase


def test_modifier_only_terms_are_rejected_but_phrases_kept():
    for phrase in ("AI-Generated", "AI-Driven", "Inter-Agent", "Cross-Agent", "Data-Driven"):
        assert _is_candidate(phrase) is False, phrase
    assert _is_candidate("Multi-Agent System") is True


def test_normalisation_merges_trivial_variants():
    assert normalize_concept("With Large Language Model") == "Large Language Model"
    assert normalize_concept("End-Users") == normalize_concept("End-User") == "End-User"
    assert normalize_concept("LLMs") == "Large Language Model"
    assert normalize_concept("Why") == ""


def test_acronyms_are_preserved():
    assert normalize_concept("SE-TGN") == "SE-TGN"
    assert normalize_concept("Ai-Generated") == "AI-Generated"
    assert normalize_concept("NLP") == "Natural Language Processing"
    assert normalize_concept("GraphRAG") == "GraphRAG"


def test_synonym_map_has_no_duplicate_keys():
    import ast
    import inspect
    import utils.text_utils as tu

    tree = ast.parse(inspect.getsource(tu))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "SYNONYM_MAP":
            keys = [k.value for k in node.value.keys]
            assert len(keys) == len(set(keys))
    assert SYNONYM_MAP["large language models"] == "Large Language Model"


def test_top_n_selection_covers_every_paper():
    def paper(i, words):
        body = "\n".join(f"{w} Topic Analysis Method {w} Topic" for w in words)
        return {"paper_id": f"p{i}", "title": "", "abstract": "", "full_text": body}

    papers = [
        paper(i, [f"{chr(65 + i)}{chr(97 + j)}xyz Signal" for j in range(26)])
        for i in range(5)
    ]
    for p in papers:
        p["full_text"] = p["full_text"].replace("xyz", "lorem")
    _, mapping = extract_all_concepts(papers, top_n=20)
    per_paper = [len(p["concepts"]) for p in papers]
    assert len(mapping) <= 20
    assert min(per_paper) >= 3, per_paper  # was [40, 40, 0, 0, 0] before the fix


def test_term_frequencies_are_recorded():
    paper = {
        "paper_id": "p1",
        "title": "Knowledge Graph Completion",
        "abstract": "",
        "full_text": "Knowledge Graph Completion is hard.\nKnowledge Graph Completion again.",
    }
    extract_all_concepts([paper], top_n=None)
    assert paper["concept_frequencies"]["Knowledge Graph Completion"] == 3


# ── All-caps heading words and hyphen fragments (E2E finding) ────────────────

def test_wordlike_caps_are_normalised_as_words_not_acronyms():
    assert normalize_concept("REASONING") == "Reasoning"
    assert normalize_concept("AGENTS") == "Agent"
    # real acronyms keep their capitals
    assert normalize_concept("BERT") == "BERT"
    assert normalize_concept("LIME") == "LIME"
    assert normalize_concept("SE-TGN") == "SE-TGN"


def test_hyphen_fragments_are_rejected():
    assert normalize_concept("To-End") == ""
    assert normalize_concept("End-to-End") == "End-To-End"


def test_heading_word_in_caps_is_not_accepted_as_acronym():
    from utils.text_utils import is_wordlike_caps
    assert is_wordlike_caps("SECURITY")
    assert is_wordlike_caps("ARCHITECTURE")
    assert not is_wordlike_caps("GPT")
    assert not is_wordlike_caps("ROUGE")
    assert not is_wordlike_caps("CNNS")
