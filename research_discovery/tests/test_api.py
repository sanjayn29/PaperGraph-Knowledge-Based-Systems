"""
FastAPI endpoint tests.

History and feedback storage are redirected to temporary directories and
Gemini is disabled (or mocked), so these tests never touch real user data
or call external services.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

pymupdf = pytest.importorskip("pymupdf")

PAPERS = [
    (2018, "Graph Neural Networks for Molecular Property Prediction",
     "graph neural network molecular property prediction drug discovery protein binding deep learning representation learning"),
    (2019, "Transformer Attention for Protein Structure",
     "transformer attention mechanism protein structure prediction deep learning sequence alignment representation learning"),
    (2020, "Reinforcement Learning in Robotic Control",
     "reinforcement learning robotic control autonomous navigation sensor fusion deep learning policy optimization"),
    (2021, "Federated Learning for Clinical Diagnosis",
     "federated learning clinical diagnosis medical imaging patient privacy deep learning graph neural network"),
    (2022, "Diffusion Models for Drug Discovery",
     "diffusion model drug discovery molecular generation protein binding graph neural network transformer attention"),
]


def make_pdf(title: str, year: int, keywords: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    body = (
        f"{title}\n\nPublished in Journal of Research {year}\n\nAbstract\n"
        + " ".join([f"This study investigates {keywords}." for _ in range(6)])
        + "\n\nIntroduction\n"
        + " ".join([f"We discuss {keywords} in detail with experiments." for _ in range(10)])
    )
    page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), body, fontsize=8)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    import services.history_service as hs
    import services.llm_service as llm
    import services.user_feedback as uf

    monkeypatch.setattr(hs, "_HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(uf, "_FEEDBACK_FILE", tmp_path / "user_feedback.json")
    monkeypatch.setattr(llm, "_GEMINI_API_KEY", "")
    return tmp_path


@pytest.fixture()
def client(isolated):
    from api.state import AppState
    from main import create_app

    state = AppState(upload_root=isolated / "uploads")
    with TestClient(create_app(state)) as c:
        yield c


def _upload(client, files, session_id=None):
    data = {"session_id": session_id} if session_id else None
    return client.post("/api/papers/upload", files=[("files", f) for f in files], data=data)


def _pdf_files():
    return [(f"paper{i}.pdf", make_pdf(t, y, k), "application/pdf") for i, (y, t, k) in enumerate(PAPERS)]


def _wait(client, job_id, timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        job = client.get(f"/api/analysis/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.25)
    raise AssertionError("analysis did not finish in time")


def _legacy_record(history_dir: Path, analysis_id="analysis_20200101_000000") -> str:
    """A minimal history record in the oldest saved format (no gaps/provenance)."""
    history_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "analysis_id": analysis_id,
        "created_at": "2020-01-01T00:00:00",
        "paper_count": 2,
        "papers": [
            {"paper_id": "paper_001", "filename": "a.pdf", "title": "A", "year": 2019, "concepts": ["alpha", "beta", "gamma"]},
            {"paper_id": "paper_002", "filename": "b.pdf", "title": "B", "year": 2020, "concepts": ["beta", "delta"]},
        ],
        "concept_count": 4,
        "relationship_count": 4,
        "graph_summary": {"node_count": 4, "edge_count": 4},
        "analysis_mode": "Lightweight Graph Analysis",
        "candidates": [
            {"connection": "alpha + delta", "concept_a": "alpha", "concept_b": "delta", "candidate_score": 0.6,
             "graph_score": 0.5, "semantic_similarity": 0.4, "setgn_score": None, "gnn_score": None},
            {"connection": "gamma + delta", "concept_a": "gamma", "concept_b": "delta", "candidate_score": 0.5,
             "graph_score": 0.4, "semantic_similarity": 0.3, "setgn_score": None, "gnn_score": None},
        ],
        "final_result": {"connection": "alpha + delta", "research_questions": ["Q1?"]},
        "llm_available": False,
        "warnings": [],
    }
    (history_dir / f"{analysis_id}.json").write_text(json.dumps(record), encoding="utf-8")
    return analysis_id


# ── System ────────────────────────────────────────────────────


def test_health_and_config_do_not_expose_secrets(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-test-key")
    assert client.get("/api/health").json()["status"] == "ok"
    res = client.get("/api/config")
    assert res.status_code == 200
    body = res.text
    assert "super-secret-test-key" not in body
    cfg = res.json()
    assert cfg["limits"]["min_papers"] == 5 and cfg["limits"]["max_papers"] == 10
    assert len(cfg["domains"]) == 10
    assert [o["value"] for o in cfg["feedback_options"]] == ["interesting", "highly_relevant", "not_relevant", "saved"]
    assert [p["label"] for p in cfg["assistant_presets"]] == [
        "Why recommended?", "Supporting papers?", "Why is this a gap?", "Research questions?",
    ]
    assert set(cfg["status"]) >= {"se_tgn", "gcn", "embeddings", "llm"}


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/analysis/start" in paths and "/api/papers/upload" in paths


# ── Uploads & validation ──────────────────────────────────────


def test_upload_rejects_invalid_files(client):
    res = _upload(client, [("notes.txt", b"hello", "text/plain")])
    assert res.status_code == 400 and "not a PDF" in res.json()["detail"]

    res = _upload(client, [("fake.pdf", b"this is not a pdf", "application/pdf")])
    assert res.status_code == 400 and "valid PDF" in res.json()["detail"]

    res = _upload(client, [("empty.pdf", b"", "application/pdf")])
    assert res.status_code == 400


def test_upload_sanitizes_path_traversal_filenames(client):
    res = _upload(client, [("../../evil.pdf", make_pdf("T", 2020, "deep learning"), "application/pdf")])
    assert res.status_code == 201
    assert res.json()["files"][0]["filename"] == "evil.pdf"


def test_multiple_upload_metadata_correction_and_limits(client):
    files = _pdf_files()
    res = _upload(client, files[:3])
    assert res.status_code == 201
    session = res.json()
    sid = session["session_id"]
    assert session["file_count"] == 3 and not session["ready"]
    assert session["files"][0]["detected_year"] == 2018
    assert session["files"][0]["preview"]["title"].startswith("Graph Neural Networks")

    # Starting with fewer than 5 papers is refused.
    res = client.post("/api/analysis/start", json={"session_id": sid})
    assert res.status_code == 400 and "at least 5" in res.json()["detail"]

    # Add to the same session; duplicate names are reported, not stored twice.
    res = _upload(client, files[2:], session_id=sid)
    body = res.json()
    assert body["file_count"] == 5 and body["ready"]
    assert any("already" in r["reason"] for r in body["rejected"])

    # Year correction: valid and out-of-range.
    fid = body["files"][0]["file_id"]
    res = client.patch(f"/api/papers/{sid}/metadata", json={"years": {fid: 2015}})
    edited = res.json()["files"][0]
    assert res.status_code == 200 and edited["year"] == 2015
    assert edited["year_source"] == "manual" and edited["year_edited"] is True
    # Confirming the detected year keeps its detected source.
    other = body["files"][1]
    res = client.patch(f"/api/papers/{sid}/metadata", json={"years": {other["file_id"]: other["detected_year"]}})
    confirmed = res.json()["files"][1]
    assert confirmed["year_edited"] is False and confirmed["year_source"] == "citation_header"
    assert client.patch(f"/api/papers/{sid}/metadata", json={"years": {fid: 1900}}).status_code == 422
    assert client.patch(f"/api/papers/{sid}/metadata", json={"years": {"nope": 2020}}).status_code == 404

    # More than 10 files is refused.
    extra = [(f"x{i}.pdf", make_pdf(f"Extra {i}", 2020, "deep learning"), "application/pdf") for i in range(6)]
    res = _upload(client, extra, session_id=sid)
    assert res.json()["file_count"] == 10
    assert any("At most 10" in r["reason"] for r in res.json()["rejected"])

    # Remove a file.
    res = client.delete(f"/api/papers/{sid}/files/{fid}")
    assert res.status_code == 200 and res.json()["file_count"] == 9


def test_upload_rejects_duplicate_content_and_broken_pdfs(client):
    data = make_pdf("Same Paper", 2020, "deep learning")
    res = _upload(client, [("one.pdf", data, "application/pdf"), ("two.pdf", data, "application/pdf")])
    body = res.json()
    assert body["file_count"] == 1
    assert any("same content" in r["reason"] for r in body["rejected"])

    broken = _upload(client, [("bad.pdf", b"%PDF-1.4 this is not a real pdf", "application/pdf")],
                     session_id=body["session_id"]).json()
    assert broken["file_count"] == 1
    assert any("could not be opened" in r["reason"] for r in broken["rejected"])


def test_unknown_ids_return_404(client):
    assert client.get("/api/papers/" + "0" * 32).status_code == 404
    assert client.get("/api/papers/not-a-session").status_code == 404
    assert client.get("/api/analysis/jobs/unknown").status_code == 404
    assert client.get("/api/analysis/analysis_doesnotexist/overview").status_code == 404
    assert client.get("/api/analysis/..%2F..%2Fmain/overview").status_code == 404


# ── History / backward compatibility ──────────────────────────


def test_legacy_history_record_loads_in_every_section(client, isolated):
    aid = _legacy_record(isolated / "history")
    hist = client.get("/api/history").json()
    assert hist["stats"]["total_analyses"] == 1
    assert "filepath" not in hist["analyses"][0]

    for section in ["overview", "insights", "predictions", "personalized-ranking", "research-gaps", "cross-domain",
                    "provenance", "graph", "temporal", "evaluation", "papers", "concepts", "technical", "results"]:
        res = client.get(f"/api/analysis/{aid}/{section}")
        assert res.status_code == 200, section

    overview = client.get(f"/api/analysis/{aid}/overview").json()
    assert overview["sections"]["research_gaps"] is False
    assert client.get(f"/api/analysis/{aid}/research-gaps").json()["available"] is False
    preds = client.get(f"/api/analysis/{aid}/predictions").json()["candidates"]
    assert preds[0]["candidate_id"] == "cand_001"  # app.py fallback id
    graph = client.get(f"/api/analysis/{aid}/graph").json()
    assert graph["total_nodes"] == 4 and graph["total_edges"] == 4
    assert client.get(f"/api/history/{aid}").json()["analysis_id"] == aid


def test_temporal_view_counts_match_pipeline_logic(client, isolated):
    aid = _legacy_record(isolated / "history")
    temporal = client.get(f"/api/analysis/{aid}/temporal").json()
    # paper_001: C(3,2)=3 pairs in 2019, paper_002: C(2,2)=1 pair in 2020
    assert temporal["events_per_year"] == [{"year": 2019, "events": 3}, {"year": 2020, "events": 1}]


# ── Feedback & personalized ranking ───────────────────────────


def test_feedback_updates_personalized_ranking_without_retraining(client, isolated, monkeypatch):
    aid = _legacy_record(isolated / "history")
    import services.analysis_pipeline as pipeline

    monkeypatch.setattr(pipeline, "run_pipeline", lambda *a, **k: pytest.fail("pipeline must not rerun"))

    before = client.get(f"/api/analysis/{aid}/personalized-ranking").json()
    assert before["profile"]["total_feedbacks"] == 0
    assert [c["rank_delta"] for c in before["candidates"]] == [0, 0]

    body = {"candidate_id": "cand_002", "concept_a": "gamma", "concept_b": "delta", "feedback_type": "highly_relevant"}
    after = client.post(f"/api/analysis/{aid}/feedback", json=body).json()
    assert after["profile"]["total_feedbacks"] == 1
    assert "gamma" in after["profile"]["preferred_concepts"]
    scores = {c["candidate_id"]: c["personalized_score"] for c in after["candidates"]}
    assert scores["cand_002"] > 0.5 * 0.70  # boosted beyond its 0.70-weighted base contribution

    # Persisted in the (isolated) feedback file, scoped to this analysis.
    store = json.loads((isolated / "user_feedback.json").read_text(encoding="utf-8"))
    assert store["contexts"]["2020-01-01T00:00:00"]["feedback_history"][0]["candidate_id"] == "cand_002"

    # Validation
    bad = dict(body, feedback_type="love_it")
    assert client.post(f"/api/analysis/{aid}/feedback", json=bad).status_code == 422
    unknown = dict(body, candidate_id="cand_999")
    assert client.post(f"/api/analysis/{aid}/feedback", json=unknown).status_code == 404


def test_feedback_is_isolated_between_analyses(client, isolated):
    a = _legacy_record(isolated / "history", "analysis_20200101_000000")
    b_path = isolated / "history" / "analysis_20200202_000000.json"
    rec = json.loads((isolated / "history" / f"{a}.json").read_text(encoding="utf-8"))
    rec.update(analysis_id="analysis_20200202_000000", created_at="2020-02-02T00:00:00")
    b_path.write_text(json.dumps(rec), encoding="utf-8")

    body = {"candidate_id": "cand_001", "concept_a": "alpha", "concept_b": "delta", "feedback_type": "saved"}
    client.post(f"/api/analysis/{a}/feedback", json=body)
    other = client.get("/api/analysis/analysis_20200202_000000/personalized-ranking").json()
    assert other["profile"]["total_feedbacks"] == 0


# ── Research assistant ────────────────────────────────────────


def test_assistant_fallback_when_gemini_unavailable(client, isolated):
    aid = _legacy_record(isolated / "history")
    res = client.post(
        f"/api/analysis/{aid}/assistant",
        json={"query": "Which papers in the corpus support this connection?", "history": []},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["llm_available"] is False
    assert "Supporting Papers" in body["reply"]

    assert client.post(f"/api/analysis/{aid}/assistant", json={"query": "", "history": []}).status_code == 422
    bad_role = {"query": "hi", "history": [{"role": "system", "content": "x"}]}
    assert client.post(f"/api/analysis/{aid}/assistant", json=bad_role).status_code == 422


def test_assistant_uses_gemini_with_grounded_context(client, isolated, monkeypatch):
    aid = _legacy_record(isolated / "history")
    import services.llm_service as llm

    captured = {}

    class FakeLLM:
        is_available = True
        last_call = {"model": "fake-model"}

        def _call_llm(self, system_prompt, user_prompt):
            captured["system"], captured["user"] = system_prompt, user_prompt
            return "alpha and delta both appear in [paper_001]."

    monkeypatch.setattr(llm, "LLMService", FakeLLM)
    history = [{"role": "assistant", "content": "Hello!"}]
    res = client.post(f"/api/analysis/{aid}/assistant",
                      json={"query": "How are alpha and delta related?", "history": history})
    body = res.json()
    assert body["source"] == "gemini" and body["llm_used"] is True and body["model"] == "fake-model"
    assert "alpha + delta" in captured["user"]  # corpus context is in the prompt
    assert "<corpus>" in captured["user"]
    assert "I could not find sufficient evidence" in captured["system"]  # guardrail preserved
    assert captured["user"].count("How are alpha and delta related?") == 1  # sent once


def test_assistant_refuses_off_corpus_question_without_llm_call(client, isolated, monkeypatch):
    aid = _legacy_record(isolated / "history")
    import services.llm_service as llm

    calls = []

    class FakeLLM:
        is_available = True
        last_call: dict = {}

        def _call_llm(self, *args):
            calls.append(args)
            return "invented answer"

    monkeypatch.setattr(llm, "LLMService", FakeLLM)
    res = client.post(f"/api/analysis/{aid}/assistant",
                      json={"query": "What about quantum gravity?", "history": []})
    body = res.json()
    assert body["reply"] == "I could not find sufficient evidence in the uploaded research corpus."
    assert body["source"] == "insufficient_evidence" and body["llm_used"] is False
    assert calls == []


# ── Serialization ─────────────────────────────────────────────


def test_to_jsonable_handles_numpy_and_tuples():
    from api.serialization import to_jsonable

    out = to_jsonable({("a", "b"): np.float32(0.5), "arr": np.arange(3), "n": np.int64(2), "nan": float("nan")})
    assert out == {"a + b": 0.5, "arr": [0, 1, 2], "n": 2, "nan": None}
    json.dumps(out)


# ── End-to-end pipeline through the API ───────────────────────


def test_full_pipeline_via_api(client, isolated):
    res = _upload(client, _pdf_files())
    sid = res.json()["session_id"]

    first = client.post("/api/analysis/start", json={"session_id": sid})
    assert first.status_code == 202
    duplicate = client.post("/api/analysis/start", json={"session_id": sid})
    assert duplicate.status_code == 200
    assert duplicate.json()["job_id"] == first.json()["job_id"]  # no second run

    job = _wait(client, first.json()["job_id"])
    assert job["status"] == "completed", job["error"]
    assert job["saved_to_history"] and job["analysis_id"]
    aid = job["analysis_id"]

    # Uploaded PDFs are deleted after a successful analysis.
    assert not (isolated / "uploads" / sid).exists()
    # The session cannot be reused for a second analysis or more files.
    assert _upload(client, _pdf_files()[:1], session_id=sid).json()["rejected"]

    overview = client.get(f"/api/analysis/{aid}/overview").json()
    assert overview["paper_count"] == 5 and overview["candidate_count"] > 0
    assert overview["llm_available"] is False
    for section in ["insights", "predictions", "research-gaps", "cross-domain", "provenance", "graph",
                    "temporal", "evaluation", "papers", "technical", "personalized-ranking"]:
        assert client.get(f"/api/analysis/{aid}/{section}").status_code == 200, section

    # Detected years were used with their real source (none was edited by the user).
    papers = client.get(f"/api/analysis/{aid}/papers").json()["papers"]
    assert sorted(p["year"] for p in papers) == [2018, 2019, 2020, 2021, 2022]
    assert {p["year_source"] for p in papers} == {"citation_header"}

    # Full text is never persisted or returned.
    assert "full_text" not in client.get(f"/api/analysis/{aid}/results").text

    # Fallback insight is labelled as non-LLM.
    final = client.get(f"/api/analysis/{aid}/insights").json()["final_result"]
    assert final["novelty"] is None and final["source"] == "template"
    assert final["hypothesis"] is None  # no fabricated hypothesis without an LLM


# ── Security / operational guards ─────────────────────────────


def _client_with(monkeypatch, isolated, **overrides):
    import dataclasses

    import api.config as config
    from api.state import AppState
    from main import create_app

    settings = dataclasses.replace(config.Settings(), warm_up_models=False, **overrides)
    monkeypatch.setattr(config, "_settings", settings)
    return TestClient(create_app(AppState(settings, upload_root=isolated / "uploads")))


def test_responses_carry_request_id(client):
    res = client.get("/api/health")
    assert len(res.headers["X-Request-ID"]) == 16
    res = client.get("/api/health", headers={"X-Request-ID": "abc-123"})
    assert res.headers["X-Request-ID"] == "abc-123"
    res = client.get("/api/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert res.headers["X-Request-ID"] != "bad id\nwith newline"


def test_api_token_is_enforced_when_configured(monkeypatch, isolated):
    with _client_with(monkeypatch, isolated, api_token="s3cret") as c:
        assert c.get("/api/health").status_code == 200  # health stays open
        assert c.get("/api/history").status_code == 401
        assert c.get("/api/history", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get("/api/history", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_mutating_requests_are_rate_limited(monkeypatch, isolated):
    with _client_with(monkeypatch, isolated, rate_limit_per_minute=2) as c:
        codes = [c.post("/api/analysis/start", json={"session_id": "0" * 32}).status_code for _ in range(3)]
        assert codes[:2] == [404, 404] and codes[2] == 429
        assert c.get("/api/health").status_code == 200  # reads are not limited


def test_oversized_request_body_is_rejected(monkeypatch, isolated):
    with _client_with(monkeypatch, isolated, max_request_mb=1) as c:
        res = c.post("/api/papers/upload", content=b"x" * (1024 * 1024 + 10),
                     headers={"Content-Type": "application/octet-stream"})
        assert res.status_code == 413


def test_history_delete_and_feedback_undo(client, isolated):
    aid = _legacy_record(isolated / "history")
    fb = {"candidate_id": "cand_001", "concept_a": "alpha", "concept_b": "delta"}
    res = client.post(f"/api/analysis/{aid}/feedback", json={**fb, "feedback_type": "saved"})
    assert res.status_code == 200 and res.json()["profile"]["total_feedbacks"] == 1
    # Same feedback again is idempotent.
    res = client.post(f"/api/analysis/{aid}/feedback", json={**fb, "feedback_type": "saved"})
    assert res.json()["profile"]["total_feedbacks"] == 1
    res = client.post(f"/api/analysis/{aid}/feedback/remove", json=fb)
    assert res.status_code == 200 and res.json()["profile"]["total_feedbacks"] == 0

    assert client.delete(f"/api/history/{aid}").status_code == 204
    assert client.get(f"/api/analysis/{aid}/overview").status_code == 404
    assert client.delete(f"/api/history/{aid}").status_code == 404
    assert client.delete("/api/history/..%2Fevil").status_code == 404


def test_corrupt_feedback_store_returns_503(client, isolated):
    aid = _legacy_record(isolated / "history")
    import services.user_feedback as uf

    uf._FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    uf._FEEDBACK_FILE.write_text("{not json", encoding="utf-8")
    fb = {"candidate_id": "cand_001", "concept_a": "alpha", "concept_b": "delta", "feedback_type": "saved"}
    res = client.post(f"/api/analysis/{aid}/feedback", json=fb)
    assert res.status_code == 503
    assert uf._FEEDBACK_FILE.read_text(encoding="utf-8") == "{not json"  # never overwritten


def test_technical_view_reports_stored_scoring(client, isolated):
    aid = _legacy_record(isolated / "history")
    tech = client.get(f"/api/analysis/{aid}/technical").json()
    assert tech["scoring"]["version"].startswith("1.x")
    assert tech["candidate_formula"] == "candidate_score = 0.57 × graph + 0.43 × semantic"
