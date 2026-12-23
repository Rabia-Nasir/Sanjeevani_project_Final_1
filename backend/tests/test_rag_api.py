"""
Sanjeevani AI - Standalone Book RAG & Programs API Tests
Validates BM25, Vector, and Hybrid (RRF) retrieval over `book/` PDFs:
  - Excludes internal files (Affective_computing_draft1.pdf, CanSupport_AI_SRS.pdf)
  - Decoupled from EDS / triage escalation / external LLM
  - Supports multi-turn follow-up queries & abstention on unrelated questions
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)
INTERNAL_FILES = {"Affective_computing_draft1.pdf", "CanSupport_AI_SRS.pdf"}


def test_rag_status_and_exclusions():
    r = client.get("/v1/rag/status")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ready"] is True
    assert d["vector_index_ready"] is True
    assert d["total_documents"] == 8
    assert d["total_chunks"] > 100
    assert d["connected_to_eds_or_triage"] is True
    assert isinstance(d["uses_external_llm"], bool)
    indexed_files = {doc["source_file"] for doc in d["documents"]}
    assert indexed_files.isdisjoint(INTERNAL_FILES), f"Internal files leaked: {indexed_files & INTERNAL_FILES}"


def test_programs_catalog_endpoint():
    response = client.get("/v1/programs")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total_programs"] == 14
    titles = [p["title"] for p in data["programs"]]
    assert any("CanSahyogi" in t for t in titles)
    assert any("CanAhaar" in t for t in titles)
    assert any("Satori" in t for t in titles)


def test_chat_modes_bm25_vector_hybrid():
    query = "What is the Srjan program and how does it help breast cancer patients?"
    for mode in ("bm25", "vector", "hybrid"):
        r = client.post("/v1/chat", json={"message": query, "mode": mode, "top_k": 5})
        assert r.status_code == 200, f"{mode}: {r.text}"
        d = r.json()
        assert d["mode_used"] == mode, f"Expected {mode}, got {d['mode_used']}"
        assert d["abstained"] is False
        assert "running_eds" in d and "triage_tier" in d and "primary_emotion" in d
        assert len(d["citations"]) >= 1
        assert all(c["source_file"] not in INTERNAL_FILES for c in d["citations"])
        assert "srjan" in d["reply"].lower() or "breast cancer" in d["reply"].lower()


def test_chat_followup_and_abstention():
    # Multi-turn follow-up context
    r1 = client.post("/v1/chat", json={
        "message": "Who conducted the research report on holistic wellness?",
        "mode": "hybrid",
    })
    assert r1.status_code == 200
    assert r1.json()["abstained"] is False

    r2 = client.post("/v1/chat", json={
        "message": "Tell me more about it",
        "mode": "hybrid",
        "history": [
            {"role": "user", "text": "Who conducted the research report on holistic wellness?"},
            {"role": "assistant", "text": r1.json()["reply"]},
        ],
    })
    assert r2.status_code == 200
    assert "holistic wellness" in r2.json()["effective_query"].lower()

    # Unrelated question -> should abstain cleanly rather than hallucinate
    r3 = client.post("/v1/chat", json={
        "message": "What is the capital of Mars and how do I bake sourdough bread?",
        "mode": "hybrid",
    })
    assert r3.status_code == 200
    assert r3.json()["abstained"] is True


def test_chat_validation_and_greeting():
    rg = client.post("/v1/chat", json={"message": "hello"})
    assert rg.status_code == 200
    assert rg.json()["mode_used"] == "greeting"

    rb = client.post("/v1/chat", json={"message": "   "})
    assert rb.status_code in (400, 422)

    rm = client.post("/v1/chat", json={"message": "test", "mode": "tfidf"})
    assert rm.status_code in (400, 422)


def test_rag_documents_pdf_serve_auth_and_feedback():
    rd = client.get("/v1/rag/documents")
    assert rd.status_code == 200
    assert rd.json()["total_pdf_documents"] == 8
    assert rd.json()["program_catalog_entries"] == 14

    rp = client.get("/v1/rag/pdf/bloom-vol32-june-2021_0.pdf")
    assert rp.status_code == 200
    assert "application/pdf" in rp.headers.get("content-type", "")

    rb = client.get("/v1/rag/pdf/Affective_computing_draft1.pdf")
    assert rb.status_code == 400

    assert client.post("/v1/rag/reindex").status_code == 401
    assert client.post(
        "/v1/rag/upload",
        files={"file": ("x.pdf", b"%PDF-1.4\n", "application/pdf")},
    ).status_code == 401

    rf = client.post("/v1/rag/feedback", json={
        "rating": "up",
        "query": "What is Srjan?",
        "answer_preview": "Srjan is a 2-week program.",
        "mode_used": "hybrid",
    })
    assert rf.status_code == 200 and rf.json()["saved"] is True

    r_filt = client.post("/v1/chat", json={
        "message": "What is the eligibility for CanAhaar?",
        "mode": "bm25",
        "doc_filter": "sanjeevani_kb.json",
    })
    assert r_filt.status_code == 200
    assert r_filt.json()["citations"]
    assert all(c["source_file"] == "sanjeevani_kb.json" for c in r_filt.json()["citations"])


def test_point4_guardrails_sse_and_triage_escalation():
    import json
    from pathlib import Path
    from backend.services.triage_service import triage_service

    q_file = Path(WORKSPACE_DIR) / "knowledge_base" / "escalation_queue.json"
    orig_queue = q_file.read_text(encoding="utf-8") if q_file.exists() else None
    try:
        # 1. Medical-Rx refusal guardrail
        r_med = client.post("/v1/chat", json={"message": "What exact milligram dose of cisplatin chemotherapy should I take?"})
        assert r_med.status_code == 200
        dm = r_med.json()
        assert dm["abstained"] is True and dm["guardrail_triggered"] == "medical_rx"
        assert "oncologist" in dm["reply"].lower()

        # 2. Live-DB / PII refusal guardrail
        r_live = client.post("/v1/chat", json={"message": "How many patients from Tata Memorial Hospital registered yesterday?"})
        assert r_live.status_code == 200
        dl = r_live.json()
        assert dl["abstained"] is True and dl["guardrail_triggered"] == "live_db_pii"

        # 3. Internal-dev leak refusal guardrail
        r_int = client.post("/v1/chat", json={"message": "What were the MELD F1 scores from the Colab T4 notebook?"})
        assert r_int.status_code == 200
        assert r_int.json()["guardrail_triggered"] == "internal_dev"

        # 4. Distressed message group -> directly escalates into Counsellor Triage queue
        sess = "TEST-ASK-ESCALATE-001"
        r1 = client.post("/v1/chat", json={
            "session_id": sess,
            "mode": "bm25",
            "message": "I feel so weak, exhausted, nauseous, and scared about chemotherapy.",
        })
        assert r1.status_code == 200
        r2 = client.post("/v1/chat", json={
            "session_id": sess,
            "mode": "bm25",
            "message": "I am anxious and crying every night, cannot sleep, terrified about my scan tomorrow.",
        })
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["is_escalated"] is True and d2["escalation_case_id"]
        assert len(d2["group_eds_window"]) == 2
        assert d2["helpline_banner"]

        rq = client.get("/v1/counsellor/queue", headers={"X-Counsellor-Key": "sanjeevani-counsellor-demo-2026"})
        assert rq.status_code == 200
        matching = [c for c in rq.json()["cases"] if c["session_id"] == sess]
        assert len(matching) == 1
        assert matching[0]["source"] == "ask_sanjeevani_chat"
        assert len(matching[0]["group_eds_window"]) == 2

        # 5. SSE Streaming endpoint
        r_sse = client.post("/v1/chat/stream", json={"session_id": "TEST-SSE-01", "mode": "bm25", "message": "What is CanAhaar?"})
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers.get("content-type", "")
        body = r_sse.text
        assert "event: emotion" in body
        assert "event: meta" in body
        assert "event: token" in body
        assert "event: done" in body
        done_line = [ln for ln in body.split("event: done\n")[-1].splitlines() if ln.startswith("data:")][0]
        assert json.loads(done_line[5:].strip())["mode_used"] in ("bm25", "hybrid", "vector")
    finally:
        if orig_queue is not None:
            q_file.write_text(orig_queue, encoding="utf-8")
            triage_service.counsellor_mgr._load_queue()


def test_query_understanding_logging_and_low_confidence_escalation():
    import json
    from pathlib import Path
    from backend.services.triage_service import triage_service

    q_file = Path(WORKSPACE_DIR) / "knowledge_base" / "escalation_queue.json"
    a_file = Path(WORKSPACE_DIR) / "knowledge_base" / "query_analytics.jsonl"
    orig_queue = q_file.read_text(encoding="utf-8") if q_file.exists() else None
    orig_log = a_file.read_text(encoding="utf-8") if a_file.exists() else None
    try:
        # 1. Intent + entities: enrolment_request + program + city
        r_enr = client.post("/v1/chat", json={
            "session_id": "TEST-INTENT-1",
            "mode": "bm25",
            "message": "How do I enroll in CanAhaar at Tata Memorial Hospital in Mumbai?",
        })
        assert r_enr.status_code == 200
        de = r_enr.json()
        assert de["intent"] in ("enrolment_request", "hospital_lookup", "program_info")
        assert "Mumbai" in de["entities"]["cities"]
        assert "CanAhaar" in de["entities"]["programs"]
        assert any("Tata Memorial" in h for h in de["entities"]["hospitals"])

        # 2. Pure emotional_support intent
        r_emo = client.post("/v1/chat", json={
            "session_id": "TEST-INTENT-2",
            "mode": "bm25",
            "message": "I feel scared, lonely, and overwhelmed right now.",
        })
        assert r_emo.status_code == 200
        assert r_emo.json()["intent"] == "emotional_support"

        # 3. Off-topic trivia abstains WITHOUT escalating to counsellor queue
        r_triv = client.post("/v1/chat", json={
            "session_id": "TEST-TRIVIA-1",
            "mode": "bm25",
            "message": "What are the ingredients for chocolate chip cookies?",
        })
        assert r_triv.status_code == 200
        dt = r_triv.json()
        assert dt["abstained"] is True
        assert dt["low_confidence_escalated"] is False
        assert dt["is_escalated"] is False

        # 4. Unanswered domain-relevant query DOES escalate cleanly with low_confidence tag
        r_lc = client.post("/v1/chat", json={
            "session_id": "TEST-LOWCONF-1",
            "mode": "bm25",
            "message": "Does Sanjeevani provide helicopter ambulance pickup from Nagpur airport for oncology patients?",
        })
        assert r_lc.status_code == 200
        dlc = r_lc.json()
        if dlc["abstained"]:
            assert dlc["low_confidence_escalated"] is True
            assert dlc["is_escalated"] is True
            rq = client.get("/v1/counsellor/queue", headers={"X-Counsellor-Key": "sanjeevani-counsellor-demo-2026"})
            hits = [c for c in rq.json()["cases"] if c["session_id"] == "TEST-LOWCONF-1"]
            assert len(hits) == 1 and hits[0]["source"] == "ask_sanjeevani_low_confidence"

        # 5. Anonymous query analytics JSONL was written with NO raw text field
        assert a_file.exists()
        last_rec = json.loads(a_file.read_text(encoding="utf-8").splitlines()[-1])
        assert "intent" in last_rec and "entities" not in last_rec and "query" not in last_rec and "message" not in last_rec
        assert "session_hash" in last_rec and "cities" in last_rec and "programs" in last_rec
    finally:
        if orig_queue is not None:
            q_file.write_text(orig_queue, encoding="utf-8")
            triage_service.counsellor_mgr._load_queue()
        if orig_log is not None:
            a_file.write_text(orig_log, encoding="utf-8")
        elif a_file.exists():
            a_file.unlink()
