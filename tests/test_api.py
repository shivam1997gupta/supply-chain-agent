import os
os.environ["SCAI_FAKE"] = "1"   # use the no-LLM fake graph: no API key needed

from fastapi.testclient import TestClient
from app.api import api

client = TestClient(api)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_empty_question_rejected():
    r = client.post("/ask", json={"question": "   "})
    assert r.status_code == 400


def test_compound_question_runs_all_three_workers():
    # The fake supervisor routes this to sql -> visualize -> summarize
    q = "show revenue by region and tell me which is highest"
    r = client.post("/ask", json={"question": q})
    assert r.status_code == 200
    body = r.json()
    assert body["question"] == q
    assert body["workers_used"] == ["sql", "visualize", "summarize"]
    assert body["sql"].lower().startswith("select")
    assert body["answer"]


def test_count_question_skips_chart():
    # "how many" needs SQL + summary, but no chart
    r = client.post("/ask", json={"question": "how many suppliers are there"})
    assert r.status_code == 200
    assert r.json()["workers_used"] == ["sql", "summarize"]

def test_thread_memory_across_turns():
    # first turn creates a thread; a follow-up on the same thread sees history
    r1 = client.post("/ask", json={"question": "how many suppliers are there"}).json()
    tid = r1["thread_id"]
    r2 = client.post("/ask", json={"question": "and how many warehouses?",
                                   "thread_id": tid}).json()
    assert r2["thread_id"] == tid
    # per-turn state is reset: the second turn ran its own workers
    assert r2["workers_used"] == ["sql", "summarize"]
    hist = client.get(f"/history/{tid}").json()["turns"]
    assert [t["question"] for t in hist] == ["how many suppliers are there",
                                            "and how many warehouses?"]


def test_unknown_thread_history_404():
    assert client.get("/history/does-not-exist").status_code == 404
