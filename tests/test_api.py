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