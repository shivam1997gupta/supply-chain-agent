"""Memory: follow-up questions see earlier turns; SQLite checkpoints persist."""

import os
import sqlite3

os.environ["SCAI_FAKE"] = "1"

from langgraph.checkpoint.sqlite import SqliteSaver

import app.agents.text2sql as t2s
from app.graph_fake import build_graph, run_config
from app.state import format_history, new_turn


class _FakeLLM:
    """Captures the prompt and returns a fixed SQL query."""
    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages[-1].content)
        return type("R", (), {"content": "SELECT 1"})()


def test_followup_prompt_includes_history(monkeypatch):
    fake = _FakeLLM()
    monkeypatch.setattr(t2s, "get_llm", lambda: fake)
    state = {"question": "what about the North region?",
             "history": [{"question": "revenue by region",
                          "sql": "SELECT region, SUM(revenue) FROM sales GROUP BY region",
                          "answer": "South is highest"}]}
    t2s._generate_sql(state["question"], "schema", "ctx",
                      history=format_history(state))
    assert "Earlier in this conversation" in fake.prompts[0]
    assert "revenue by region" in fake.prompts[0]


def test_sqlite_checkpoints_survive_a_new_graph(tmp_path):
    db = str(tmp_path / "ckpt.sqlite")
    g1 = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    g1.invoke(new_turn("how many suppliers are there"), run_config("t1"))

    # a brand-new graph object (like an API restart) reading the same file
    g2 = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    hist = g2.get_state(run_config("t1")).values["history"]
    assert hist[0]["question"] == "how many suppliers are there"
