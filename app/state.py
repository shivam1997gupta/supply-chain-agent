"""
The shared state for the supply-chain agent graph.

Everything the graph knows flows through this one object. Two fields power the
supervisor LOOP:

  next       - the supervisor's decision of which worker runs next
               ("sql" | "visualize" | "summarize" | "FINISH")
  completed  - which workers have already run IN THIS TURN. It uses a REDUCER:
               when a node returns {"completed": ["sql"]}, LangGraph APPENDS it
               to the existing list instead of replacing it. That accumulation
               is how the supervisor remembers what's been done across loop
               iterations. Passing None RESETS it (used at the start of a turn).

Conversation memory (checkpointing):
  With a checkpointer, state is saved per thread_id and survives across calls.
  `history` keeps one compact record per finished turn, so follow-ups like
  "what about the North region?" can be resolved. Per-turn fields (sql, rows,
  answer, chart...) are cleared at the start of each new turn by new_turn().
"""

import operator
from typing import Annotated, Optional, TypedDict


def add_or_reset(old: list | None, new: list | None) -> list:
    """Reducer: append new items; a None update resets the list to empty."""
    if new is None:
        return []
    return (old or []) + new


class AgentState(TypedDict, total=False):
    # --- input ---
    question: str

    # --- supervisor loop control ---
    next: Optional[str]                        # who runs next / FINISH
    completed: Annotated[list, add_or_reset]   # workers finished in THIS turn

    # --- conversation memory (persisted by the checkpointer) ---
    history: Annotated[list, operator.add]     # [{question, sql, answer}, ...]

    # --- produced by the workers (per turn) ---
    schema: Optional[str]
    sql: Optional[str]
    rows: Optional[list]
    sql_attempts: Optional[int]   # how many tries the SQL agent needed (self-correction)
    chart_spec: Optional[dict]
    chart_path: Optional[str]
    answer: Optional[str]
    rows_truncated: Optional[bool]


HISTORY_TURNS_IN_PROMPT = 3   # how many previous turns the SQL agent sees


def new_turn(question: str) -> dict:
    """Graph input for a new question on a (possibly existing) thread.
    Clears per-turn fields so nothing leaks from the previous answer;
    `history` is NOT cleared - that's the memory."""
    return {
        "question": question,
        "completed": None,          # reducer resets the list
        "next": None, "sql": None, "rows": None, "sql_attempts": None,
        "chart_spec": None, "chart_path": None, "answer": None,
        "rows_truncated": None,
    }


def record_turn(state: AgentState) -> list:
    """One compact history entry for the turn that is finishing."""
    return [{
        "question": state.get("question"),
        "sql": state.get("sql"),
        "answer": state.get("answer"),
    }]


def format_history(state: AgentState) -> str:
    """Recent turns as a prompt block ('' if this is the first turn)."""
    turns = (state.get("history") or [])[-HISTORY_TURNS_IN_PROMPT:]
    if not turns:
        return ""
    lines = []
    for t in turns:
        lines.append(f"- Q: {t.get('question')}\n  SQL: {t.get('sql')}")
    return "\n".join(lines)
