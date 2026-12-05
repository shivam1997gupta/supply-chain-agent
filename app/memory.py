"""
Checkpointer factory — gives the graph persistent, per-conversation memory.

A LangGraph checkpointer saves the graph state after every step, keyed by a
`thread_id`. Calling the graph again with the same thread_id continues that
conversation (follow-up questions work), and a crashed run can resume from the
last saved step.

  CHECKPOINT_DB unset -> InMemorySaver  (fast; lost on restart; fine for dev/tests)
  CHECKPOINT_DB=path  -> SqliteSaver    (survives restarts on one machine)

In a horizontally scaled deployment every replica must share memory, so you'd
swap in PostgresSaver (langgraph-checkpoint-postgres) pointed at a managed DB.
"""

import os
import sqlite3

from langgraph.checkpoint.memory import InMemorySaver


def get_checkpointer():
    path = os.getenv("CHECKPOINT_DB")
    if not path:
        return InMemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn)
