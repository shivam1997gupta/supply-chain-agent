"""
FastAPI service — turns the agent graph into a callable HTTP API.

This is what makes the project a *system* rather than a script: anything that
can make an HTTP request (a web UI, another service, curl) can now ask the
supply-chain agent a question and get structured JSON back.

Endpoints:
  GET  /health        -> liveness check
  POST /ask  {question, thread_id?} -> runs the graph, returns answer + sql +
                        chart info + thread_id (pass it back for follow-ups)
  GET  /history/{thread_id}         -> the conversation memory for a thread
  GET  /chart         -> returns the most recently rendered chart image

Run the server:
  uvicorn app.api:api --reload
Then POST to it:
  curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
       -d '{"question": "which products are at risk of stockout"}'

Set SCAI_FAKE=1 to run against the no-LLM fake graph (handy for demos):
  SCAI_FAKE=1 uvicorn app.api:api --reload
"""

import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Pick which graph to serve: real (LLM) or fake (no key). One switch, whole app.
if os.getenv("SCAI_FAKE") == "1":
    from app.graph_fake import app as graph_app, run_config
else:
    from app.graph import app as graph_app, run_config
from app.state import new_turn


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm: load the embedding model at startup, BEFORE any request arrives,
    # so the first user doesn't eat the cold-start load. In a scaled deployment
    # every replica warms itself on boot this way. (Skip in fake mode — no LLM
    # path, so no retriever is needed.)
    if os.getenv("SCAI_FAKE") != "1":
        from app.rag.retriever import get_retriever
        get_retriever()
    yield


api = FastAPI(title="Supply Chain Agent API", version="1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    # Omit for a new conversation; send back the returned id for follow-ups.
    thread_id: str | None = None


class AskResponse(BaseModel):
    thread_id: str
    question: str
    answer: str | None = None
    sql: str | None = None
    chart_path: str | None = None
    workers_used: list[str] = []


@api.get("/health")
def health():
    return {"status": "ok"}


@api.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    thread_id = req.thread_id or str(uuid.uuid4())
    # run the whole agent graph on the question, inside this conversation thread
    try:
        result = graph_app.invoke(new_turn(req.question), run_config(thread_id))
    except Exception as e:
        # Transient errors are retried inside the graph (see RetryPolicy); if we
        # still land here the failure is real. Return a clean 503 instead of a
        # raw 500 stack trace so callers get a usable signal. Rate-limit/quota
        # errors surface here once retries are exhausted.
        msg = str(e).lower()
        if any(m in msg for m in ["429", "rate", "resource_exhausted", "quota"]):
            raise HTTPException(
                status_code=503,
                detail="LLM rate limit or quota reached — please retry shortly.",
            )
        raise HTTPException(status_code=500, detail=f"agent error: {e}")
    return AskResponse(
        thread_id=thread_id,
        question=result["question"],
        answer=result.get("answer"),
        sql=result.get("sql"),
        chart_path=result.get("chart_path"),
        workers_used=result.get("completed", []),
    )


@api.get("/history/{thread_id}")
def history(thread_id: str):
    snapshot = graph_app.get_state(run_config(thread_id))
    turns = (snapshot.values or {}).get("history", [])
    if not turns:
        raise HTTPException(status_code=404, detail="unknown thread_id")
    return {"thread_id": thread_id, "turns": turns}


@api.get("/chart")
def chart():
    path = os.path.join(os.path.dirname(__file__), "..", "charts", "chart.png")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="no chart has been generated yet")
    return FileResponse(path, media_type="image/png")
