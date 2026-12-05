"""
MCP server — exposes the supply-chain agent's tools over the Model Context Protocol.

MCP is an open standard for connecting LLM apps/agents to tools and data. Instead
of wiring our SQL tool into one specific app, we publish it ONCE as an MCP server;
any MCP-compatible client (Claude Desktop, Cursor, VS Code, another LangGraph
agent...) can then discover and call it.

What this server exposes:
  Tools
    get_schema()          -> table/column description of the database
    run_sql(query)        -> runs a READ-ONLY query (same guardrails as the agent)
    ask_agent(question)   -> runs the full multi-agent graph end to end
  Resources
    schema://supply-chain -> the schema, as a readable resource

Guardrails carried over from the agent (least privilege):
  - read-only DB connection (sqlite mode=ro) + SELECT/WITH-only check
  - row cap (MAX_ROWS) with a truncation flag
  - only the first MAX_RETURN_ROWS rows are returned to the client

Run (stdio transport — what desktop MCP clients launch):
    python -m app.mcp_server
Run over HTTP (Streamable HTTP transport, endpoint /mcp):
    python -m app.mcp_server --http --port 8001
Inspect interactively:
    mcp dev app/mcp_server.py

Requires the MCP Python SDK v2 (`mcp>=2`), where FastMCP is named MCPServer.
"""

import argparse
import os
import uuid

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations
from pydantic import BaseModel

from app.db import MAX_ROWS, get_schema_text, run_query

MAX_RETURN_ROWS = 50   # keep tool responses small enough for an LLM context

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)

# Typed outputs: returning Pydantic models gives each tool an OUTPUT SCHEMA, so
# clients receive validated structured JSON, not just a text blob.
class SqlResult(BaseModel):
    columns: list[str]
    rows: list[list]
    rows_returned: int
    truncated: bool
    row_cap: int


class AgentAnswer(BaseModel):
    thread_id: str
    answer: str | None
    sql: str | None
    workers_used: list[str]
    chart_path: str | None


mcp = MCPServer(
    name="supply-chain-agent",
    instructions=(
        "Tools for a supply-chain analytics database (products, suppliers, "
        "warehouses, inventory, sales, purchase orders). Call get_schema first, "
        "then run_sql with a single read-only SELECT. Use ask_agent for a full "
        "natural-language answer from the multi-agent system."
    ),
)


@mcp.tool(annotations=READ_ONLY)
def get_schema() -> str:
    """Return every table in the supply-chain database with its columns and types."""
    return get_schema_text()


@mcp.tool(annotations=READ_ONLY)
def run_sql(query: str) -> SqlResult:
    """Run a single read-only SQL query (SELECT or WITH ... SELECT) on the
    supply-chain SQLite database and return the result rows.

    Only the first 50 rows are returned; `truncated` is true when the query
    produced more rows than the server cap.
    """
    columns, rows, truncated = run_query(query)   # raises ValueError on non-SELECT
    shown = rows[:MAX_RETURN_ROWS]
    return SqlResult(
        columns=columns,
        rows=[list(r) for r in shown],
        rows_returned=len(shown),
        truncated=truncated or len(rows) > MAX_RETURN_ROWS,
        row_cap=MAX_ROWS,
    )


@mcp.tool(annotations=READ_ONLY)
def ask_agent(question: str, thread_id: str | None = None) -> AgentAnswer:
    """Ask the multi-agent supply-chain assistant a question in plain English.
    It writes and runs SQL, optionally charts the result, and summarizes it.
    Pass the returned thread_id back to ask follow-up questions."""
    if not question.strip():
        raise ValueError("question must not be empty")
    # import lazily: the graph pulls in the LLM + retriever, which the plain
    # SQL tools don't need
    if os.getenv("SCAI_FAKE") == "1":
        from app.graph_fake import app as graph_app, run_config
    else:
        from app.graph import app as graph_app, run_config
    from app.state import new_turn
    thread_id = thread_id or str(uuid.uuid4())
    result = graph_app.invoke(new_turn(question), run_config(thread_id))
    return AgentAnswer(
        thread_id=thread_id,
        answer=result.get("answer"),
        sql=result.get("sql"),
        workers_used=result.get("completed", []),
        chart_path=result.get("chart_path"),
    )


@mcp.resource("schema://supply-chain", mime_type="text/plain",
              description="Tables and columns of the supply-chain database")
def schema_resource() -> str:
    return get_schema_text()


def main():
    parser = argparse.ArgumentParser(description="Supply-chain MCP server")
    parser.add_argument("--http", action="store_true",
                        help="serve Streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.http:
        mcp.run("streamable-http", host=args.host, port=args.port)
    else:
        mcp.run()   # stdio


if __name__ == "__main__":
    main()
