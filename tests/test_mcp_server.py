"""Tests for the MCP server, using the SDK's in-process client (no network)."""

import asyncio
import os

os.environ["SCAI_FAKE"] = "1"   # ask_agent uses the no-LLM fake graph

from mcp import Client

from app.mcp_server import mcp


def run(coro):
    return asyncio.run(coro)


async def _list_tools():
    async with Client(mcp) as client:
        return await client.list_tools()


async def _call(name, args):
    async with Client(mcp) as client:
        return await client.call_tool(name, args)


def test_tools_are_listed_and_read_only():
    tools = {t.name: t for t in run(_list_tools()).tools}
    assert {"get_schema", "run_sql", "ask_agent"} <= set(tools)
    for t in tools.values():
        assert t.annotations.read_only_hint is True


def test_run_sql_returns_rows():
    res = run(_call("run_sql", {"query": "SELECT COUNT(*) AS n FROM suppliers"}))
    assert not res.is_error
    data = res.structured_content
    assert data["columns"] == ["n"]
    assert data["rows"][0][0] > 0


def test_run_sql_blocks_writes():
    res = run(_call("run_sql", {"query": "DELETE FROM suppliers"}))
    assert res.is_error


def test_run_sql_caps_rows():
    q = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x < 500) "
         "SELECT x FROM n")
    data = run(_call("run_sql", {"query": q})).structured_content
    assert data["rows_returned"] == 50
    assert data["truncated"] is True


def test_ask_agent_runs_graph():
    data = run(_call("ask_agent", {"question": "how many suppliers are there"})).structured_content
    assert data["workers_used"] == ["sql", "summarize"]
