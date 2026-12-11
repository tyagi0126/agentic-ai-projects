"""Tests run the real MCP server in-memory (client ⇄ server over memory streams) with a scripted LLM."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.shared.memory import create_connected_server_and_client_session

from copilot.agent import build_copilot
from ops_server.data import seed
from ops_server.server import create_server


class ToolCallingFake(GenericFakeChatModel):
    """GenericFakeChatModel that accepts bind_tools (it just replays scripted messages)."""

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@pytest.fixture
def server(tmp_path):
    db = seed(tmp_path / "ops.db")
    return create_server(db), db


async def test_server_exposes_tools_resources_prompts(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp) as session:
        tools = {t.name: t for t in (await session.list_tools()).tools}
        assert {"list_services", "get_service_metrics", "get_recent_deployments", "search_incidents",
                "search_runbooks", "get_runbook", "create_incident"} <= set(tools)
        assert tools["list_services"].annotations.readOnlyHint is True
        assert tools["create_incident"].annotations.readOnlyHint is False

        res = await session.call_tool("list_services", {})
        services = {s["name"]: s for s in res.structuredContent["result"]}
        assert json.loads(res.content[0].text)["name"]  # also returned as text content for older clients
        assert services["payments-api"]["health"] == "degraded"
        assert services["auth-service"]["health"] == "healthy"

        templates = (await session.list_resource_templates()).resourceTemplates
        assert templates[0].uriTemplate == "runbook://{slug}"
        runbook = await session.read_resource("runbook://payments-rollback")
        assert "deployctl rollback" in runbook.contents[0].text

        prompt = await session.get_prompt("triage", {"service": "payments-api"})
        assert "payments-api" in prompt.messages[0].content.text


async def test_unknown_service_is_a_tool_error_not_a_crash(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp) as session:
        res = await session.call_tool("get_service_metrics", {"service": "nope"})
        assert res.isError and "Known services" in res.content[0].text


async def test_metrics_show_the_incident_after_the_deploy(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp) as session:
        metrics = (await session.call_tool("get_service_metrics", {"service": "payments-api", "hours": 6})).structuredContent["result"]
        deploys = (await session.call_tool("get_recent_deployments", {"service": "payments-api", "limit": 1})).structuredContent["result"]
    assert len(metrics) == 6
    assert metrics[-1]["error_rate"] > 5 and metrics[0]["error_rate"] < 1
    assert deploys[0]["version"] == "v2.14.0" and "DB_POOL_SIZE" in deploys[0]["notes"]


async def test_agent_investigates_through_mcp_tools(server):
    mcp, _ = server
    async with create_connected_server_and_client_session(mcp) as session:
        tools = await load_mcp_tools(session)
        model = ToolCallingFake(messages=iter([
            call("list_services", {}, "c1"),
            call("get_recent_deployments", {"service": "payments-api", "limit": 1}, "c2"),
            AIMessage(content="payments-api is degraded since v2.14.0, which cut DB_POOL_SIZE to 10."),
        ]))
        agent = build_copilot(model, tools, InMemorySaver())
        out = await agent.ainvoke({"messages": [("user", "Is anything broken?")]}, {"configurable": {"thread_id": "t1"}})

    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_msgs] == ["list_services", "get_recent_deployments"]
    assert "degraded" in str(tool_msgs[0].content) and "v2.14.0" in str(tool_msgs[1].content)
    assert out["messages"][-1].content.startswith("payments-api is degraded")


@pytest.mark.parametrize("decision, expect_ticket", [("approve", True), ("reject", False)])
async def test_write_tool_requires_human_approval(server, decision, expect_ticket):
    mcp, db = server
    args = {"service": "payments-api", "severity": "SEV2", "title": "Errors after v2.14.0", "summary": "Error rate 8%"}
    async with create_connected_server_and_client_session(mcp) as session:
        tools = await load_mcp_tools(session)
        model = ToolCallingFake(messages=iter([call("create_incident", args, "w1"), AIMessage(content="Done.")]))
        agent = build_copilot(model, tools, InMemorySaver())
        cfg = {"configurable": {"thread_id": f"t-{decision}"}}

        paused = await agent.ainvoke({"messages": [("user", "Open a SEV2 for payments")]}, cfg)
        request = paused["__interrupt__"][0].value
        assert request["action_requests"][0]["name"] == "create_incident"
        assert _open_incidents(db) == 0  # nothing written while waiting for a human

        await agent.ainvoke(Command(resume={"decisions": [{"type": decision}]}), cfg)
    assert _open_incidents(db) == (1 if expect_ticket else 0)


def _open_incidents(db) -> int:
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT COUNT(*) FROM incidents WHERE status = 'open'").fetchone()[0]
    finally:
        con.close()
