"""Offline tests: each agent gets a scripted ReplayChatCompletionClient."""

import httpx
import pytest
from autogen_agentchat.messages import TextMessage, ToolCallExecutionEvent, ToolCallRequestEvent
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, ModelFamily, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient

from research_team import tools
from research_team.team import build_team, final_report, workflow_selector

INFO = {"vision": False, "function_calling": True, "json_output": True, "structured_output": False, "family": ModelFamily.UNKNOWN}


def replay(*responses):
    return ReplayChatCompletionClient(list(responses), model_info=INFO)


def msg(source: str, content: str) -> TextMessage:
    return TextMessage(source=source, content=content)


def test_selector_enforces_workflow():
    assert workflow_selector([msg("user", "topic")]) == "planner"
    assert workflow_selector([msg("user", "t"), msg("planner", "plan")]) == "researcher"
    assert workflow_selector([msg("researcher", "notes")]) == "writer"
    assert workflow_selector([msg("writer", "draft")]) == "critic"
    assert workflow_selector([msg("critic", "1. add citations\nREVISE")]) == "writer"
    assert workflow_selector([msg("critic", "missing 2024 data\nNEEDS_RESEARCH")]) == "researcher"
    assert workflow_selector([msg("critic", "hmm")]) is None  # ambiguous → LLM selector decides


async def test_team_revises_then_approves():
    team = build_team(
        replay(),  # selector LLM is never consulted: selector_func covers every step
        agent_clients={
            "planner": replay("1. What is RAG? 2. Recent advances?"),
            "researcher": replay("- RAG grounds LLMs in documents (https://en.wikipedia.org/wiki/RAG)"),
            "writer": replay("# RAG\nDraft without citations", "# RAG\nRevised draft [1]\n## References\n1. https://en.wikipedia.org/wiki/RAG"),
            "critic": replay("1. Add citations\nREVISE", "Citations present. APPROVED"),
        },
        use_tools=False,
    )
    result = await team.run(task="Research retrieval-augmented generation")
    speakers = [m.source for m in result.messages if isinstance(m, TextMessage)]
    assert speakers == ["user", "planner", "researcher", "writer", "critic", "writer", "critic"]
    assert "APPROVED" in result.stop_reason or "APPROVED" in result.messages[-1].to_text()
    assert final_report(result.messages).startswith("# RAG\nRevised draft [1]")


async def test_researcher_calls_tool(monkeypatch):
    async def fake_get(url, params=None):
        if "w/api.php" in url:
            return httpx.Response(200, json={"query": {"search": [{"title": "Retrieval-augmented generation"}]}}, request=httpx.Request("GET", url))
        return httpx.Response(200, json={"extract": "RAG is a technique…", "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/RAG"}}}, request=httpx.Request("GET", url))

    monkeypatch.setattr(tools, "_http_get", fake_get)
    tool_call = CreateResult(
        finish_reason="function_calls",
        content=[FunctionCall(id="call_1", name="search_wikipedia", arguments='{"query": "RAG"}')],
        usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
        cached=False,
    )
    team = build_team(
        replay(),
        agent_clients={
            "planner": replay("Search Wikipedia for RAG"),
            "researcher": replay(tool_call, "- RAG is a technique… (https://en.wikipedia.org/wiki/RAG)"),
            "writer": replay("# Report [1]"),
            "critic": replay("APPROVED"),
        },
    )
    result = await team.run(task="RAG")
    assert any(isinstance(m, ToolCallRequestEvent) for m in result.messages)
    executions = [m for m in result.messages if isinstance(m, ToolCallExecutionEvent)]
    assert "RAG is a technique" in executions[0].content[0].content
    assert final_report(result.messages) == "# Report [1]"


async def test_arxiv_parser(monkeypatch):
    atom = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>http://arxiv.org/abs/1234.5678</id><title>Agentic   RAG</title><published>2025-01-02T00:00:00Z</published>
      <summary>We study agents.</summary><author><name>A. Author</name></author></entry></feed>"""

    async def fake_get(url, params=None):
        return httpx.Response(200, text=atom, request=httpx.Request("GET", url))

    monkeypatch.setattr(tools, "_http_get", fake_get)
    out = await tools.search_arxiv("agentic rag")
    assert "### Agentic RAG" in out and "2025-01-02" in out and "A. Author" in out


async def test_tool_errors_are_returned_not_raised(monkeypatch):
    async def boom(url, params=None):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(tools, "_http_get", boom)
    assert "failed" in await tools.search_wikipedia("x")
