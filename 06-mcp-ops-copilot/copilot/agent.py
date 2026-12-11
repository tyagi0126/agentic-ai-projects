"""Ops Copilot: a LangChain/LangGraph tool-calling agent whose tools come from an MCP server.

The agent hard-codes no tools. It discovers them at runtime from the MCP server
(over streamable HTTP or stdio), so the same server could serve Claude Desktop, an IDE, or this app.
Write actions are gated by human-in-the-loop middleware: the graph pauses (LangGraph
interrupt) until a person approves or rejects the tool call.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.base import BaseCheckpointSaver

PROJECT_DIR = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = """You are Ops Copilot, an SRE assistant for an e-commerce platform.
Investigate with your tools before answering. Never guess numbers: cite the metrics, deployments,
incidents and runbooks you looked at (with versions, timestamps and incident IDs).

When a service is degraded:
1. check its metrics, 2. correlate with recent deployments (read the change notes),
3. search similar past incidents, 4. read the relevant runbook, 5. recommend concrete mitigation steps.
Only call create_incident when the user asks for it or the impact is clearly ongoing on a tier-1 service.
Put the evidence in the summary. A human will approve or reject that action.
Format answers in Markdown with short sections: Findings, Likely cause, Recommended actions."""

WRITE_TOOLS = {"create_incident"}


def mcp_connection() -> dict:
    if os.getenv("MCP_TRANSPORT", "http").lower() == "stdio":
        return {"transport": "stdio", "command": sys.executable, "args": ["-m", "ops_server.server"], "cwd": str(PROJECT_DIR)}
    return {"transport": "streamable_http", "url": os.getenv("MCP_URL", "http://127.0.0.1:8765/mcp")}


async def load_ops_tools() -> list[BaseTool]:
    client = MultiServerMCPClient({"ops": mcp_connection()})
    return await client.get_tools()


def build_copilot(model: BaseChatModel, tools: list[BaseTool], checkpointer: BaseCheckpointSaver):
    """A checkpointer is required: an interrupt for approval must persist the paused graph state."""
    return create_agent(
        model,
        tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on={name: {"allowed_decisions": ["approve", "reject"]} for name in WRITE_TOOLS},
                description_prefix="The copilot wants to perform a write action",
            )
        ],
        checkpointer=checkpointer,
    )
