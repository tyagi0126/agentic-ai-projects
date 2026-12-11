"""Streamlit chat UI for the MCP Ops Copilot, with human approval for write actions.

    python -m ops_server.server --http     # terminal 1: MCP server on :8765
    streamlit run app.py                   # terminal 2
"""

from __future__ import annotations

import asyncio
import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from copilot.agent import build_copilot, load_ops_tools, mcp_connection
from copilot.llm import get_chat_model

load_dotenv()
st.set_page_config(page_title="MCP Ops Copilot", page_icon="🛠️", layout="wide")

ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("checkpointer", InMemorySaver())
ss.setdefault("chat", [])        # rendered transcript: list of (role, markdown)
ss.setdefault("pending", None)   # HITL request waiting for a decision


async def run(payload) -> list[tuple[str, str]]:
    """Run the agent until it finishes or pauses. Returns new transcript entries."""
    tools = await load_ops_tools()
    agent = build_copilot(get_chat_model(), tools, ss.checkpointer)
    cfg = {"configurable": {"thread_id": ss.thread_id}}
    entries: list[tuple[str, str]] = []
    async for update in agent.astream(payload, cfg, stream_mode="updates"):
        for node, delta in update.items():
            if node == "__interrupt__":
                ss.pending = delta[0].value
                continue
            for msg in (delta or {}).get("messages", []):
                if isinstance(msg, AIMessage):
                    for tc in msg.tool_calls:
                        entries.append(("tool", f"🔧 **{tc['name']}**(`{json.dumps(tc['args'])}`)"))
                    if msg.content and not msg.tool_calls:
                        entries.append(("assistant", str(msg.content)))
                elif isinstance(msg, ToolMessage):
                    entries.append(("tool_result", str(msg.content)[:3000]))
    return entries


def render(role: str, text: str) -> None:
    if role == "tool":
        st.markdown(text)
    elif role == "tool_result":
        with st.expander("tool result", expanded=False):
            st.code(text, language="json")
    else:
        with st.chat_message(role):
            st.markdown(text)


with st.sidebar:
    st.header("🛠️ MCP Ops Copilot")
    conn = mcp_connection()
    st.caption(f"MCP server: `{conn.get('url') or ' '.join([conn['command'], *conn['args']])}`")
    try:
        tools = asyncio.run(load_ops_tools())
        st.success(f"Connected · {len(tools)} tools discovered")
        for t in tools:
            st.markdown(f"- `{t.name}`")
    except Exception as exc:
        st.error(f"Cannot reach the MCP server: {exc}\n\nStart it with `python -m ops_server.server --http`.")
        st.stop()
    if st.button("New conversation"):
        for key in ("thread_id", "checkpointer", "chat", "pending"):
            ss.pop(key, None)
        st.rerun()
    st.markdown("**Try**")
    for q in ["Is anything degraded right now?", "Why is payments-api failing? Check deployments and runbooks.",
              "Open a SEV2 incident for payments-api with your findings."]:
        st.caption(f"• {q}")

st.title("Ops Copilot")
st.caption("A LangChain agent whose tools are discovered from an MCP server. Write actions need your approval (LangGraph interrupt).")

for role, text in ss.chat:
    render(role, text)

if ss.pending:
    action = ss.pending["action_requests"][0]
    with st.container(border=True):
        st.warning(f"**Approval needed:** the copilot wants to call `{action['name']}`")
        st.json(action["args"])
        c1, c2 = st.columns(2)
        decision = "approve" if c1.button("✅ Approve", type="primary") else "reject" if c2.button("❌ Reject") else None
    if decision:
        ss.pending = None
        ss.chat.append(("user", f"*{decision}d `{action['name']}`*"))
        with st.spinner("Resuming…"):
            ss.chat += asyncio.run(run(Command(resume={"decisions": [{"type": decision}]})))
        st.rerun()

if prompt := st.chat_input("Ask about service health, deployments, incidents…", disabled=bool(ss.pending)):
    ss.chat.append(("user", prompt))
    render("user", prompt)
    with st.spinner("Investigating with MCP tools…"):
        try:
            ss.chat += asyncio.run(run({"messages": [("user", prompt)]}))
        except Exception as exc:
            ss.chat.append(("assistant", f"⚠️ Agent error: {exc}"))
    st.rerun()
