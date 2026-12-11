"""Streamlit UI: watch an AutoGen team research a topic and write a cited report.

Run:  streamlit run app.py
"""

from __future__ import annotations

import asyncio

import streamlit as st
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import BaseChatMessage, ToolCallExecutionEvent, ToolCallRequestEvent
from dotenv import load_dotenv

from research_team.config import make_model_client
from research_team.team import build_team, final_report

load_dotenv()

AVATARS = {"user": "🧑", "planner": "🗺️", "researcher": "🔎", "writer": "✍️", "critic": "🧐"}

st.set_page_config(page_title="AutoGen Research Team", page_icon="🤝", layout="wide")
st.title("🤝 Multi-agent research team")
st.caption("AutoGen AgentChat · SelectorGroupChat with Planner → Researcher (Wikipedia + arXiv tools) → Writer ⇄ Critic")

with st.sidebar:
    st.subheader("Settings")
    max_messages = st.slider("Max messages (safety stop)", 8, 40, 24)
    st.markdown(
        "**How it works**\n"
        "1. *Planner* splits the topic into sub-questions\n"
        "2. *Researcher* calls search tools and writes cited notes\n"
        "3. *Writer* drafts a Markdown report\n"
        "4. *Critic* approves or sends it back (`REVISE` / `NEEDS_RESEARCH`)"
    )

topic = st.text_input("Research topic", placeholder="e.g. Agentic RAG vs. classic RAG: techniques and evaluation")


async def run_team(task: str, feed) -> list:
    team = build_team(make_model_client(), max_messages=max_messages)
    messages: list = []
    async for item in team.run_stream(task=task):
        if isinstance(item, TaskResult):
            feed.caption(f"⏹️ Stopped: {item.stop_reason}")
            break
        messages.append(item)
        if isinstance(item, ToolCallRequestEvent):
            for call in item.content:
                feed.markdown(f"🔧 `researcher` calls **{call.name}**(`{call.arguments}`)")
        elif isinstance(item, ToolCallExecutionEvent):
            with feed.expander("Tool output"):
                for res in item.content:
                    st.text(res.content[:3000])
        elif isinstance(item, BaseChatMessage):
            if item.source == "user":
                continue
            with feed.chat_message(item.source, avatar=AVATARS.get(item.source)):
                st.markdown(f"**{item.source.title()}**")
                st.markdown(item.to_text())
    return messages


if st.button("Run research", type="primary", disabled=not topic):
    feed = st.container()
    try:
        messages = asyncio.run(run_team(topic, feed))
    except Exception as exc:
        st.error(f"Run failed: {exc}")
        st.stop()
    report = final_report(messages)
    if report:
        st.divider()
        st.subheader("📄 Final report")
        st.markdown(report)
        st.download_button("Download report.md", report, file_name="report.md", mime="text/markdown")
