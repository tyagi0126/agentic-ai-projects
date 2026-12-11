"""Live view of the autonomous analyst team.

    streamlit run app.py

Start an investigation and watch the team work: every question, every snippet of code it runs (and its errors), the
reviewer's decisions, and the insights as they land. Ask your own question mid-run, or tell the team to wrap up.
"""

from __future__ import annotations

import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from analyst.data import scorecard
from analyst.models import Budget
from analyst.runner import DEFAULT_GOAL, Runner

load_dotenv()
st.set_page_config(page_title="Autonomous Data Analyst", page_icon="📊", layout="wide")

ICONS = {"start": "🚀", "profile": "🧾", "quality": "⚠️", "question": "❓", "select": "🎯", "code": "🐍", "code_error": "💥",
         "answer": "💬", "review": "🧐", "insight": "💡", "skip": "⏭️", "rejected": "🚫", "guard": "🛡️", "human": "🙋",
         "wrap_up": "⏱️", "done": "✅", "warning": "⚠️", "resume": "▶️", "error": "❌"}
Q_ICON = {"todo": "⏳", "analyzing": "🔄", "analyzed": "🧐", "done": "✅", "failed": "❌", "skipped": "⏭️"}
VERDICT = {"insight": "💡 insight", "drill_down": "⤵️ drill down", "dead_end": "⛔ dead end"}
SEV = {"high": ":red-badge[high]", "medium": ":orange-badge[medium]", "low": ":gray-badge[low]"}
HAS_KEY = any(os.getenv(k) for k in ("GROQ_API_KEY", "OPENAI_API_KEY")) or os.getenv("LLM_PROVIDER") == "ollama"


@st.cache_resource
def get_runner(demo: bool) -> Runner:
    if demo:
        from analyst.demo import demo_model

        return Runner(os.getenv("ANALYST_DEMO_DB", "data/demo_runs.db"), model_factory=demo_model)
    return Runner(os.getenv("ANALYST_DB", "data/runs.db"))


def figure(chart: dict) -> go.Figure:
    fig = go.Figure()
    series = chart["y"] if isinstance(chart["y"], dict) else {chart["title"] or "value": chart["y"]}
    for name, ys in series.items():
        fig.add_trace(go.Bar(x=chart["x"], y=ys, name=name) if chart["kind"] == "bar" else
                      go.Scatter(x=chart["x"], y=ys, name=name, mode="lines+markers"))
    fig.update_layout(title=chart["title"], height=300, margin=dict(l=10, r=10, t=40, b=10),
                      showlegend=len(series) > 1, barmode="group")
    return fig


def tree_dot(state) -> str:
    colour = {"insight": "#c8e6c9", "drill_down": "#fff59d", "dead_end": "#eeeeee"}
    lines = ['digraph { rankdir=LR; node [shape=box style="rounded,filled" fontsize=10 fontname="Helvetica"];',
             'goal [label="Goal" shape=ellipse fillcolor="#bbdefb"];']
    for q in state.questions:
        text = q.question.replace('"', "'")
        label = f"{q.id} · {q.verdict or q.status}\\n{text[:46]}{'…' if len(text) > 46 else ''}"
        fill = colour.get(q.verdict, "#ffcdd2" if q.status == "failed" else "#e3f2fd" if q.status == "analyzing" else "#fafafa")
        lines.append(f'{q.id} [label="{label}" fillcolor="{fill}"];')
        lines.append(f"{q.parent_id or ('human' if q.origin == 'human' else 'goal')} -> {q.id};")
        if q.origin == "human":
            lines.append('human [shape=note fillcolor="#e1bee7"];')
    for i in state.insights:
        lines.append(f'{i.id} [label="💡 {i.title[:50].replace(chr(34), chr(39))}…" shape=note fillcolor="#a5d6a7"]; {i.question_id} -> {i.id};')
    return "\n".join(lines) + "}"


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📊 New investigation")
    demo = st.toggle("Demo mode (offline, scripted agents)", value=not HAS_KEY or os.getenv("LLM_PROVIDER") == "demo",
                     help="Scripted agents, but real data, real code execution, and drill-downs decided from real results.")
    runner = get_runner(demo)
    with st.form("new"):
        goal = st.text_area("Goal", DEFAULT_GOAL, height=100)
        c1, c2 = st.columns(2)
        max_q = c1.slider("Max questions", 4, 20, 12)
        depth = c2.slider("Drill-down depth", 1, 4, 3)
        runs = st.slider("Code-run budget", 5, 80, 40)
        minutes = st.slider("Time limit (min)", 2, 30, 15)
        if st.form_submit_button("🚀 Start the team", type="primary", width="stretch") and goal.strip():
            st.session_state.run_id = runner.start(goal.strip(), Budget(max_questions=max_q, max_depth=depth, max_code_runs=runs,
                                                                        time_limit_s=minutes * 60))
    all_runs = runner.store.runs()
    if all_runs:
        labels = {r["run_id"]: f"{r['status']} · {r['run_id']}" for r in all_runs}
        ids = list(labels)
        cur = st.session_state.get("run_id")
        st.session_state.run_id = st.selectbox("Open run", ids, index=ids.index(cur) if cur in ids else 0, format_func=labels.get)
    st.caption("Dataset: 32k synthetic e-commerce orders (Dec 2025 – Nov 2026) with planted problems.")

st.title("Autonomous Data Analyst Team")
st.caption("Pydantic AI agents · strategist → analyst (writes & runs pandas in a sandbox) → reviewer (drills down, records insights) "
           "→ reporter · each result decides the next question")

run_id = st.session_state.get("run_id")
if not run_id:
    st.info("Start an investigation from the sidebar. In demo mode, the agents are scripted but the code is real: watch "
            "the team follow the data from a revenue dip down to its root cause.")
    st.stop()


# ----------------------------------------------------------------------------- live view
def render(run_id: str, polling: bool) -> None:
    s = runner.state(run_id)
    alive = runner.is_alive(run_id)
    if polling and not alive:
        st.rerun()
    status = "interrupted" if s.status == "running" and not alive else s.status
    st.markdown({"running": ":blue-badge[🔄 running]", "done": ":green-badge[✅ done]", "failed": ":red-badge[❌ failed]",
                 "interrupted": ":orange-badge[⏸️ interrupted]"}.get(status, status)
                + f" &nbsp; phase **{s.phase}** &nbsp; run `{run_id}`" + (f" &nbsp; · stopped because: *{s.wrap_up_reason}*" if s.wrap_up_reason else ""))
    b = s.budget
    cols = st.columns(6)
    cols[0].metric("Questions", f"{sum(q.status == 'done' for q in s.questions)}/{len(s.questions)}", help=f"limit {b.max_questions}")
    cols[1].metric("Drill-downs", sum(q.origin == "drill_down" for q in s.questions))
    cols[2].metric("Insights", len(s.insights))
    cols[3].metric("Code runs", f"{s.code_runs}/{b.max_code_runs}")
    cols[4].metric("LLM requests", s.llm_requests)
    last_t = s.events[-1].t if s.events else time.time()
    cols[5].metric("Elapsed", f"{(time.time() if alive else last_t) - s.started_at:.0f}s")

    if status in ("failed", "interrupted"):
        err = (runner.store.meta(run_id) or {}).get("error")
        st.warning(f"Run {status}" + (f": {err}" if err else "") + ". State is checkpointed after every step and code run.")
        if st.button("▶️ Resume from checkpoint", type="primary"):
            runner.resume(run_id)
            st.rerun()
    elif alive:
        with st.form(f"ask_{run_id}", clear_on_submit=True, border=False):
            c1, c2, c3 = st.columns([5, 1, 1])
            text = c1.text_input("Ask", label_visibility="collapsed", placeholder="Ask the team a question mid-run, e.g. Compare marketplace and web margins")
            if c2.form_submit_button("🙋 Ask", width="stretch") and text.strip():
                runner.ask(run_id, text.strip())
                st.toast("Queued with top priority; picked up before the next question.")
            if c3.form_submit_button("⏹️ Wrap up", width="stretch"):
                runner.wrap_up(run_id)
                st.toast("The team will finish the current step and write the report.")
        current = next((q for q in s.questions if q.status == "analyzing"), None)
        if current:
            st.info(f"🔄 **{current.id}**: {current.question}")

    t_live, t_tree, t_ins, t_work, t_report = st.tabs(
        ["📜 Live log", "🌳 Investigation tree", "💡 Insights", "🐍 Questions & code", "📝 Report"], key="view", on_change="rerun")
    with t_live:
        for e in reversed(s.events[-120:]):
            st.markdown(f"`{e.t - s.started_at:6.1f}s` {ICONS.get(e.kind, '•')} **{e.actor}** · {e.msg}")
    with t_tree:
        st.caption("Each node is a question; arrows show which result spawned which follow-up.")
        st.graphviz_chart(tree_dot(s), width="stretch")
    with t_ins:
        if s.insights and demo:
            card = scorecard([f"{i.title} {i.detail}" for i in s.insights])
            st.caption("Planted-problem scorecard (synthetic data only): " + " · ".join(
                f"{'✅' if c['found'] else '⬜'} {c['summary']}" for c in card))
        for i in sorted(s.insights, key=lambda i: {"high": 0, "medium": 1, "low": 2}.get(i.severity, 3)):
            with st.container(border=True):
                st.markdown(f"{SEV.get(i.severity, i.severity)} **{i.title}**  \n{i.detail}"
                            + (f"  \n👉 *{i.recommendation}*" if i.recommendation else "") + f"  \n<sub>from {i.question_id}</sub>",
                            unsafe_allow_html=True)
                if i.chart:
                    st.plotly_chart(figure(i.chart), width="stretch", key=f"chart_{i.id}")
        if not s.insights:
            st.caption("No insights yet.")
    with t_work:
        for q in s.questions:
            head = f"{Q_ICON.get(q.status, '')} {q.id} · {'  ' * q.depth}{q.question}" + (f" → {VERDICT.get(q.verdict, q.verdict)}" if q.verdict else "")
            with st.expander(head, expanded=q.status == "analyzing"):
                st.caption(f"origin: {q.origin}" + (f" · from {q.parent_id}" if q.parent_id else "") + f" · priority {q.priority} · depth {q.depth}"
                           + (f" · {q.note}" if q.note else ""))
                for n, r in enumerate(q.runs, 1):
                    st.markdown(f"**Run {n}** {'✅' if r.ok else '💥'} ({r.seconds:.2f}s)")
                    st.code(r.code, language="python")
                    st.code(r.output[:1500], language="text")
                if q.analysis:
                    a = q.analysis
                    st.markdown(f"**Answer** ({a.confidence} confidence): {a.answer}")
                    if a.key_numbers:
                        st.dataframe(pd.DataFrame([a.key_numbers]), hide_index=True)
                    if a.caveats:
                        st.caption("Caveats: " + "; ".join(a.caveats))
                if q.review:
                    st.markdown(f"**Reviewer:** {q.review}")
    with t_report:
        if s.report:
            st.download_button("⬇️ Download report (.md)", s.report, file_name=f"analysis_{run_id}.md")
            st.markdown(s.report)
        else:
            st.caption("The reporter writes the report when the investigation ends.")
            if s.profile:
                st.code(s.profile, language="text")


polling = runner.is_alive(run_id)
st.fragment(run_every="1.5s" if polling else None)(render)(run_id, polling)
