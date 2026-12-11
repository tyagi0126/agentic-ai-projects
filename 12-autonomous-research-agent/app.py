"""Live mission control for the autonomous research agent.

    streamlit run app.py

Start a run, then watch it work: the timeline, the plan (as it is rewritten), and the evolving draft refresh every 2 s.
Steer it mid-run, or tell it to wrap up. Runs are checkpointed, so an interrupted run can be resumed from where it stopped.
"""

from __future__ import annotations

import os
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from research_agent.models import Budget
from research_agent.runner import Runner

load_dotenv()
st.set_page_config(page_title="Autonomous Research Agent", page_icon="🔬", layout="wide")

ICONS = {"plan": "🗺️", "select": "🎯", "tool": "🔎", "tool_error": "⚠️", "findings": "📌", "leads": "🧵",
         "task_added": "➕", "task_dropped": "✂️", "reprioritized": "↕️", "rejected": "🚫", "reasoning": "💭",
         "draft_ready": "📝", "draft": "📝", "critique": "🧐", "human": "🙋", "wrap_up": "⏱️", "guard": "🛡️",
         "done": "✅", "warning": "⚠️", "info": "ℹ️", "start": "🚀"}
STATUS = {"todo": "⏳ todo", "doing": "🔄 doing", "done": "✅ done", "dropped": "✂️ dropped"}
HAS_KEY = any(os.getenv(k) for k in ("GROQ_API_KEY", "OPENAI_API_KEY")) or os.getenv("LLM_PROVIDER") == "ollama"


@st.cache_resource
def get_runner(demo: bool) -> Runner:
    if demo:
        os.environ["LLM_PROVIDER"] = "demo"
        return Runner(os.getenv("RESEARCH_DEMO_DB", "data/demo_runs.db"))
    return Runner(os.getenv("RESEARCH_DB", "data/runs.db"))


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🔬 New research run")
    demo = st.toggle("Demo mode (offline, scripted model)", value=not HAS_KEY or os.getenv("LLM_PROVIDER") == "demo",
                     help="Runs the real graph with a scripted model and fake sources. Needs no API key.")
    runner = get_runner(demo)
    with st.form("new_run"):
        goal = st.text_area("Research goal", "How close are solid-state batteries to mass-market electric cars?", height=90)
        guidance = st.text_input("Initial guidance (optional)", placeholder="e.g. prefer peer-reviewed sources")
        c1, c2 = st.columns(2)
        steps = c1.slider("Research steps", 3, 15, 7)
        depth = c2.slider("Follow-up depth", 1, 3, 2)
        minutes = st.slider("Time limit (min)", 2, 30, 10)
        if st.form_submit_button("🚀 Start autonomous run", type="primary", width="stretch") and goal.strip():
            st.session_state.run_id = runner.start(goal.strip(), Budget(max_research_steps=steps, max_depth=depth,
                                                                        time_limit_s=minutes * 60), guidance.strip())
    runs = runner.store.runs()
    if runs:
        st.subheader("Runs")
        labels = {r["run_id"]: f"{r['status']} · {r['goal'][:40]}" for r in runs}
        ids = list(labels)
        current = st.session_state.get("run_id")
        st.session_state.run_id = st.selectbox("Open run", ids, index=ids.index(current) if current in ids else 0,
                                               format_func=labels.get)

st.title("Autonomous Research Agent")
st.caption("LangGraph · plans, researches, reflects on its own findings and rewrites its plan mid-run · "
           "drafts, self-critiques and researches the gaps · steerable · checkpointed and resumable")

run_id = st.session_state.get("run_id")
if not run_id:
    st.info("Start a run from the sidebar. In demo mode it runs offline with a scripted model, so you can watch every "
            "dynamic path (follow-ups, drops, mid-run draft, critic gaps, steering) without an API key.")
    st.stop()


# ----------------------------------------------------------------------------- live view
def lineage_dot(plan: list[dict]) -> str:
    colour = {"done": "#c8e6c9", "doing": "#fff59d", "todo": "#eeeeee", "dropped": "#ffcdd2"}
    lines = ['digraph { rankdir=LR; node [shape=box style="rounded,filled" fontsize=10 fontname="Helvetica"];',
             'goal [label="Goal" shape=ellipse fillcolor="#bbdefb"];']
    for t in plan:
        q = t["question"].replace('"', "'")
        label = f"{t['id']} p{t['priority']}\\n{q[:42]}{'…' if len(q) > 42 else ''}"
        lines.append(f'{t["id"]} [label="{label}" fillcolor="{colour.get(t["status"], "#eee")}"];')
        origin = t["origin"]
        if origin.startswith("followup:"):
            lines.append(f'{origin.split(":")[1]} -> {t["id"]} [label="follow-up" fontsize=8];')
        elif origin in ("critic", "human"):
            lines.append(f'{origin} [shape=note fillcolor="#e1bee7"]; {origin} -> {t["id"]};')
        else:
            lines.append(f"goal -> {t['id']};")
    return "\n".join(lines) + "}"


def render(run_id: str, polling: bool) -> None:
    s = runner.state(run_id)
    meta = runner.store.run(run_id) or {}
    alive = runner.is_alive(run_id)
    status = meta.get("status", "?")
    if status == "running" and not alive:
        status = "interrupted"
    if polling and not alive:  # the run just ended: rerun the whole app once so the fragment stops polling
        st.rerun()
    b = s.get("budget") or {}
    plan = s.get("plan") or []

    st.subheader(s.get("goal", meta.get("goal", "")))
    st.markdown({"running": ":blue-badge[🔄 running]", "done": ":green-badge[✅ done]", "failed": ":red-badge[❌ failed]",
                 "interrupted": ":orange-badge[⏸️ interrupted]", "stopped": ":gray-badge[⏹️ stopped]"}.get(status, status)
                + f" &nbsp; run `{run_id}`" + (f" &nbsp; · wrap-up reason: *{s['wrap_up_reason']}*" if s.get("wrap_up_reason") else ""))
    cols = st.columns(7)
    cols[0].metric("Research steps", f"{s.get('research_steps', 0)}/{b.get('max_research_steps', '?')}")
    cols[1].metric("Tasks done", f"{sum(t['status'] == 'done' for t in plan)}/{len(plan)}")
    cols[2].metric("Added mid-run", sum(t["origin"] != "initial" for t in plan))
    cols[3].metric("Findings", len(s.get("findings", [])))
    cols[4].metric("Draft", f"v{s.get('draft_version', 0)}")
    cols[5].metric("LLM calls", s.get("llm_calls", 0))
    cols[6].metric("Elapsed", f"{(time.time() if alive else (s.get('events') or [{'t': time.time()}])[-1]['t']) - s.get('started_at', time.time()):.0f}s")

    if status in ("failed", "interrupted"):
        st.warning(f"Run {status}" + (f": {meta['error']}" if meta.get("error") else " (the app restarted while it was running)")
                   + ". Its progress is checkpointed after every step, so it can continue from there.")
        if st.button("▶️ Resume from last checkpoint", type="primary"):
            runner.resume(run_id)
            st.rerun()
    elif alive:
        with st.form(f"steer_{run_id}", clear_on_submit=True, border=False):
            c1, c2, c3 = st.columns([5, 1, 1])
            steer = c1.text_input("Steer the agent (read at its next reflection)", label_visibility="collapsed",
                                  placeholder="Steer it mid-run, e.g. Focus on European manufacturers")
            if c2.form_submit_button("🙋 Send steer", width="stretch") and steer.strip():
                runner.steer(run_id, steer.strip())
                st.toast("Sent. The agent will read it at its next reflection.")
            if c3.form_submit_button("⏹️ Wrap up now", width="stretch"):
                runner.wrap_up(run_id)
                st.toast("Asked the agent to stop researching and write the report.")

    current = next((t for t in plan if t["status"] == "doing"), None)
    if alive and current:
        st.info(f"🔄 Researching **{current['id']}**: {current['question']}")

    t_live, t_plan, t_draft, t_find = st.tabs(["📜 Live timeline", "🗺️ Plan & lineage", "📝 Draft / report", "📌 Findings & sources"],
                                               key="view", on_change="rerun")  # keyed, so the 2 s refresh keeps your tab
    with t_live:
        events = s.get("events", [])
        start = s.get("started_at", 0)
        for e in reversed(events[-80:]):
            st.markdown(f"`{e['t'] - start:6.1f}s` {ICONS.get(e['kind'], '•')} **{e['node']}** · {e['msg']}")
    with t_plan:
        if plan:
            df = pd.DataFrame([{"id": t["id"], "status": STATUS.get(t["status"], t["status"]), "p": t["priority"],
                                "origin": t["origin"], "depth": t["depth"], "question": t["question"],
                                "answer / note": t["summary"]} for t in plan])
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("Lineage: which output created which task (follow-ups, critic gaps, human steering).")
            st.graphviz_chart(lineage_dot(plan), width="stretch")
    with t_draft:
        if s.get("report"):
            st.download_button("⬇️ Download report (.md)", s["report"], file_name=f"report_{run_id}.md")
            st.markdown(s["report"])
        elif s.get("draft"):
            crit = s.get("critique") or {}
            st.caption(f"Intermediate draft v{s['draft_version']}"
                       + (f" · critic score {crit.get('score')}/10 → {crit.get('verdict')}" if crit else ""))
            st.markdown(s["draft"])
        else:
            st.caption("No draft yet. The agent writes one mid-run when the reflector judges the evidence sufficient.")
    with t_find:
        findings = s.get("findings", [])
        if findings:
            refs = {u: v["n"] for u, v in (s.get("sources") or {}).items()}
            st.dataframe(pd.DataFrame([{"task": f["task_id"], "claim": f["claim"], "confidence": f["confidence"],
                                        "surprising": "⚡" if f["surprising"] else "", "source": f"[{refs.get(f['source_url'], '?')}]",
                                        "url": f["source_url"]} for f in findings]), hide_index=True, width="stretch")
        for src in sorted((s.get("sources") or {}).values(), key=lambda x: x["n"]):
            st.markdown(f"[{src['n']}] {src['kind']} · [{src['title']}]({src['url']})")


polling = runner.is_alive(run_id)
st.fragment(run_every="2s" if polling else None)(render)(run_id, polling)
