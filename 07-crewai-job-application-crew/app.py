"""Streamlit UI for the CrewAI job-application crew.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from job_crew.config import make_llm  # noqa: E402
from job_crew.crew import run_crew  # noqa: E402

load_dotenv()
DATA = Path(__file__).parent / "data"
STEPS = {"analyst": "🔍 JD Analyst", "matcher": "⚖️ Resume Matcher", "tailor": "✂️ Resume Tailor", "writer": "✍️ Cover-Letter Writer"}

st.set_page_config(page_title="Job Application Crew", page_icon="🧑‍💼", layout="wide")
st.title("🧑‍💼 Job Application Crew")
st.caption("CrewAI · 4 role-based agents · Pydantic-typed outputs · truthfulness guardrails · deterministic ATS score")


def read_upload(upload) -> str:
    if upload.name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(upload).pages)
    return upload.getvalue().decode("utf-8", errors="ignore")


left, right = st.columns(2)
with left:
    jd = st.text_area("Job description", value=(DATA / "sample_job.md").read_text(), height=360)
with right:
    upload = st.file_uploader("Resume (PDF, Markdown or text)", type=["pdf", "md", "txt"])
    resume = read_upload(upload) if upload else (DATA / "sample_resume.md").read_text()
    resume = st.text_area("Resume text (editable)", value=resume, height=290)

if st.button("Run the crew", type="primary", disabled=not (jd.strip() and resume.strip())):
    try:
        llm = make_llm()
    except Exception as exc:
        st.error(str(exc))
        st.stop()
    progress = st.progress(0, text="Crew is working…")
    finished: list[str] = []

    def on_done(agent: str) -> None:
        finished.append(agent)
        progress.progress(len(finished) / len(STEPS), text=f"{STEPS[agent]} finished")

    try:
        with st.spinner("Agents are collaborating… (4 sequential tasks)"):
            st.session_state.kit = run_crew(llm, jd, resume, on_task_done=on_done)
    except Exception as exc:
        st.error(f"Crew failed: {exc}")
        st.stop()

kit = st.session_state.get("kit")
if kit:
    m, r, t = kit.match, kit.requirements, kit.resume
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Match score (LLM)", f"{m.match_score}/100")
    c2.metric("ATS coverage before", f"{kit.ats_before}%")
    c3.metric("ATS coverage after", f"{kit.ats_after}%", delta=f"{kit.ats_after - kit.ats_before:+.1f} pts")
    c4.metric("Missing skills", len(m.missing_skills))

    match_tab, resume_tab, letter_tab, req_tab = st.tabs(["⚖️ Match", "✂️ Tailored resume", "✍️ Cover letter", "🔍 Requirements"])
    with match_tab:
        st.info(m.verdict)
        a, b = st.columns(2)
        a.markdown("**Matched**\n" + "\n".join(f"- ✅ {s}" for s in m.matched_skills))
        b.markdown("**Missing (never claimed in outputs)**\n" + "\n".join(f"- ❌ {s}" for s in m.missing_skills))
        if m.evidence:
            st.dataframe(pd.DataFrame([e.model_dump() for e in m.evidence]), width="stretch", hide_index=True)
        if m.risks:
            st.markdown("**Likely interview probes**\n" + "\n".join(f"- {x}" for x in m.risks))
    with resume_tab:
        st.subheader(t.headline)
        st.write(t.summary)
        for b in t.bullets:
            with st.container(border=True):
                st.markdown(f"**{b.tailored}**")
                st.caption(f"Original: {b.original}" + (f" · keywords: {', '.join(b.keywords_added)}" if b.keywords_added else ""))
        st.markdown("**Skills:** " + ", ".join(t.skills_section))
        if kit.ats_missing_after:
            st.caption("ATS keywords still not covered: " + ", ".join(kit.ats_missing_after))
    with letter_tab:
        st.markdown(kit.cover_letter)
    with req_tab:
        st.json(r.model_dump())
    st.download_button("⬇️ Download application kit (Markdown)", kit.to_markdown(), file_name="application_kit.md")
