"""Streamlit front-end for the Document Intelligence API.

Run the API first (uvicorn api:app), then:  streamlit run ui.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("DOCINTEL_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Document Intelligence", page_icon="📚", layout="wide")
st.title("📚 Document Intelligence")
st.caption("LlamaIndex · cited Q&A · whole-document summaries · LLM query routing · multi-document comparison")

MODES = {
    "auto": "🧭 Auto: an LLM router picks Q&A or summary",
    "qa": "🎯 Q&A with citations (top-k retrieval)",
    "summary": "📝 Summary over every chunk (tree summarize)",
    "compare": "⚖️ Compare documents (sub-question decomposition)",
}

try:
    documents: dict[str, int] = httpx.get(f"{API_URL}/documents", timeout=60).json()
except httpx.HTTPError:
    st.error(f"Cannot reach the API at {API_URL}. Start it with `uvicorn api:app --reload`.")
    st.stop()

with st.sidebar:
    st.subheader("Documents")
    uploads = st.file_uploader("Upload PDF / Markdown / text", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if uploads and st.button("Index uploads", type="primary"):
        with st.spinner("Parsing, chunking and embedding…"):
            r = httpx.post(f"{API_URL}/documents", files=[("files", (f.name, f.getvalue())) for f in uploads], timeout=300)
        if r.status_code == 200:
            st.success(f"Indexed {', '.join(r.json()['ingested'])}")
            st.rerun()
        else:
            st.error(r.json().get("detail"))
    for name, chunks in documents.items():
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"📄 **{name}**  \n<small>{chunks} chunks</small>", unsafe_allow_html=True)
        if c2.button("🗑️", key=f"del-{name}", help=f"Delete {name}"):
            httpx.delete(f"{API_URL}/documents/{name}", timeout=30)
            st.rerun()

mode = st.radio("Mode", list(MODES), format_func=MODES.get, horizontal=True)
c1, c2 = st.columns([3, 1])
selected = c1.multiselect("Restrict to documents (optional)", list(documents))
top_k = c2.slider("Top-k chunks", 1, 10, 5)

samples = {
    "auto": "What is the backup retention period at Acme?",
    "qa": "How quickly does Zenith respond to critical issues?",
    "summary": "Summarize the key commitments in these agreements.",
    "compare": "Compare the uptime guarantees, service credits and termination notice of Acme and Zenith.",
}
question = st.text_area("Question", value=samples[mode], height=80)

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Thinking…"):
        try:
            r = httpx.post(
                f"{API_URL}/query",
                json={"question": question, "mode": mode, "top_k": top_k, "file_names": selected or None},
                timeout=300,
            )
            r.raise_for_status()
            res = r.json()
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    st.markdown(f"**Route:** `{res['mode']}`")
    if res["sub_questions"]:
        st.markdown("**Sub-questions the engine generated**")
        for q in res["sub_questions"]:
            st.markdown(f"- {q}")
    st.markdown("### Answer")
    st.markdown(res["answer"])
    if res["sources"]:
        st.markdown("### Sources")
        for i, s in enumerate(res["sources"], 1):
            page = f" · page {s['page']}" if s["page"] else ""
            score = f" · score {s['score']}" if s["score"] is not None else ""
            with st.expander(f"[{i}] {s['file_name']}{page}{score}"):
                st.text(s["text"])
