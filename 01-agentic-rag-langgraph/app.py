"""Streamlit UI for the self-correcting Agentic RAG assistant.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.graph import build_graph
from rag.ingest import FastEmbedEmbeddings, build_retriever, load_directory, load_file
from rag.llm import DEFAULT_MODELS, get_chat_model

load_dotenv()
DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Agentic RAG · LangGraph", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embeddings():
    return FastEmbedEmbeddings()


@st.cache_resource(show_spinner="Indexing documents…")
def get_retriever(uploaded: tuple[tuple[str, bytes], ...]):
    docs = load_directory(DATA_DIR)
    with tempfile.TemporaryDirectory() as tmp:
        for name, content in uploaded:
            path = Path(tmp) / name
            path.write_bytes(content)
            docs.extend(load_file(path, display_name=name))
    return build_retriever(docs, embeddings=get_embeddings()), sorted({d.metadata["source"] for d in docs})


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🧭 Agentic RAG")
    provider = os.getenv("LLM_PROVIDER", "groq")
    st.caption(f"LLM: **{provider}** · `{os.getenv('LLM_MODEL') or DEFAULT_MODELS.get(provider)}`")
    st.caption("Retrieval: FAISS (bge-small) + BM25 → Reciprocal Rank Fusion")
    files = st.file_uploader("Add documents", type=["pdf", "md", "txt"], accept_multiple_files=True)
    uploaded = tuple((f.name, f.getvalue()) for f in files or [])
    retriever, sources = get_retriever(uploaded)
    st.markdown("**Knowledge base**")
    for s in sources:
        st.markdown(f"- {s}")
    if st.button("Clear chat"):
        st.session_state.messages = []
    st.divider()
    st.markdown("**Try asking**")
    for q in [
        "How many days of annual leave can I carry forward?",
        "What does error NI-429 mean?",
        "Can I use public wifi when working remotely?",
        "And what about personal devices?",
        "What is the CEO's favourite colour?",
    ]:
        st.caption(f"• {q}")

st.title("Self-correcting Agentic RAG")
st.caption("LangGraph agent that routes, retrieves, grades evidence, rewrites queries, and checks its own answers for hallucinations.")

try:
    llm = get_chat_model()
except Exception as exc:  # missing key / bad provider
    st.error(f"Could not initialise the LLM: {exc}. Copy `.env.example` to `.env` and add your API key.")
    st.stop()

graph = build_graph(llm, retriever, topics=", ".join(sources))

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask about HR policy, security standards or the product…"):
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        final: dict = {}
        with st.status("Agent is thinking…", expanded=True) as status:
            try:
                # stream_mode="updates" yields {node_name: state_delta} after every node.
                for update in graph.stream({"question": question, "chat_history": history}, stream_mode="updates"):
                    for node, delta in update.items():
                        for step in delta.get("steps", []):
                            st.write(f"**{node}** — {step}")
                        final.update({k: v for k, v in delta.items() if k != "steps"})
            except Exception as exc:
                status.update(label="Failed", state="error")
                st.error(f"LLM call failed: {exc}")
                st.stop()
            badge = "✅ grounded" if final.get("grounded", True) else "⚠️ could not fully verify"
            status.update(label=f"Done · {badge}", state="complete", expanded=False)

        answer = final.get("answer", "")
        st.markdown(answer)
        if final.get("documents"):
            with st.expander(f"Sources ({len(final['documents'])})"):
                for i, d in enumerate(final["documents"], 1):
                    st.markdown(f"**[{i}] {d.metadata.get('source')}** · RRF {d.metadata.get('rrf_score')}")
                    st.caption(d.page_content[:600])
    st.session_state.messages.append({"role": "assistant", "content": answer})
