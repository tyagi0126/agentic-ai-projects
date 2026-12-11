"""Streamlit UI for GraphRAG on Neo4j.

    docker compose up -d        # Neo4j
    streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from graphrag.agent import build_agent
from graphrag.embeddings import FastEmbedEmbeddings
from graphrag.extract import ingest_documents
from graphrag.ingest import get_store
from graphrag.llm import get_chat_model

load_dotenv()
DATA_DIR = Path(__file__).parent / "data"
TYPE_COLORS = {"Person": "#e45756", "Organization": "#4c78a8", "Product": "#54a24b", "Technology": "#f58518",
               "Location": "#b279a2", "Event": "#9d755d", "Concept": "#72b7b2", None: "#bab0ac"}

st.set_page_config(page_title="GraphRAG · Neo4j", page_icon="🕸️", layout="wide")


@st.cache_resource
def resources():
    store = get_store()
    store.verify()
    return store, FastEmbedEmbeddings()


try:
    store, embeddings = resources()
except Exception as exc:
    st.error(f"Cannot connect to Neo4j ({exc}). Start it with `docker compose up -d` and check NEO4J_* in .env.")
    st.stop()

try:
    llm = get_chat_model()
except Exception as exc:
    st.error(f"Could not initialise the LLM: {exc}. Copy `.env.example` to `.env` and add your API key.")
    st.stop()

with st.sidebar:
    st.header("🕸️ GraphRAG")
    stats = store.stats()
    c1, c2 = st.columns(2)
    c1.metric("Entities", stats.get("entities", 0))
    c2.metric("Relations", stats.get("relations", 0))
    c1.metric("Chunks", stats.get("chunks", 0))
    c2.metric("Documents", stats.get("documents", 0))

    st.subheader("Build the graph")
    uploads = st.file_uploader("Add .md / .txt documents", type=["md", "txt"], accept_multiple_files=True)
    if st.button("Ingest sample docs" if not uploads else "Ingest uploads", type="primary"):
        with tempfile.TemporaryDirectory() as tmp, st.status("Extracting entities & relations with the LLM…") as status:
            if uploads:
                paths = []
                for f in uploads:
                    p = Path(tmp) / Path(f.name).name
                    p.write_bytes(f.getvalue())
                    paths.append(p)
            else:
                paths = sorted(DATA_DIR.glob("*.md"))
            totals = ingest_documents(paths, store, llm, embeddings, on_progress=st.write)
            status.update(label=f"Ingested {totals}", state="complete")
        st.rerun()
    if st.button("Clear graph"):
        store.clear()
        st.rerun()

st.title("GraphRAG: knowledge graph + vectors on Neo4j")
st.caption("LangGraph agent: route → entity linking → Text-to-Cypher (read-only guard, self-repair) and/or vector search with graph expansion → cited answer")

# A radio instead of st.tabs: hidden tabs render at zero width, which breaks the graph canvas.
view = st.radio("View", ["💬 Ask", "🔭 Explore graph"], horizontal=True, label_visibility="collapsed")

if view == "💬 Ask":
    examples = [
        "Which products are built by teams led by people who previously worked at Orbital Systems?",
        "Who founded Nimbus Labs and what did the company acquire?",
        "Which technologies does the Nimbus Guard team use?",
        "Summarise Nimbus Labs' 2026 strategy.",
    ]
    cols = st.columns(2)
    for i, ex in enumerate(examples):
        if cols[i % 2].button(ex, width="stretch"):
            st.session_state.q = ex
    question = st.text_input("Question", key="q")
    if question:
        if not stats.get("entities"):
            st.warning("The graph is empty. Click **Ingest sample docs** in the sidebar first.")
            st.stop()
        agent = build_agent(llm, store, embeddings)
        final: dict = {}
        with st.status("Agent working…", expanded=True) as status:
            for update in agent.stream({"question": question}, stream_mode="updates"):
                for node, delta in update.items():
                    for step in delta.get("trace", []):
                        st.write(f"**{node}** — {step}")
                    final.update({k: v for k, v in delta.items() if k != "trace"})
            status.update(label=f"Done · route: {final.get('route')}", state="complete", expanded=False)
        st.markdown(final.get("answer", ""))
        left, right = st.columns(2)
        with left:
            if final.get("cypher"):
                st.markdown("**Cypher**")
                st.code(final["cypher"], language="cypher")
            if final.get("graph_rows"):
                st.dataframe(pd.DataFrame(final["graph_rows"]), width="stretch")
        with right:
            for p in final.get("passages", []):
                with st.expander(f"📄 {p['document']} · score {p['score']:.3f}"):
                    st.write(p["text"])
                    if p.get("facts"):
                        st.caption("Graph facts: " + "; ".join(p["facts"]))

else:
    edges = store.edges(limit=400)
    if not edges:
        st.info("The graph is empty.")
    else:
        from pyvis.network import Network

        net = Network(height="620px", width="100%", directed=True, bgcolor="#ffffff", cdn_resources="remote")
        for e in edges:
            for name, typ in ((e["source"], e["source_type"]), (e["target"], e["target_type"])):
                net.add_node(name, label=name, title=typ, color=TYPE_COLORS.get(typ, TYPE_COLORS[None]))
            net.add_edge(e["source"], e["target"], label=e["rel"], arrows="to")
        # Settle the layout before first paint, then fit everything into view.
        net.set_options('{"physics": {"solver": "forceAtlas2Based", "stabilization": {"iterations": 300, "fit": true}}, '
                        '"edges": {"font": {"size": 10, "align": "middle"}, "smooth": false}}')
        components.html(net.generate_html(), height=640)
        st.dataframe(pd.DataFrame(edges), width="stretch")
