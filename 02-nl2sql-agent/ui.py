"""Streamlit front-end for the NL2SQL FastAPI service.

Run the API first (uvicorn api:app), then:  streamlit run ui.py
"""

from __future__ import annotations

import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = os.getenv("NL2SQL_API_URL", "http://localhost:8000")

st.set_page_config(page_title="NL2SQL Agent", page_icon="🗄️", layout="wide")
st.title("🗄️ Talk to your database")
st.caption("LangGraph agent: schema linking → SQL generation → sqlglot safety guard → read-only execution → self-repair → answer")


@st.cache_data(ttl=300)
def fetch(path: str):
    return httpx.get(f"{API_URL}{path}", timeout=10).json()


try:
    examples = fetch("/examples")
    schema = fetch("/schema")
except httpx.HTTPError:
    st.error(f"Cannot reach the API at {API_URL}. Start it with `uvicorn api:app --reload`.")
    st.stop()

with st.sidebar:
    st.subheader("Schema")
    st.code(schema["ddl"], language="sql")


def auto_chart(df: pd.DataFrame):
    """Heuristic chart choice: time series → line, category + number → bar."""
    if df.empty or len(df.columns) < 2 or len(df) > 100:
        return None
    x, numeric = df.columns[0], [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        return None
    if any(k in x.lower() for k in ("month", "date", "year", "week", "day")):
        return px.line(df, x=x, y=numeric, markers=True)
    return px.bar(df, x=x, y=numeric[0])


cols = st.columns(3)
for i, ex in enumerate(examples):
    if cols[i % 3].button(ex, width="stretch"):
        st.session_state.question = ex

question = st.text_input("Ask a question about customers, products, orders or revenue", key="question")

if question:
    with st.spinner("Agent working…"):
        try:
            resp = httpx.post(f"{API_URL}/query", json={"question": question}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    st.markdown(f"### {data['answer']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", data["row_count"])
    m2.metric("SQL attempts", data["attempts"])
    m3.metric("Query time", f"{data['elapsed_ms'] or 0:.1f} ms")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Generated SQL**")
        st.code(data["sql"] or "-- none", language="sql")
        with st.expander("Agent trace"):
            for step in data["trace"]:
                st.markdown(f"- {step}")
    with right:
        df = pd.DataFrame(data["rows"], columns=data["columns"])
        fig = auto_chart(df)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
    st.dataframe(df, width="stretch")
