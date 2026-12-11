"""Streamlit dashboard for eval runs: metrics vs thresholds, run-over-run comparison, failure drill-down.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
THRESHOLDS = json.loads((ROOT / "thresholds.json").read_text())

st.set_page_config(page_title="LLM Eval Dashboard", page_icon="📏", layout="wide")
st.title("📏 LLM evaluation dashboard")
st.caption("Golden datasets · retrieval metrics · execution accuracy · LLM-as-judge · regression gates")

runs = []
for path in sorted(RESULTS.glob("*.json")):
    try:
        runs.append(json.loads(path.read_text()) | {"_file": path.name})
    except json.JSONDecodeError:
        continue
if not runs:
    st.info("No runs yet. Try `python -m evals.run --suite rag --mode retrieval` (no API key needed).")
    st.stop()

suite = st.sidebar.radio("Suite", sorted({r["suite"] for r in runs}))
suite_runs = sorted((r for r in runs if r["suite"] == suite), key=lambda r: r["timestamp"])
labels = {f"{r['run_id']} · {r['mode']} · {r['config'].get('model')}": r for r in suite_runs}
picked = st.sidebar.selectbox("Run", list(labels)[::-1])
run = labels[picked]
thresholds = THRESHOLDS.get(suite, {})

gate = run.get("gate", {})
(st.success if gate.get("passed") else st.error)(
    "Gate passed ✅" if gate.get("passed") else "Gate failed ❌: " + "; ".join(gate.get("failures", []))
)

cols = st.columns(min(4, len(run["metrics"])) or 1)
for i, (name, value) in enumerate(run["metrics"].items()):
    limit = thresholds.get(name)
    ok = value is None or limit is None or (value <= limit if name.endswith("latency_ms_p95") else value >= limit)
    cols[i % len(cols)].metric(name, "–" if value is None else value, delta=None if limit is None else f"threshold {limit}",
                               delta_color="normal" if ok else "inverse")

if len(suite_runs) > 1:
    st.subheader("Trend across runs")
    trend = pd.DataFrame([{"run": r["run_id"], "metric": k, "value": v} for r in suite_runs for k, v in r["metrics"].items()
                          if v is not None and not k.endswith("latency_ms_p95")])
    if not trend.empty:
        st.plotly_chart(px.line(trend, x="run", y="value", color="metric", markers=True), width="stretch")

st.subheader("Examples")
df = pd.DataFrame(run["examples"])
show_failures = st.toggle("Only failures", value=False)
if show_failures:
    fail_cols = [c for c in ("hit@k", "exec_match", "fact_recall", "abstention_correct") if c in df]
    mask = pd.Series(False, index=df.index)
    for c in fail_cols:
        mask |= df[c] == 0
    if "error" in df:
        mask |= df["error"].notna()
    df = df[mask]
st.dataframe(df, width="stretch", hide_index=True)

with st.expander("Raw run JSON"):
    st.json(run)
