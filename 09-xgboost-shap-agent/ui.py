"""Streamlit front end. It talks to the FastAPI service over HTTP, the way a real client would.

Run:  uvicorn api:app   then   streamlit run ui.py
"""

from __future__ import annotations

import os

import plotly.graph_objects as go
import requests
import streamlit as st

API = os.getenv("CHURN_API_URL", "http://localhost:8000")
CATEGORIES = {
    "contract": ["month-to-month", "one-year", "two-year"],
    "internet_service": ["fiber", "dsl", "none"],
    "payment_method": ["electronic_check", "credit_card", "bank_transfer", "upi"],
    "tech_support": ["yes", "no"],
    "paperless_billing": ["yes", "no"],
}

st.set_page_config(page_title="Churn Intelligence", page_icon="📉", layout="wide")


def api(method: str, path: str, **kw):
    r = requests.request(method, f"{API}{path}", timeout=120, **kw)
    if not r.ok:
        raise RuntimeError(r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text)
    return r.json()


try:
    health = api("GET", "/health")
except Exception as e:  # noqa: BLE001
    st.error(f"API not reachable at {API}. Start it with `uvicorn api:app`. ({e})")
    st.stop()

st.title("📉 Churn Intelligence: XGBoost + SHAP + an analyst agent")
m = health["metrics"]
c = st.columns(5)
c[0].metric("ROC-AUC (test)", m["roc_auc"])
c[1].metric("PR-AUC (test)", m["pr_auc"])
c[2].metric("F1 @ threshold", m["f1"])
c[3].metric("Decision threshold", m["threshold"])
c[4].metric("Base churn rate", f"{100 * m['base_churn_rate']:.1f}%")

view = st.radio("View", ["🔎 Customer explorer", "🚨 At-risk list", "🌍 Global drivers", "🤖 Ask the analyst"], horizontal=True,
                label_visibility="collapsed")


def waterfall(exp: dict, top: int = 8) -> go.Figure:
    contribs = exp["contributions"][:top]
    rest = sum(x["shap_log_odds"] for x in exp["contributions"][top:])
    labels = [f"{x['feature']} = {x['value']}" for x in contribs] + (["other features"] if exp["contributions"][top:] else [])
    values = [x["shap_log_odds"] for x in contribs] + ([rest] if exp["contributions"][top:] else [])
    fig = go.Figure(go.Waterfall(orientation="h", y=labels[::-1], x=values[::-1], measure=["relative"] * len(values),
                                 increasing={"marker": {"color": "#d62728"}}, decreasing={"marker": {"color": "#2ca02c"}}))
    fig.update_layout(height=40 * len(values) + 120, margin=dict(l=10, r=10, t=40, b=10),
                      title="SHAP contributions (log-odds): red raises churn risk, green lowers it", xaxis_title="log-odds")
    return fig


if view == "🔎 Customer explorer":
    default = st.session_state.get("cid", "C04296")
    cid = st.text_input("Customer ID", default).strip().upper()
    try:
        profile, exp = api("GET", f"/customers/{cid}"), api("GET", f"/explain/{cid}")
    except RuntimeError as e:
        st.warning(str(e))
        st.stop()
    left, right = st.columns([1, 2])
    with left:
        badge = {"high": "🔴", "medium": "🟠", "low": "🟢"}[exp["risk"]]
        st.metric("Churn probability", f"{100 * exp['probability']:.1f}%", f"{badge} {exp['risk']} risk", delta_color="off")
        st.caption(f"Population base rate (SHAP expected value): {100 * exp['base_probability']:.1f}%")
        st.json(profile, expanded=False)
    with right:
        st.plotly_chart(waterfall(exp), width="stretch")

    st.subheader("What-if: test a retention offer")
    cols = st.columns(len(CATEGORIES) + 1)
    changes = {}
    for col, (feat, options) in zip(cols, CATEGORIES.items()):
        value = col.selectbox(feat, options, index=options.index(profile[feat]), key=f"wi_{feat}")
        if value != profile[feat]:
            changes[feat] = value
    charge = cols[-1].number_input("monthly_charges", value=float(profile["monthly_charges"]), step=5.0)
    if abs(charge - profile["monthly_charges"]) > 1e-6:
        changes["monthly_charges"] = charge
    if changes:
        r = api("POST", "/what-if", json={"customer_id": cid, "changes": changes})
        st.metric("Probability after changes", f"{100 * r['probability_after']:.1f}%", f"{r['delta_pct_points']:+.1f} pp",
                  delta_color="inverse")
    else:
        st.caption("Change a field above to see the counterfactual probability.")

elif view == "🚨 At-risk list":
    a, b, n = st.columns(3)
    contract = a.selectbox("Contract", ["any"] + CATEGORIES["contract"])
    region = b.selectbox("Region", ["any", "North", "South", "East", "West"])
    k = n.slider("How many", 5, 50, 15)
    params = {"n": k, **({"contract": contract} if contract != "any" else {}), **({"region": region} if region != "any" else {})}
    rows = api("GET", "/at-risk", params=params)
    st.dataframe(rows, width="stretch", hide_index=True,
                 column_config={"probability": st.column_config.ProgressColumn("probability", min_value=0, max_value=1, format="%.2f")})
    st.caption("Current customers only. Open one in the Customer explorer to see why.")

elif view == "🌍 Global drivers":
    imp = api("GET", "/global-importance")
    fig = go.Figure(go.Bar(x=[r["mean_abs_shap"] for r in imp][::-1], y=[r["feature"] for r in imp][::-1], orientation="h",
                           marker_color="#6e40c9"))
    fig.update_layout(title="Mean |SHAP| per feature (one-hot columns grouped back)", height=420, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.info("The data is synthetic with a known ground truth: contract, tenure, support tickets, fibre without tech support "
            "and electronic-check payment drive churn, while region has no effect. SHAP recovers that ordering.")

else:
    st.caption("The agent answers only through model tools: get_customer · explain_customer · what_if · top_at_risk · global_drivers")
    examples = ["Why is C04296 likely to churn, and which retention offer helps most?",
                "Who are the 5 riskiest month-to-month customers in the North?",
                "What drives churn overall, and how good is the model?"]
    q = st.chat_input("Ask about customers, drivers or retention offers…")
    pick = st.pills("Examples", examples) if hasattr(st, "pills") else None
    question = q or pick
    if question:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"), st.spinner("Thinking with the model…"):
            try:
                res = api("POST", "/agent/ask", json={"question": question})
                st.write(res["answer"])
                with st.expander(f"Tool trace ({len(res['tool_calls'])} calls)"):
                    st.json(res["tool_calls"])
            except RuntimeError as e:
                st.error(str(e))
