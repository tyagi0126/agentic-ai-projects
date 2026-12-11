"""A retention-analyst agent that can only answer through the model.

The LLM never guesses a probability. Every number in its answer comes from a tool backed by the XGBoost
model and SHAP explainer, and the system prompt requires it to cite those numbers. It can:

* look up a customer and score them
* explain *why* they are at risk (grouped SHAP contributions)
* run counterfactual "what-if" scenarios to test a retention offer before making it
* list the riskiest current customers and the global churn drivers
"""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool

from churn.data import CATEGORIES, FEATURES
from churn.model import ChurnModel

SYSTEM_PROMPT = f"""You are a customer-retention analyst for a telecom company. You have tools backed by
an XGBoost churn model with SHAP explanations.

Rules:
- Never invent probabilities or drivers. Every number you state must come from a tool result.
- To explain a customer, call explain_customer. SHAP values are in log-odds: positive raises churn risk.
- Before recommending a retention offer, test it with what_if and report the change in percentage points.
  Only recommend changes the company controls (contract, tech_support, payment_method, paperless_billing,
  internet_service, monthly_charges via a discount). Never suggest changing tenure, senior_citizen or region.
- Remember that SHAP explains the model, not the cause. Say "the model attributes risk to …".
- Be concise: lead with the answer, then a short bulleted rationale with the numbers.

Valid features: {FEATURES}
Categorical values: {json.dumps(CATEGORIES)}
"""


def _dump(obj: Any) -> str:
    return json.dumps(obj, default=str)


def build_tools(model: ChurnModel) -> list[BaseTool]:
    @tool
    def get_customer(customer_id: str) -> str:
        """Return a customer's profile (contract, tenure, charges, services, …) by ID, e.g. C00042."""
        try:
            return _dump(model.profile(customer_id))
        except KeyError as e:
            return f"ERROR: {e}"

    @tool
    def explain_customer(customer_id: str, top_k: int = 6) -> str:
        """Score a customer and explain the prediction: churn probability, risk band, base rate and the top
        SHAP contributions (log-odds, grouped by original feature)."""
        try:
            e = model.explain(customer_id)
        except KeyError as err:
            return f"ERROR: {err}"
        return _dump({"customer_id": e.customer_id, "probability": e.probability, "risk": e.risk,
                      "base_probability": e.base_probability, "top_contributions": e.contributions[:top_k]})

    @tool
    def what_if(customer_id: str, changes_json: str) -> str:
        """Counterfactual scenario. changes_json is a JSON object of feature -> new value,
        e.g. {"contract": "one-year", "tech_support": "yes"}. Returns probability before/after."""
        try:
            changes = json.loads(changes_json)
            if not isinstance(changes, dict):
                raise ValueError("changes_json must be a JSON object")
            return _dump(model.what_if(customer_id, changes))
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            return f"ERROR: {e}"

    @tool
    def top_at_risk(n: int = 10, contract: Optional[str] = None, region: Optional[str] = None) -> str:
        """List the current (not yet churned) customers with the highest churn probability.
        Optional filters: contract (month-to-month/one-year/two-year) and region (North/South/East/West)."""
        return _dump(model.at_risk(n=min(max(n, 1), 50), contract=contract, region=region))

    @tool
    def global_drivers() -> str:
        """Global feature importance (mean |SHAP| across customers) plus the model's test metrics."""
        return _dump({"importance": model.global_importance(), "model_metrics": model.metrics})

    return [get_customer, explain_customer, what_if, top_at_risk, global_drivers]


def build_agent(llm: BaseChatModel, model: ChurnModel):
    return create_agent(llm, tools=build_tools(model), system_prompt=SYSTEM_PROMPT)


def ask(agent, question: str) -> dict[str, Any]:
    """Run one question. Returns the answer and the tool calls the agent made (for the UI's trace)."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    trace = [{"tool": c["name"], "args": c["args"]} for m in result["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    return {"answer": result["messages"][-1].content, "tool_calls": trace}
