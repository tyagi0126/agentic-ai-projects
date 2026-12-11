"""FastAPI service for the churn model: scoring, SHAP explanations, what-if, and the analyst agent.

Run:  uvicorn api:app --reload        (docs at http://localhost:8000/docs)
The model trains on first start (~3 s) if artifacts/ is empty.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from churn.model import ChurnModel

load_dotenv()

app = FastAPI(title="Churn Intelligence API", version="1.0",
              description="XGBoost churn model + SHAP explanations + a tool-using LLM analyst.")


@lru_cache
def get_model() -> ChurnModel:
    return ChurnModel()


@lru_cache
def get_agent():
    from churn.agent import build_agent
    from churn.llm import get_chat_model

    return build_agent(get_chat_model(), get_model())


def _customer_or_404(m: ChurnModel, customer_id: str) -> None:
    if customer_id not in m.customers.index:
        raise HTTPException(404, f"Unknown customer {customer_id}")


class WhatIfRequest(BaseModel):
    customer_id: str = Field(examples=["C04296"])
    changes: dict[str, Any] = Field(examples=[{"contract": "two-year", "tech_support": "yes"}])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["Why is C04296 at risk and what offer would retain them?"])


@app.get("/health")
def health(m: ChurnModel = Depends(get_model)) -> dict[str, Any]:
    return {"status": "ok", "customers": len(m.customers), "metrics": m.metrics}


@app.get("/customers/{customer_id}")
def customer(customer_id: str, m: ChurnModel = Depends(get_model)) -> dict[str, Any]:
    _customer_or_404(m, customer_id)
    return m.profile(customer_id)


@app.get("/explain/{customer_id}")
def explain(customer_id: str, m: ChurnModel = Depends(get_model)) -> dict[str, Any]:
    _customer_or_404(m, customer_id)
    return m.explain(customer_id).__dict__


@app.post("/what-if")
def what_if(req: WhatIfRequest, m: ChurnModel = Depends(get_model)) -> dict[str, Any]:
    _customer_or_404(m, req.customer_id)
    try:
        return m.what_if(req.customer_id, req.changes)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/at-risk")
def at_risk(n: int = Query(10, ge=1, le=100), contract: Optional[str] = None, region: Optional[str] = None,
            m: ChurnModel = Depends(get_model)) -> list[dict[str, Any]]:
    return m.at_risk(n=n, contract=contract, region=region)


@app.get("/global-importance")
def global_importance(m: ChurnModel = Depends(get_model)) -> list[dict[str, Any]]:
    return m.global_importance()


@app.post("/agent/ask")
def agent_ask(req: AskRequest) -> dict[str, Any]:
    from churn.agent import ask

    try:
        return ask(get_agent(), req.question)
    except Exception as e:  # surface provider/auth errors instead of a bare 500
        raise HTTPException(502, f"Agent failed: {type(e).__name__}: {e}") from e
