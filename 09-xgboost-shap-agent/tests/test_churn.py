from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from churn.agent import ask, build_agent
from churn.data import generate
from churn.model import ChurnModel, encode, train


@pytest.fixture(scope="session")
def model(tmp_path_factory) -> ChurnModel:
    out = tmp_path_factory.mktemp("artifacts")
    train(out_dir=out)
    return ChurnModel(out)


def test_data_is_deterministic_and_realistic():
    a, b = generate(500, seed=7), generate(500, seed=7)
    assert a.equals(b)
    rate = generate().churned.mean()
    assert 0.1 < rate < 0.35


def test_encoding_is_stable_for_a_single_row():
    df = generate(50)
    assert list(encode(df.iloc[[0]]).columns) == list(encode(df).columns)


def test_model_quality_beats_threshold(model):
    assert model.metrics["roc_auc"] >= 0.78
    assert model.metrics["pr_auc"] > model.metrics["base_churn_rate"] * 2  # far better than random


def test_shap_is_additive_in_log_odds(model):
    cid = model.at_risk(1)[0]["customer_id"]
    exp = model.explain(cid)
    logit = np.log(exp.base_probability / (1 - exp.base_probability)) + sum(c["shap_log_odds"] for c in exp.contributions)
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(exp.probability, abs=2e-3)


def test_shap_recovers_the_known_drivers(model):
    ranking = [r["feature"] for r in model.global_importance()]
    assert set(ranking[:3]) <= {"contract", "tenure_months", "support_tickets_90d", "internet_service"}
    assert ranking.index("region") > ranking.index("contract")  # region has no true effect
    assert ranking[-1] in {"region", "paperless_billing", "senior_citizen", "num_services"}


def test_what_if_contract_upgrade_lowers_risk(model):
    cid = model.at_risk(1, contract="month-to-month")[0]["customer_id"]
    r = model.what_if(cid, {"contract": "two-year"})
    assert r["probability_after"] < r["probability_before"]
    with pytest.raises(ValueError):
        model.what_if(cid, {"contract": "lifetime"})
    with pytest.raises(ValueError):
        model.what_if(cid, {"shoe_size": 9})


def test_at_risk_is_sorted_and_filtered(model):
    rows = model.at_risk(10, contract="one-year")
    assert all(r["contract"] == "one-year" for r in rows)
    assert [r["probability"] for r in rows] == sorted((r["probability"] for r in rows), reverse=True)


# ----------------------------------------------------------------- API
@pytest.fixture()
def client(model):
    import api

    api.app.dependency_overrides[api.get_model] = lambda: model
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_api_endpoints(client, model):
    cid = model.at_risk(1)[0]["customer_id"]
    assert client.get("/health").json()["status"] == "ok"
    assert client.get(f"/customers/{cid}").json()["customer_id"] == cid
    exp = client.get(f"/explain/{cid}").json()
    assert exp["risk"] in {"high", "medium", "low"} and exp["contributions"]
    assert client.get("/customers/C99999").status_code == 404
    assert client.post("/what-if", json={"customer_id": cid, "changes": {"contract": "nope"}}).status_code == 422
    assert len(client.get("/at-risk", params={"n": 3}).json()) == 3


# ----------------------------------------------------------------- agent
class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def _call(name: str, args: dict, i: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}])


def test_agent_grounds_its_answer_in_tool_results(model):
    cid = model.at_risk(1, contract="month-to-month")[0]["customer_id"]
    llm = ToolCallingFake(messages=iter([
        _call("explain_customer", {"customer_id": cid}, 1),
        _call("what_if", {"customer_id": cid, "changes_json": json.dumps({"contract": "one-year"})}, 2),
        AIMessage(content=f"{cid} is high risk; a one-year contract lowers it."),
    ]))
    result = ask(build_agent(llm, model), f"Why is {cid} at risk?")
    assert [c["tool"] for c in result["tool_calls"]] == ["explain_customer", "what_if"]
    assert cid in result["answer"]


def test_tools_return_errors_instead_of_raising(model):
    from churn.agent import build_tools

    tools = {t.name: t for t in build_tools(model)}
    assert tools["explain_customer"].invoke({"customer_id": "BAD"}).startswith("ERROR")
    assert tools["what_if"].invoke({"customer_id": "C00001", "changes_json": "not json"}).startswith("ERROR")
    drivers = json.loads(tools["global_drivers"].invoke({}))
    assert drivers["importance"][0]["feature"] and "roc_auc" in drivers["model_metrics"]
