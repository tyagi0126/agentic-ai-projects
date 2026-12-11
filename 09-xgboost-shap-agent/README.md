# 09 · Churn Intelligence: XGBoost + SHAP + an analyst agent

A classic ML model, made explainable and conversational. An **XGBoost** churn classifier is served over
**FastAPI**. **SHAP** explains every prediction. A **LangChain agent** answers retention questions **only through
model-backed tools**, so it can't make up a probability.

![stack](https://img.shields.io/badge/model-XGBoost-189fdd) ![stack](https://img.shields.io/badge/XAI-SHAP%20TreeExplainer-ff0051) ![stack](https://img.shields.io/badge/API-FastAPI-009688) ![stack](https://img.shields.io/badge/agent-LangChain%20create__agent-1c3c3c) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

> "Customer C04296 has a **73.6%** churn probability (high risk; base rate 15.5%). The model attributes the risk
> mainly to **3 support tickets in 90 days** (+0.82 log-odds), a **month-to-month contract** (+0.64) and a
> **9-month tenure** (+0.58). Moving them to a **two-year contract** lowers the probability to **17.7% (−55.9 pp)**."
> Every number above came from a tool call.

## Architecture

```mermaid
flowchart LR
    D[(Synthetic customers<br/>known ground truth)] --> T[train: XGBoost<br/>early stopping · F1-tuned threshold]
    T --> A[(artifacts/<br/>model.json · metadata)]
    A --> M[ChurnModel<br/>predict · SHAP explain · what-if · at-risk]
    M --> API[FastAPI<br/>/explain /what-if /at-risk /global-importance]
    M --> TOOLS[Agent tools]
    TOOLS --> AG[LangChain agent<br/>Groq / OpenAI / Ollama]
    AG --> API
    API --> UI[Streamlit<br/>waterfall · what-if · chat]
```

## Design choices worth discussing

| Choice | Why |
|---|---|
| **Synthetic data with a known generating process** | Tests can check that SHAP recovers the *real* drivers (contract, tenure, tickets) and ranks `region`, which has no true effect, low. A Kaggle dataset can't offer that. |
| **One-hot SHAP values grouped back to the source feature** | "contract" is one driver, not three columns. Grouping keeps the explanation additive. |
| **SHAP in log-odds space** | TreeExplainer is exact and additive in margin space: `base + Σ SHAP = logit(p)`, and a test checks it. |
| **Decision threshold tuned on validation for F1** | At a 15% base rate, 0.5 is a poor cut-off. Metrics are reported on a separate held-out test split. |
| **Deterministic encoding with a fixed column list** | Training and serving can't drift, and scoring a single row yields the same columns. |
| **The agent can't invent numbers** | Its system prompt and tools force every figure through the model. It may only suggest *actionable* levers (contract, support, payment), never tenure or age, and it must say "the model attributes" rather than claim causation. |
| **Tool errors return strings** | A bad ID or invalid JSON comes back as an `ERROR:` message the LLM can recover from, not an exception. |

Test-set results: ROC-AUC **0.82** and PR-AUC **0.44**, about 2.8× the 15.6% base rate. A mean-|SHAP| ranking
puts contract → tenure → support tickets on top, which matches the generating process.

## How it works

**In short:** A churn model you can *talk to*. XGBoost predicts which customers will leave, SHAP explains
why, a what-if engine tests retention offers, and a LangChain agent answers business questions **only through
model-backed tools**, so every number it says comes from the model, not the LLM's imagination.

### Training, step by step
1. `data.generate()` creates 6,000 synthetic customers from a **known logistic model** (contract type, tenure, support tickets,
   fibre without tech support, …). Because the true drivers are known, the tests can check that SHAP recovers them.
2. `encode()` applies a deterministic one-hot encoding with a fixed column list, so training and serving can't drift.
3. Train/validation/test split. XGBoost with **early stopping** on PR-AUC. The **decision threshold is tuned on validation**
   for F1 (the churn rate is ~16%, so 0.5 would be a bad cut-off). Metrics are reported on the held-out test set.
4. The model, metadata and customers are saved to `artifacts/`.

### A question to the agent, step by step
1. "Why is C04296 at risk and what would retain them?"
2. The agent calls **`explain_customer`** → probability 73.6%, then SHAP contributions **grouped back to original features**
   (log-odds): tickets +0.82, month-to-month +0.64, tenure +0.58…
3. The agent calls **`what_if`** with `{"contract": "two-year"}` → 17.7% (−55.9 points).
4. It answers with the numbers, says "the model attributes" (not "causes"), and only suggests levers the company controls.

### Module map
| File | Responsibility |
|---|---|
| `churn/data.py` | Synthetic data generator with known ground truth |
| `churn/model.py` | `encode()`, `train()` (early stopping, threshold tuning, metrics), `ChurnModel` (predict, `explain`, `what_if`, `at_risk`, `global_importance`) |
| `churn/agent.py` | 5 tools (`get_customer`, `explain_customer`, `what_if`, `top_at_risk`, `global_drivers`), system prompt, `build_agent()` with `create_agent` |
| `api.py` | FastAPI: `/customers`, `/explain`, `/what-if`, `/at-risk`, `/global-importance`, `/agent/ask` |
| `ui.py` | Streamlit (talks to the API): SHAP waterfall, what-if controls, at-risk list, agent chat with tool trace |
| `tests/` | 10 tests: AUC floor, **SHAP additivity**, **known-driver recovery**, what-if validation, API, a grounded agent |

### Design Q&A
- **What is SHAP, in one line?** Shapley values from game theory: each feature's fair share of moving the prediction away
  from the average. For trees, TreeExplainer computes them exactly and fast.
- **Why group one-hot SHAP values?** "contract" is one business concept. Summing its columns keeps the values additive and readable.
- **Is SHAP causal?** No. It explains the *model*. That's why the agent says "the model attributes", and why a what-if is a
  model counterfactual, not a guaranteed outcome.
- **Why tune the threshold?** With imbalanced classes, the best F1 or business-cost threshold is rarely 0.5.
- **Why put an agent on top?** Business users ask open questions. Tools keep the agent honest, and the LLM handles the language.

## Run it

```bash
cd 09-xgboost-shap-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # GROQ_API_KEY is only needed for the agent tab

python -m churn.model                # optional: train now and print metrics (otherwise trains on first start)
uvicorn api:app --reload             # http://localhost:8000/docs
streamlit run ui.py                  # second terminal
```

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/customers/{id}` | Customer profile |
| GET | `/explain/{id}` | Probability, risk band, base rate, grouped SHAP contributions |
| POST | `/what-if` | `{"customer_id": "C04296", "changes": {"contract": "two-year"}}` → before/after |
| GET | `/at-risk?n=10&contract=month-to-month&region=North` | Riskiest *current* customers |
| GET | `/global-importance` | Mean \|SHAP\| per feature |
| POST | `/agent/ask` | `{"question": "..."}` → answer + tool-call trace |

## Tests

```bash
pytest -q      # 10 tests, no API key needed
```
The tests check that:
- the data is deterministic
- the encoding is stable
- the model clears an AUC floor
- **SHAP is additive**
- **SHAP recovers the known drivers**
- what-if behaves correctly and validates its input
- the API status codes are right
- the agent grounds its answer in tool calls (scripted fake LLM)
- tools return errors as strings instead of raising
