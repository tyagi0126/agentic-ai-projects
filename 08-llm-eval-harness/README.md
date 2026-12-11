# 08 · LLM Evaluation Harness (with CI regression gates)

"It looked good when I tried it" doesn't ship. This harness measures two of the systems in this repo,
**[01 · Agentic RAG](../01-agentic-rag-langgraph)** and **[02 · NL2SQL agent](../02-nl2sql-agent)**,
against golden datasets. It combines deterministic metrics with an **LLM-as-judge**, stores every run, and
**fails CI when quality regresses**.

![stack](https://img.shields.io/badge/metrics-retrieval%20%7C%20execution%20accuracy%20%7C%20LLM--judge-6e40c9) ![stack](https://img.shields.io/badge/CI-regression%20gate-2ea44f) ![stack](https://img.shields.io/badge/UI-Streamlit%20dashboard-ff4b4b)

## What gets measured

| Suite | Metric | How | Needs an LLM? |
|---|---|---|---|
| RAG | `retrieval.hit_rate@k`, `recall@k`, `mrr` | Retrieved source documents vs the gold sources | **No**: runs in CI on every push |
| RAG | `answer.fact_recall` | Required key facts present in the answer | system under test |
| RAG | `answer.abstention_accuracy` | Abstains on **unanswerable** questions and answers the rest | system under test |
| RAG | `judge.correctness`, `judge.faithfulness` | Rubric-anchored LLM judge (1–5 → 0–1), reasoning before scoring, sees the reference and the context | judge |
| RAG | `answer.error_rate`, `latency_ms_p95` | Robustness and speed | system under test |
| SQL | `sql.execution_accuracy` | **Result-set equivalence** with the gold SQL on a deterministic database: order-insensitive unless the question implies ordering, column-order-insensitive, float tolerance | system under test |
| SQL | `sql.executable_rate`, `sql.first_try_rate`, `latency_ms_p95` | How often the self-repair loop is needed | system under test |

Execution accuracy compares *results*, not SQL strings. `GROUP BY 1` and `GROUP BY region` are both correct,
and string matching would wrongly penalise one of them.

## Architecture

```mermaid
flowchart LR
    G[(Golden datasets<br/>rag_golden.jsonl · sql_golden.jsonl)] --> R[evals.run CLI]
    R -- imports live code --> S1[01 Agentic RAG graph]
    R -- imports live code --> S2[02 NL2SQL agent]
    S1 & S2 --> M[Deterministic metrics]
    S1 --> J[LLM judge]
    M & J --> T{thresholds.json}
    T --> O[results/*.json + *.md report]
    T -- exit 1 on regression --> CI[GitHub Actions]
    O --> D[Streamlit dashboard<br/>trends · failures]
```

## How it works

**In short:** Evaluation infrastructure for the other projects. It runs the *real* RAG (01) and NL2SQL (02) code
against golden datasets, scores them with deterministic metrics and an LLM judge, saves every run, and **fails CI** when a
metric drops below its threshold. It's the difference between "it looked fine" and "it's measurably fine".

### One eval run, step by step
1. `python -m evals.run --suite rag|sql|all [--mode retrieval|e2e] [--no-judge] [--limit N]`
2. **Load** the golden JSONL (`datasets/`): questions, gold sources, key facts, an answerable flag, gold SQL.
3. **Run the system under test** by importing projects 01/02 directly (`sys.path`), so it measures the code that ships.
4. **Score**:
   - retrieval: `hit@k`, `recall@k`, `MRR`
   - answers: fact recall, abstention accuracy
   - SQL: execution accuracy (multiset comparison of result sets)
   - optionally the **LLM judge**: a rubric of 1–5 for correctness and faithfulness, reasoning before the score
5. **Gate**: compare the aggregates with `thresholds.json` (latency is "lower is better").
6. **Save** `results/<suite>_<mode>_<ts>.json` and `.md`. **Exit 1** on failure, which turns the GitHub Actions run red.
7. The Streamlit dashboard shows metric cards against thresholds, trends across runs, and drill-down into failures.

### Module map
| File | Responsibility |
|---|---|
| `evals/metrics.py` | Pure functions: hit rate, recall, MRR, fact recall, abstention, SQL result matching, `gate()` |
| `evals/judge.py` | Rubric prompt and robust score parsing |
| `evals/suites.py` | `run_rag_suite()` (retrieval-only when there's no LLM), `run_sql_suite()` |
| `evals/run.py` | CLI, persistence, Markdown report, exit codes |
| `datasets/*.jsonl` | 13 RAG and 10 SQL golden examples, including unanswerable ones |
| `thresholds.json` | The quality bar per metric |
| `app.py` | Dashboard |
| `tests/` | 10 tests: metric maths, judge parsing, a judge catching a hallucinated number, the CLI exit code |

### Design Q&A
- **Why not just use the LLM judge for everything?** Judges are slow, cost money, and are biased. Deterministic metrics come first, and
  the judge is used only where meaning matters (faithfulness).
- **How do you trust the judge?** A rubric with anchored scores, reasoning before scoring, a reference answer, and ideally a
  *different, stronger* model than the one under test.
- **Why execution accuracy for SQL?** Many different SQL strings are correct. Comparing result sets is the only fair test.
- **What runs in CI?** The retrieval suite needs no LLM, so it gates every push. The full end-to-end runs are on demand.

## Run it

```bash
cd 08-llm-eval-harness
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                                  # add GROQ_API_KEY for end-to-end suites

python -m evals.run --suite rag --mode retrieval      # no key needed (the CI gate)
python -m evals.run --suite rag                       # end-to-end + LLM judge
python -m evals.run --suite sql                       # execution accuracy
python -m evals.run --suite all --no-judge --limit 5  # quick smoke run
streamlit run app.py                                  # dashboard
```

Each run writes `results/<suite>_<mode>_<timestamp>.json` and a Markdown report. The CLI exits with code 1
if any metric misses its threshold in `thresholds.json`. `results/example_rag_retrieval-only.*` is a real
run: hit rate 1.0, MRR 0.95.

## Tests

```bash
pytest -q
```
The tests cover:
- the metric maths: retrieval, abstention, SQL result matching and gate logic
- judge-output parsing
- dataset integrity
- the RAG suite end to end with fake LLMs, including a judge that catches a hallucinated number
- SQL execution accuracy with one correct and one wrong query
- the CLI's non-zero exit when a threshold fails

The tests need no API key.

## Extending
- Add rows to the JSONL files: the cheapest way to raise confidence.
- Use a **different, stronger model as the judge** than the one under test (`LLM_MODEL` for the system, and a separate config for the judge) to reduce self-preference bias.
- Track cost per example from the token usage in response metadata.
