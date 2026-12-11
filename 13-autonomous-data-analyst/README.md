# 13 · Autonomous Data Analyst Team: agents that write, run and follow up on their own code

Point it at a dataset and a business goal, then let it work. A **strategist** opens a few lines of inquiry. An
**analyst** answers each one by **writing pandas code, running it in a sandbox and fixing its own errors**. A
**reviewer** reads the *actual numbers* and decides the next step: **drill down** into whatever looks anomalous,
**record an insight**, or abandon a dead end. A **reporter** writes the executive summary. You can ask your own
question mid-run, or tell the team to wrap up. Every step and every code execution is checkpointed.

> **Why it's interesting:** the investigation path is discovered, not scripted. On the bundled dataset the team
> goes *Sep revenue −14% → EU-West −35% → mobile app v5.2 has 88% payment failures → incident dated and sized (~70k lost)*,
> and each question in that chain only exists because of the result before it.

![agents](https://img.shields.io/badge/Pydantic%20AI-typed%20agents%20%2B%20tools-e92063) ![tests](https://img.shields.io/badge/tests-31%20passing-brightgreen) ![demo](https://img.shields.io/badge/runs%20offline-demo%20mode-orange)

## Architecture

```mermaid
flowchart TD
    G([goal + dataset + budget]) --> P[profiler<br/>deterministic: schema, stats,<br/>data-quality warnings]
    P --> S[strategist agent<br/>3–5 opening questions]
    S --> Q[(question queue<br/>priority · depth · lineage)]
    Q --> A[analyst agent]
    A -- "run_python(code)" --> X[[sandbox worker<br/>AST guard · timeout · memory cap]]
    X -- "result / error" --> A
    A -- "typed AnalysisOut" --> V{reviewer agent<br/>reads the real numbers}
    V -- drill_down --> Q
    V -- insight --> I[(insights)]
    V -- dead_end / skip --> Q
    H[human: ask / wrap up] -. inbox .-> Q
    Q -- "empty / budget spent / wrap-up" --> R[reporter agent]
    I --> R
    R --> OUT([executive report + investigation trail])
    CK[(SQLite: RunState JSON<br/>after every step & code run)] -.- Q
```

**Where mid-process output changes what happens next:**

| Output | Consumed by | Effect |
|---|---|---|
| Profiler's quality warnings (duplicates, negative units) | Every analyst prompt | All later code deduplicates first |
| A code error (`KeyError: 'Region'`) | The analyst, in the same turn | Rewrites and reruns the code |
| An analysis result (worst month, worst region...) | Reviewer | Spawns a **narrower** question that names the values found (`Within EU-West in 2026-09, ...`) |
| The parent question's answer | The drill-down's analyst | Builds on it instead of starting over |
| Insights so far | Analyst and reviewer | Avoid re-deriving; skip redundant queued questions |
| A human question | Queue | Jumps ahead of equal-priority work |

## How it works

**In short:** A small team of Pydantic AI agents that investigates a dataset on its own. The key loop is
analyse → review → *decide*. The reviewer reads the numbers the analyst's code actually produced, and either drills
into the anomaly with a more specific question or records an insight. The analyst writes real pandas code that runs in
a sandboxed subprocess, and it can't answer until code has run. Any number it quotes must appear in the code's output.
Budgets (questions, depth, code runs, time) are enforced in code, and the whole run state is checkpointed to SQLite, so
it survives crashes and can be steered by a human mid-flight.

### A run, step by step
1. **Profile** (no LLM): rows, columns, value distributions, and **quality warnings**. Here those are 45 duplicated
   orders and 12 negative quantities.
2. **Strategist** → `StrategyOut` with 3–5 prioritised questions (trend, returns, promotions, data quality).
3. The orchestrator picks the next question: highest priority, human requests first on ties, then shallowest.
4. **Analyst** (Pydantic AI agent, `output_type=AnalysisOut`, one tool `run_python`):
   - writes pandas against `df` and calls the tool;
   - gets back `result` as JSON, or the error text;
   - iterates until it's satisfied.
   An **output validator** rejects answers given before any successful code run. It also rejects `key_numbers`
   that don't appear in any code output, allowing one retry. After that, the answer is accepted but flagged
   low-confidence.
5. **Reviewer** → `ReviewOut` with `verdict` (`drill_down` | `insight` | `dead_end`), follow-ups, an optional insight,
   and `skip` for questions made redundant. The orchestrator **validates every follow-up** against the question limit,
   the depth limit and a duplicate check before queuing it. The reviewer is told when it can't drill any further, so it
   concludes instead.
6. Repeat until the queue is empty, the budget is spent, or a human says "wrap up".
7. **Reporter** writes the Markdown report from the insights. The code appends the investigation trail (the question
   tree with verdicts) and run statistics.

### The sandbox
`analyst/sandbox_worker.py` runs in a separate `python -I` process that keeps the DataFrame in memory (fast: ~50 ms per
snippet). It has four layers:
1. **AST guard**: no imports; no dunder or private attributes; no `open`/`exec`/`eval`/`getattr`/...; no
   `read_*`/`to_*` I/O (except safe converters like `to_dict`); no `.query`/`.eval`.
2. **Minimal builtins.**
3. **Process isolation**: a memory cap (`RLIMIT_AS`), and a **wall-clock timeout** after which the parent kills the
   worker and restarts it.
4. **A fresh `df.copy()` per run**, so one analysis can't corrupt the next.

This is defence in depth for an internal tool. For untrusted users you'd run each job in a container, gVisor or
Firecracker microVM, or a hosted sandbox (E2B, Modal), with no network.

### Module map
| File | Responsibility |
|---|---|
| `analyst/models.py` | `Budget`; typed agent outputs (`StrategyOut`, `AnalysisOut`, `ReviewOut`, `InsightOut`); the durable `RunState` (questions, code runs, insights, events) |
| `analyst/prompts.py` | One instruction set per role (strategist, analyst, reviewer, reporter) |
| `analyst/agents.py` | `build_team()`: four Pydantic AI agents; the analyst's `run_python` tool and its output validator (must run code, numbers must be grounded) |
| `analyst/orchestrator.py` | The autonomous loop: profile → plan → (analyse → review)* → report; queue with limits and dedup; inbox; checkpoints |
| `analyst/sandbox.py` / `sandbox_worker.py` | Persistent subprocess sandbox: AST guard, timeout + restart, memory cap, JSON results and charts |
| `analyst/guards.py` | Duplicate-question detection and the "is this number in the code output?" check |
| `analyst/profile.py` | Deterministic profiling and data-quality warnings |
| `analyst/data.py` | Synthetic orders with **four planted problems**, plus a `scorecard()` that checks which were found |
| `analyst/runner.py` | Background runs, `prepare_resume`/`resume`, `ask`, `wrap_up` |
| `analyst/store.py` | SQLite: run state as JSON, plus the steering inbox |
| `analyst/demo.py` | Offline demo: scripted agents whose drill-downs are decided by the real code results |
| `analyst/llm.py` | Groq / OpenAI / Ollama / demo model factory |
| `analyst/cli.py`, `app.py` | Terminal runner, and a Streamlit live view: log, investigation tree, insight cards with charts, every code run, the report |

### Design Q&A
- **Why Pydantic AI?** Typed `output_type`s turn each agent into a function with a contract. Validation failures go
  back to the model automatically. `output_validator` lets you enforce domain rules ("run code first"), and
  `FunctionModel` makes the agents testable without an API.
- **Why a hand-written orchestrator instead of LangGraph?** The control flow is a simple work-queue. Plain Python
  makes it obvious, and the state is one Pydantic model you can serialise. (Project 12 shows the LangGraph version of
  the same idea.) The trade-off: you write checkpointing and resume yourself. Here that's about 20 lines.
- **How do you stop the analyst making numbers up?** Three ways:
  - It must run code before answering (validator).
  - Each `key_number` must match a number in the code output, within rounding or ×100 for percentages. If not, it
    gets one retry, then a low-confidence flag that is visible in the UI and the report.
  - The reviewer sees the raw code result, not just the analyst's summary.
- **How does it decide to drill down?** The reviewer is asked: is there a concentrated effect whose *cause* is still
  unexplained? Then it asks a narrower question naming the values found. The depth limit keeps chains bounded. Near
  the limit, the reviewer is told explicitly and records what's known.
- **What stops infinite loops?** The question limit, depth limit, code-run budget (global and per question), time limit,
  per-agent request limit (`UsageLimits`) and duplicate detection, all enforced outside the LLM.
- **What if it crashes?** `RunState` is saved after every step *and* every code execution. On resume, an analysis that
  was interrupted mid-way restarts, and a finished analysis awaiting review goes straight to the reviewer (a test kills
  the reviewer mid-run to prove it).
- **How do you know it works?** The dataset has four planted problems with known causes. The scorecard checks the
  insights against them (4/4 in demo mode), and the same harness can score a real model, as an eval (see project 08).
- **Is the sandbox secure?** It's layered, not airtight. The README says so and names what production needs.

## Run it

```bash
cd 13-autonomous-data-analyst
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY (free), or set LLM_PROVIDER=demo

streamlit run app.py            # live view; toggle demo mode in the sidebar
python -m analyst.cli           # or in the terminal
python -m analyst.cli --resume <RUN_ID>
```

The dataset (`data/orders.csv`, about 32k orders) is generated deterministically on first run.

**Demo mode** (`LLM_PROVIDER=demo`, or the sidebar toggle) runs with no key. The agents are scripted, but the code is real, it
runs in the real sandbox, and the drill-down path is decided from its results. Change the data generator and the path
changes. Try asking a question mid-run.

## Tests

```bash
pytest -q        # 31 tests, no API keys, ~20 s (real dataset, real sandbox)
```

| Test | What it proves |
|---|---|
| `test_team_finds_every_planted_problem_through_data_driven_drill_downs` | 4/4 planted problems found; a 3-level drill-down chain where each question names values from the previous result, and the drill-down's analyst saw its parent's answer |
| `test_analyst_recovers_from_its_own_code_error` | A failing first run (`KeyError`) is fixed on the second |
| `test_depth_limit_turns_a_drill_down_into_an_insight` | The depth limit holds, and the reviewer is told so and concludes |
| `test_code_budget_wraps_up_and_still_reports` | Running out of budget still produces a report, listing what wasn't investigated |
| `test_question_limit_and_duplicates_are_refused` | Duplicate and over-limit follow-ups are refused with events, and findings are still recorded |
| `test_analyst_must_run_code_before_answering` | An answer without code is rejected and retried |
| `test_numbers_not_produced_by_code_are_flagged` | A made-up figure is flagged, with low confidence and a guard event |
| `test_human_question_jumps_the_queue_and_stop_wraps_up` | Mid-run human input is prioritised, and "wrap up" ends the run cleanly |
| `test_crash_then_resume_continues_without_redoing_analysis` | Provider outage → `failed` → resume from the checkpoint, with no repeated code runs |
| `test_unanswerable_question_fails_alone` | One stuck question fails without sinking the run |
| `test_sandbox.py` | Guard refuses 14 escape and I/O patterns; results and charts serialise; errors return as text; fresh df per run; an infinite loop times out and the worker recovers |
