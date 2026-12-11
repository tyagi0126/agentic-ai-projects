# 12 · Autonomous Research Agent: a long-running, self-replanning LangGraph workflow

Give it a research goal and a budget, then let it go. It **plans**, **researches** (web, Wikipedia, arXiv), and after
every step **reflects on what it just found and rewrites its own plan**: it follows surprising leads, drops tasks that
are already answered, and reprioritises. Partway through it **writes an intermediate draft, critiques it, and turns the
gaps into new research**. You can **steer it while it runs** or tell it to wrap up. Every step is **checkpointed**, so a
crashed run resumes where it stopped.

> **Why it's interesting:** the control flow is *not* fixed in advance. The plan is data in the graph state, and the
> outputs of earlier steps (findings, leads, the draft, the critic's verdict, a human message) decide what happens next.
> The **code enforces hard budgets** however much more work the LLM wants to do.

![flow](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20SqliteSaver-blue) ![tests](https://img.shields.io/badge/tests-22%20passing-brightgreen) ![demo](https://img.shields.io/badge/runs%20offline-demo%20mode-orange)

## Architecture

```mermaid
flowchart TD
    START([goal + budget]) --> plan[plan<br/>3–5 initial tasks]
    plan --> select[select_task<br/>highest priority todo]
    select -- task --> research[research<br/>queries → tools → extract findings]
    select -- "no task / budget spent" --> draft
    research --> reflect{reflect<br/>on the latest findings}
    inbox[(steering inbox<br/>SQLite)] -. "steer / stop" .-> reflect
    reflect -- "add follow-ups · drop · reprioritise" --> select
    reflect -- "ready to draft / wrap up" --> draft[draft<br/>write or revise the report]
    draft --> critique{critique<br/>score + gaps}
    critique -- "research_more: gaps → new tasks" --> select
    critique -- "publish / out of budget" --> finalize[finalize<br/>verify citations, references, known gaps]
    finalize --> END([report])
    ckpt[(SqliteSaver<br/>checkpoint after every node)] -.- research
    ckpt -.- reflect
```

**Three feedback loops make it dynamic:**

| Loop | Mid-run output | What it changes next |
|---|---|---|
| Findings → reflector | Findings flagged *surprising*, plus *leads* the extractor noticed | New follow-up tasks (with lineage `followup:t1`), drops, reprioritisation |
| Draft → critic | The intermediate report | Critic's gaps become `critic` tasks; the next draft revises the previous one using the critique |
| Human → inbox | A steering message or "wrap up" from the UI | Turned into `human` tasks at the next reflection, or ends research early |

## How it works

**In short:** A deep-research agent that runs for minutes on its own and *changes its plan based on what it
finds*. It's a LangGraph state machine. The plan lives in the state, a reflector node rewrites it after every research
step, and a critic node reviews an intermediate draft and sends the agent back to research the gaps. It's safe to leave
running: hard budgets, URL-validated findings, citation checks, SSRF-guarded fetching, and SQLite checkpoints for
crash-resume. A human can steer it mid-flight without pausing it.

### A run, step by step
1. **plan**: the planner turns the goal (plus any initial guidance) into 3–5 tasks with priorities. The tasks are validated against a Pydantic schema.
2. **select_task** picks the highest-priority `todo` task (shallower first on ties). If the budget is spent or nothing is left, it routes to **draft**.
3. **research**:
   - The query writer picks 1–3 queries and a source for each (`web` / `wikipedia` / `arxiv`), given what's already known.
   - The tools run. A failing tool becomes a `tool_error` event, and the run carries on.
   - The extractor returns findings (claim, source URL, confidence, *surprising?*), a summary and *leads*.
   - **Guard:** any finding whose URL isn't in the actual search results is discarded, which catches hallucinated sources.
4. **reflect**: the key node.
   - It reads the inbox (human steering) and checks the budget. If the budget is spent, it wraps up without paying for an LLM call.
   - It shows the LLM the plan table, the latest findings (with `SURPRISING:` markers), the leads, the steering and the remaining budget.
   - The LLM returns `new_tasks`, `drop`, `reprioritize` and `ready_to_draft`.
   - The **code** validates every addition against the task limit, the depth limit and a duplicate check (token Jaccard ≥ 0.6) before applying it.
5. **draft** (mid-run): when the reflector says there's enough evidence, the writer produces a cited Markdown report. A later draft gets the previous draft and the critique, so it *revises* rather than restarts.
6. **critique** scores the draft 1–10. With `research_more`, its gaps become new `critic` tasks and the loop continues, bounded by `max_revisions`.
7. **finalize**:
   - It removes any `[n]` citation that doesn't match a real source.
   - It builds the References from the sources actually cited.
   - It lists *known gaps* the agent didn't get to, with the reason (for example "research budget used (8 steps)").
   - It appends run stats: tasks, tasks added mid-run, tasks dropped, LLM calls, time.

The UI shows all of this live: a timeline of events, the plan board with a **lineage graph** (which output created
which task), the evolving draft, and findings with their sources.

### Module map
| File | Responsibility |
|---|---|
| `research_agent/models.py` | `Budget`, the graph state (`ResearchState` with `operator.add` reducers for findings and events), and Pydantic schemas for every LLM output |
| `research_agent/prompts.py` | One system prompt per role: planner, query writer, extractor, reflector, writer, critic |
| `research_agent/graph.py` | The `StateGraph`: 7 nodes, 3 conditional routers, `ask_json` (validate + one repair retry), budget, depth and duplicate enforcement, citation guard |
| `research_agent/tools.py` | `ToolBox`: web search (Tavily, else DuckDuckGo), Wikipedia, arXiv, page fetch with an **SSRF guard**, HTML-to-text |
| `research_agent/store.py` | `RunStore`: run registry and the **steering inbox** (SQLite) |
| `research_agent/runner.py` | Background runs on threads, `SqliteSaver` checkpoints, `stream`, `resume` (extends the time budget), `steer`, `wrap_up` |
| `research_agent/demo.py` | Offline demo: a scripted model that *reacts* to what it's shown, plus fake sources. The real graph runs unchanged |
| `research_agent/llm.py` | Provider factory: Groq / OpenAI / Ollama |
| `research_agent/cli.py` | Terminal runner that prints the agent's events as it works, and `--resume RUN_ID` |
| `app.py` | Streamlit mission control: live refresh every 2 s (`st.fragment(run_every=...)`), steering, wrap-up, resume, plan lineage graph |
| `tests/` | 22 tests with a role-scripted fake LLM (see below) |

### Design Q&A
- **What makes this "autonomous" rather than a chain?** The sequence of steps isn't known in advance. How many
  tasks, which ones, whether to draft now, and whether to go back to research are all decided at run time from
  intermediate outputs. A chain would run the same steps every time.
- **How do you stop it running forever?** The `Budget` is enforced *in code*: research steps, total tasks, follow-up
  depth, revision rounds and wall-clock time. The LLM can ask for more work; `add_task` refuses it and logs a `rejected`
  event. LangGraph's `recursion_limit` is a second safety net.
- **How do you stop it hallucinating sources?** Findings must cite a URL that came back from a tool, or they're dropped.
  The writer can only cite numbered sources, and `finalize` removes any citation number that doesn't exist.
- **What if the LLM returns bad JSON?** Every output is validated with Pydantic. One repair round sends the error back,
  and after that a safe default applies (keep the plan, or publish), so a long run never dies on a formatting slip.
- **What if the process crashes an hour in?** LangGraph's `SqliteSaver` checkpoints after every node. `resume()` streams
  from the last checkpoint with `graph.stream(None, config)`, after extending the time budget with `update_state`.
  A test kills a run mid-research and checks that finished tasks aren't redone.
- **How does a human steer without blocking it?** The UI writes to an inbox table. The reflector reads it at its next
  step and turns the message into a `human` task, or wraps up on "stop". There's no `interrupt()` because the agent should
  *never wait* for a human, only listen. (`interrupt()` would be the right choice for approval gates.)
- **Why a reflector instead of letting a ReAct agent loop?** A single ReAct loop hides its plan in the context window.
  Here the plan is explicit state you can display, test, budget and checkpoint, and each role has a small, focused prompt.
- **How do you test something non-deterministic?** `RoleFakeLLM` answers by role (each system prompt starts with
  `ROLE: X`), records every prompt, and can raise to simulate an outage. The tests check *behaviour*: a surprising
  finding produces a follow-up that jumps the queue, the reflector actually *saw* the finding, critic gaps produce a
  second draft, the budget stops a runaway reflector, and crash-resume works.
- **SSRF?** The LLM chooses URLs to fetch, so `assert_public_url` resolves the host and refuses private, loopback,
  link-local (cloud metadata) and reserved addresses, and any non-http(s) scheme.
- **What would you add for production?** A task queue (Celery, Arq) instead of threads, a Postgres checkpointer,
  per-run cost tracking, source quality scoring, parallel research of independent tasks (LangGraph `Send`), and an eval
  set of research goals scored by an LLM judge (see project 08).

## Run it

```bash
cd 12-autonomous-research-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY (free), or set LLM_PROVIDER=demo to run offline

streamlit run app.py          # live UI: start a run, watch it, steer it
# or in the terminal:
python -m research_agent.cli "How close are solid-state batteries to mass-market EVs?" --steps 8 --minutes 15
python -m research_agent.cli --resume <RUN_ID>    # continue a crashed or interrupted run
```

**Demo mode** (`LLM_PROVIDER=demo`, or the toggle in the UI) needs no key and no network. A scripted model plays every role
and reacts to what it's shown: it follows the first lead, drops a task, turns your steering into a task, and its critic asks
for one more round. You can see every dynamic path in about 35 seconds. Try sending a steer while it runs.

Web search uses Tavily when `TAVILY_API_KEY` is set, otherwise DuckDuckGo. Wikipedia and arXiv need no key.

## Tests

```bash
pytest -q        # 22 tests, no network, no API keys, < 2 s
```

| Test | What it proves |
|---|---|
| `test_surprising_finding_spawns_a_followup_that_gets_researched` | A mid-run finding creates a follow-up that **jumps ahead** of the original plan, and the reflector's prompt contained that finding |
| `test_reflector_can_drop_and_reprioritize` | The plan is rewritten, not only appended to |
| `test_intermediate_draft_is_critiqued_and_gaps_become_new_research` | Draft → critic → new research → **revised** second draft |
| `test_budget_stops_a_reflector_that_keeps_adding_work` | A runaway LLM can't exceed the budget, and the report lists the known gaps |
| `test_depth_task_limit_and_duplicates_are_enforced` | Duplicate and too-deep follow-ups are refused, with events |
| `test_hallucinated_urls_are_discarded` | Findings citing unknown URLs are dropped, and dead citations are removed |
| `test_failing_tool_does_not_stop_the_run` | Tool outages degrade gracefully |
| `test_invalid_json_is_repaired_once_then_defaults_safely` | Bad JSON is repaired once, then a safe default applies |
| `test_human_steering_mid_run_...` | Steering reaches the reflector and becomes a depth-1 `human` task, and "stop" wraps up early |
| `test_crash_mid_run_resumes_from_checkpoint_without_redoing_work` | A provider outage mid-run, then resume from the SQLite checkpoint, with no repeated research |
| `test_offline_demo_mode_exercises_every_dynamic_path` | Demo mode stays working |
| `test_tools.py` | SSRF guard (localhost, metadata IP, private, IPv6 loopback, `file://`), arXiv parsing, HTML cleaning, Wikipedia user-agent, inbox delivers once |
