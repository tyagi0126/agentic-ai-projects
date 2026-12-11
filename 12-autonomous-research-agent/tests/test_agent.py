from __future__ import annotations

import time

import pytest

from research_agent.graph import RECURSION_LIMIT, build_graph, is_duplicate
from research_agent.models import Budget
from research_agent.runner import Runner
from research_agent.store import RunStore
from tests.fakes import FakeToolBox, RoleFakeLLM, url

GOAL = "How close are solid-state batteries to mass-market EVs?"


def plan(*questions: str) -> dict:
    return {"tasks": [{"question": q, "rationale": "r", "priority": 5 - i} for i, q in enumerate(questions)]}


def queries_for(prompt: str) -> dict:
    task = prompt.split("Task: ", 1)[1].split("\n", 1)[0]
    return {"queries": [{"source": "web", "query": task}]}


def extract(surprising_for: str = "", claim_suffix: str = "") -> callable:
    def reply(prompt: str) -> dict:
        task = prompt.split("Task: ", 1)[1].split("\n", 1)[0]
        return {"findings": [{"claim": f"Fact about {task}{claim_suffix}", "source_url": url("web", task),
                              "confidence": "high", "surprising": bool(surprising_for) and surprising_for in task}],
                "summary": f"Answer to {task}", "leads": []}
    return reply


NO_CHANGE = {"reasoning": "on track", "new_tasks": [], "drop": [], "reprioritize": [], "ready_to_draft": False}
PUBLISH = {"score": 9, "verdict": "publish", "gaps": [], "unsupported_claims": []}
DRAFT = "# Report\n\n## Executive summary\n- Batteries are improving [1]\n- Pilot lines exist [2]\n"


def run(llm, tools=None, budget=None, store=None, checkpointer=None, thread="t"):
    graph = build_graph(llm, tools or FakeToolBox(), store, checkpointer)
    payload = {"goal": GOAL, "budget": (budget or Budget()).as_dict(), "started_at": time.time(), "llm_calls": 0}
    return graph.invoke(payload, {"configurable": {"thread_id": thread}, "recursion_limit": RECURSION_LIMIT})


def ids(state, **filters):
    return [t["id"] for t in state["plan"] if all(t[k] == v for k, v in filters.items())]


# ----------------------------------------------------------------------------- the core behaviour
def test_surprising_finding_spawns_a_followup_that_gets_researched():
    reflections = [
        {"reasoning": "t1 found an unexpected sulfide supply bottleneck", "ready_to_draft": False,
         "new_tasks": [{"question": "How severe is the lithium sulfide supply bottleneck?", "rationale": "surprising finding",
                        "priority": 5, "parent_id": "t1"}]},
        NO_CHANGE, NO_CHANGE,
    ]
    llm = RoleFakeLLM({"PLANNER": [plan("Solid-state battery maturity", "Automaker timelines")],
                       "QUERY_WRITER": [queries_for], "EXTRACTOR": [extract(surprising_for="maturity")],
                       "REFLECTOR": reflections, "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    s = run(llm)
    follow = next(t for t in s["plan"] if t["origin"] == "followup:t1")
    assert follow["status"] == "done" and follow["depth"] == 1
    # the follow-up (priority 5) jumped ahead of the remaining initial task t2 (priority 4)
    order = [e["msg"].split()[1] for e in s["events"] if e["kind"] == "select"]
    assert order == ["t1", follow["id"], "t2"]
    # the reflector saw the surprising finding in its prompt: mid-run output drove the next step
    assert "SURPRISING: Fact about Solid-state battery maturity" in llm.seen["REFLECTOR"][0]
    assert s["status"] == "done" and "## References" in s["report"]


def test_reflector_can_drop_and_reprioritize():
    llm = RoleFakeLLM({"PLANNER": [plan("Market size", "Cell chemistry basics", "Recycling economics")],
                       "QUERY_WRITER": [queries_for], "EXTRACTOR": [extract()],
                       "REFLECTOR": [{"drop": [{"id": "t2", "reason": "answered by t1"}],
                                      "reprioritize": [{"id": "t3", "priority": 5}]}, NO_CHANGE],
                       "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    s = run(llm)
    assert ids(s, status="dropped") == ["t2"] and ids(s, status="done") == ["t1", "t3"]
    assert any(e["kind"] == "reprioritized" for e in s["events"])


def test_intermediate_draft_is_critiqued_and_gaps_become_new_research():
    llm = RoleFakeLLM({"PLANNER": [plan("Energy density progress")], "QUERY_WRITER": [queries_for],
                       "EXTRACTOR": [extract()], "REFLECTOR": [{**NO_CHANGE, "ready_to_draft": True}, NO_CHANGE],
                       "WRITER": [DRAFT, DRAFT + "\n## Cost\n- Costs falling [2]\n"],
                       "CRITIC": [{"score": 5, "verdict": "research_more", "unsupported_claims": [],
                                   "gaps": [{"question": "What is the projected cost per kWh in 2030?", "rationale": "missing"}]},
                                  PUBLISH]})
    s = run(llm)
    critic_task = next(t for t in s["plan"] if t["origin"] == "critic")
    assert critic_task["status"] == "done"
    assert s["draft_version"] == 2 and s["revisions"] == 2
    assert "Previous draft:" in llm.seen["WRITER"][1]  # the second draft revised the first
    assert "projected cost per kWh" in llm.seen["WRITER"][1]  # with the critique's gap in view


# ----------------------------------------------------------------------------- bounded autonomy
def test_budget_stops_a_reflector_that_keeps_adding_work():
    def always_more(prompt: str) -> dict:
        n = prompt.count("\n- t")
        return {"new_tasks": [{"question": f"Unrelated follow-up topic number {n} about {chr(97 + n)}{n}x",
                               "rationale": "more", "priority": 5}]}
    llm = RoleFakeLLM({"PLANNER": [plan("Start here")], "QUERY_WRITER": [queries_for], "EXTRACTOR": [extract()],
                       "REFLECTOR": [always_more], "WRITER": [DRAFT],
                       "CRITIC": [{"score": 4, "verdict": "research_more", "gaps": [{"question": "Still more gaps to study"}]}]})
    s = run(llm, budget=Budget(max_research_steps=3, max_depth=5))
    assert s["research_steps"] == 3 and s["status"] == "done"
    assert "research budget used" in s["wrap_up_reason"]
    assert "## Known gaps" in s["report"]  # it tells you what it didn't get to


def test_depth_task_limit_and_duplicates_are_enforced():
    llm = RoleFakeLLM({"PLANNER": [plan("Supply chain risks for lithium")], "QUERY_WRITER": [queries_for],
                       "EXTRACTOR": [extract()],
                       "REFLECTOR": [{"new_tasks": [
                           {"question": "Supply chain risks for lithium", "parent_id": "t1"},  # duplicate
                           {"question": "Which countries refine lithium sulfide?", "parent_id": "t1"}]},
                           {"new_tasks": [{"question": "Who finances new refineries in Chile?", "parent_id": "t2"}]},
                           NO_CHANGE],
                       "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    s = run(llm, budget=Budget(max_depth=1))
    msgs = [e["msg"] for e in s["events"] if e["kind"] == "rejected"]
    assert any("duplicates" in m for m in msgs) and any("depth 2 > 1" in m for m in msgs)
    assert len(s["plan"]) == 2


def test_hallucinated_urls_are_discarded():
    def bad_extract(prompt):
        return {"findings": [{"claim": "Made-up claim with fake link", "source_url": "https://fake.example/xyz"},
                             {"claim": "Real claim from results", "source_url": url("web", "Only task")}], "summary": "s"}
    llm = RoleFakeLLM({"PLANNER": [plan("Only task")], "QUERY_WRITER": [queries_for], "EXTRACTOR": [bad_extract],
                       "REFLECTOR": [NO_CHANGE], "WRITER": ["# R\nClaim [1] and ghost [7]"], "CRITIC": [PUBLISH]})
    s = run(llm)
    assert [f["claim"] for f in s["findings"]] == ["Real claim from results"]
    assert "[7]" not in s["report"] and any(e["kind"] == "guard" for e in s["events"])


def test_failing_tool_does_not_stop_the_run():
    llm = RoleFakeLLM({"PLANNER": [plan("Topic A")],
                       "QUERY_WRITER": [{"queries": [{"source": "arxiv", "query": "Topic A"}, {"source": "web", "query": "Topic A"}]}],
                       "EXTRACTOR": [extract()], "REFLECTOR": [NO_CHANGE], "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    s = run(llm, tools=FakeToolBox(fail_sources={"arxiv"}))
    assert any(e["kind"] == "tool_error" for e in s["events"]) and s["findings"] and s["status"] == "done"


def test_invalid_json_is_repaired_once_then_defaults_safely():
    llm = RoleFakeLLM({"PLANNER": ["not json", plan("Recovered plan task")], "QUERY_WRITER": [queries_for],
                       "EXTRACTOR": [extract()], "REFLECTOR": ["garbage", "still garbage", NO_CHANGE],
                       "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    s = run(llm)
    assert s["plan"][0]["question"] == "Recovered plan task"
    assert any("Reflection invalid" in e["msg"] for e in s["events"]) and s["status"] == "done"


# ----------------------------------------------------------------------------- human steering & durability
def test_human_steering_mid_run_is_seen_by_the_reflector_and_stop_wraps_up():
    store = RunStore()
    store.send("run-1", "Focus on European manufacturers")
    llm = RoleFakeLLM({"PLANNER": [plan("Task one", "Task two", "Task three")], "QUERY_WRITER": [queries_for],
                       "EXTRACTOR": [extract()],
                       "REFLECTOR": [lambda p: (store.send("run-1", "enough", "stop"),
                                              {"new_tasks": [{"question": "Which European manufacturers lead?"}]})[1], NO_CHANGE],
                       "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    s = run(llm, store=store, thread="run-1")
    assert "NEW: Focus on European manufacturers" in llm.seen["REFLECTOR"][0]
    assert s["steering"] == ["Focus on European manufacturers"]
    assert s["wrap_up_reason"] == "human asked to wrap up"
    human = next(t for t in s["plan"] if t["origin"] == "human")  # steering became a task on a fresh branch
    assert human["id"] == "t4" and human["depth"] == 1
    assert ids(s, status="done") == ["t1", "t2"] and ids(s, status="todo") == ["t3", "t4"]  # stopped early, as asked


def test_crash_mid_run_resumes_from_checkpoint_without_redoing_work(tmp_path):
    outage = RuntimeError("provider outage")
    llm = RoleFakeLLM({"PLANNER": [plan("First task", "Second task")], "QUERY_WRITER": [queries_for],
                       "EXTRACTOR": [extract(), outage, extract()],  # dies while extracting for t2
                       "REFLECTOR": [NO_CHANGE], "WRITER": [DRAFT], "CRITIC": [PUBLISH]})
    tools = FakeToolBox()
    runner = Runner(tmp_path / "runs.db", llm_factory=lambda: llm, tools_factory=lambda: tools)
    run_id = runner.start(GOAL, Budget())
    runner.wait(run_id, 30)
    assert runner.store.run(run_id)["status"] == "failed" and "provider outage" in runner.store.run(run_id)["error"]
    assert ids(runner.state(run_id), status="done") == ["t1"]

    runner.resume(run_id)
    runner.wait(run_id, 30)
    s = runner.state(run_id)
    assert runner.store.run(run_id)["status"] == "done" and s["status"] == "done"
    assert [q for _, q in tools.calls].count("First task") == 1  # t1 was not researched again
    assert ids(s, status="done") == ["t1", "t2"]


def test_duplicate_detection():
    assert is_duplicate("What are the supply chain risks for lithium?", ["Supply chain risks for lithium"])
    assert not is_duplicate("Which automakers plan solid-state launches?", ["Supply chain risks for lithium"])


def test_offline_demo_mode_exercises_every_dynamic_path():
    from research_agent.demo import DemoLLM, DemoToolBox
    s = run(DemoLLM(delay_s=0), DemoToolBox(delay_s=0), budget=Budget(max_research_steps=7))
    origins = {t["origin"] for t in s["plan"]}
    assert "followup:t1" in origins and "critic" in origins  # a lead and a critic gap both became tasks
    assert ids(s, status="dropped") and s["draft_version"] == 2 and s["status"] == "done"
    assert "## References" in s["report"] and "[?]" not in s["report"]
