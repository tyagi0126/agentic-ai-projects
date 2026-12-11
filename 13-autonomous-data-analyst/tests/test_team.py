"""Behaviour of the autonomous team: real dataset, real sandbox, scripted models (no API keys)."""

from __future__ import annotations

import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart

from analyst.data import scorecard
from analyst.demo import STRATEGY
from analyst.models import Budget
from analyst.runner import Runner
from tests.fakes import Scripted, prompt_of


@pytest.fixture(scope="session")
def csv(tmp_path_factory):
    from analyst.data import ensure_dataset

    return ensure_dataset(tmp_path_factory.mktemp("data") / "orders.csv")


def make(tmp_path, csv, script: Scripted | None = None) -> tuple[Runner, Scripted]:
    script = script or Scripted()
    return Runner(tmp_path / "runs.db", csv, model_factory=script.model), script


def run(runner: Runner, **budget) -> object:
    state = runner.new_run(budget=Budget(**budget))
    return runner.execute(state)


def final(info, args):
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


# ----------------------------------------------------------------------------- the headline behaviour
def test_team_finds_every_planted_problem_through_data_driven_drill_downs(tmp_path, csv):
    runner, script = make(tmp_path, csv)
    s = run(runner)
    assert s.status == "done" and s.phase == "done"
    found = {c["id"]: c["found"] for c in scorecard([f"{i.title} {i.detail}" for i in s.insights])}
    assert all(found.values()), found
    # the revenue chain: month → region → channel/version → incident timeline, each step created by the previous result
    chain = [q for q in s.questions if q.origin == "drill_down" and q.parent_id in {"q1", "q5", "q6"}]
    assert [q.depth for q in chain] == [1, 2, 3]
    assert "2026-09" in chain[0].question and "EU-West" in chain[1].question and "v5.2" in chain[2].question
    # a drill-down's analyst saw its parent's answer
    q6_prompt = next(p for p in script.prompts["ANALYST"] if "Question q6:" in p)
    assert "This follows up on q5" in q6_prompt and "EU-West average daily revenue fell" in q6_prompt
    assert "## Investigation trail" in s.report and "App v5.2" in s.report


def test_analyst_recovers_from_its_own_code_error(tmp_path, csv):
    runner, _ = make(tmp_path, csv)
    s = run(runner)
    q5 = s.q("q5")
    assert [r.ok for r in q5.runs] == [False, True] and "KeyError" in q5.runs[0].output
    assert any(e.kind == "code_error" for e in s.events) and q5.status == "done"


# ----------------------------------------------------------------------------- bounded autonomy
def test_depth_limit_turns_a_drill_down_into_an_insight(tmp_path, csv):
    runner, script = make(tmp_path, csv)
    s = run(runner, max_depth=1)
    assert max(q.depth for q in s.questions) == 1
    assert "No more drill-downs possible (max depth 1 reached)" in next(p for p in script.prompts["REVIEWER"] if "Reviewed question q5" in p)
    assert s.q("q5").verdict == "insight"  # the reviewer had to conclude instead of digging deeper


def test_code_budget_wraps_up_and_still_reports(tmp_path, csv):
    runner, _ = make(tmp_path, csv)
    s = run(runner, max_code_runs=3)
    assert s.code_runs == 3 and "code-run budget used" in s.wrap_up_reason
    assert s.status == "done" and "## Not yet investigated" in s.report
    assert any(q.status == "todo" for q in s.questions)


def test_question_limit_and_duplicates_are_refused(tmp_path, csv):
    dup = {"verdict": "drill_down", "reasoning": "more", "follow_ups": [
        {"question": STRATEGY["questions"][1]["question"], "priority": 5},  # already queued
        {"question": "Which weekday has the lowest average order value?", "priority": 5},
        {"question": "Which customers placed the most orders in 2026-09?", "priority": 5}]}  # no slot left for this one
    script = Scripted({"REVIEWER": lambda m, info, base: final(info, dup) if "Reviewed question q1 " in prompt_of(m) else None})
    runner, _ = make(tmp_path, csv, script)
    s = run(runner, max_questions=5)
    msgs = [e.msg for e in s.events if e.kind == "rejected"]
    assert any("duplicates" in m for m in msgs) and any("question limit (5)" in m for m in msgs)
    assert len(s.questions) == 5
    # with no slots left, the reviewer is told so and concludes instead of asking for more
    assert s.q("q2").verdict == "insight" and s.q("q3").verdict == "insight"


# ----------------------------------------------------------------------------- grounding guards
def test_analyst_must_run_code_before_answering(tmp_path, csv):
    calls = {"n": 0}

    def lazy(messages, info, base):
        calls["n"] += 1
        if calls["n"] == 1:  # tries to answer from imagination first
            return final(info, {"answer": "Revenue is fine.", "key_numbers": {}, "confidence": "high"})
        return None
    runner, _ = make(tmp_path, csv, Scripted({"ANALYST": lazy}))
    s = run(runner, max_questions=1)
    q1 = s.q("q1")
    assert q1.runs and q1.runs[0].ok and "fell" in q1.analysis.answer


def test_numbers_not_produced_by_code_are_flagged(tmp_path, csv):
    def inventive(messages, info, base):
        reply = base(messages, info)
        part = reply.parts[0]
        if part.tool_name == info.output_tools[0].name:  # inflate the answer with a made-up figure
            args = part.args if isinstance(part.args, dict) else json.loads(part.args)
            args["key_numbers"] = {**args["key_numbers"], "churn_rate_pct": 37.77}
            return final(info, args)
        return reply
    runner, _ = make(tmp_path, csv, Scripted({"ANALYST": inventive}))
    s = run(runner, max_questions=1)
    a = s.q("q1").analysis
    assert a.confidence == "low" and "churn_rate_pct" in a.caveats[-1]
    assert any(e.kind == "guard" for e in s.events)


# ----------------------------------------------------------------------------- humans and durability
def test_human_question_jumps_the_queue_and_stop_wraps_up(tmp_path, csv):
    runner, _ = make(tmp_path, csv)
    state = runner.new_run()
    runner.ask(state.run_id, "Compare marketplace and web margins")
    original = runner.orchestrator._analyze

    def analyze_then_stop(st, q):  # the human asks to wrap up while the team is busy
        original(st, q)
        if q.origin == "human":
            runner.wrap_up(st.run_id)
    runner.orchestrator._analyze = analyze_then_stop
    s = runner.execute(state)
    human = next(q for q in s.questions if q.origin == "human")
    first = next(e.msg for e in s.events if e.kind == "select")
    assert human.id in first  # priority 5 + queued first → investigated before q1
    assert s.wrap_up_reason == "human asked to wrap up" and s.status == "done"
    assert sum(q.status == "done" for q in s.questions) == 1


def test_crash_then_resume_continues_without_redoing_analysis(tmp_path, csv):
    boom = {"armed": True}

    def flaky_reviewer(messages, info, base):
        if boom["armed"] and "Reviewed question q5 " in prompt_of(messages):
            boom["armed"] = False
            raise RuntimeError("provider outage")
        return None
    runner, _ = make(tmp_path, csv, Scripted({"REVIEWER": flaky_reviewer}))
    state = runner.new_run()
    with pytest.raises(RuntimeError):
        runner.execute(state)
    crashed = runner.state(state.run_id)
    assert crashed.status == "failed" and crashed.q("q5").status == "analyzed"
    runs_before = len(crashed.q("q5").runs)

    resumed = runner.prepare_resume(state.run_id)
    s = runner.execute(resumed)
    assert s.status == "done" and len(s.q("q5").runs) == runs_before  # reviewed from the checkpoint, not re-analysed
    assert all(c["found"] for c in scorecard([i.title for i in s.insights])[:3])
    assert runner.prepare_resume(state.run_id) is None  # a finished run can't be resumed


def test_unanswerable_question_fails_alone(tmp_path, csv):
    def stubborn(messages, info, base):  # never stops calling the tool → hits the request limit
        if "Question q2:" in prompt_of(messages):
            return ModelResponse(parts=[ToolCallPart("run_python", {"code": "result = 1"})])
        return None
    runner, _ = make(tmp_path, csv, Scripted({"ANALYST": stubborn}))
    s = run(runner, max_runs_per_question=2)
    assert s.q("q2").status == "failed" and s.status == "done"
    assert any(i.question_id != "q2" for i in s.insights)
