"""Offline tests: metric maths, judge parsing, suites driven by fake LLMs, and the CI gate."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evals import metrics as M
from evals.judge import judge
from evals.suites import load_jsonl, run_rag_suite, run_sql_suite

ROOT = Path(__file__).resolve().parents[1]


def test_retrieval_metrics():
    assert M.hit_at_k(["a", "b", "c"], ["c"], 2) == 0.0 and M.hit_at_k(["a", "b", "c"], ["c"], 3) == 1.0
    assert M.recall_at_k(["a", "b"], ["a", "x"], 2) == 0.5
    assert M.reciprocal_rank(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)
    assert math.isnan(M.reciprocal_rank(["a"], []))  # unanswerable questions are excluded, not scored 0


def test_answer_metrics():
    assert M.fact_recall("You can carry forward up to 10 days", ["10", "31 March"]) == 0.5
    assert M.abstention_correct("I could not find that in the knowledge base.", "unanswerable") == 1.0
    assert M.abstention_correct("The CEO likes blue.", "unanswerable") == 0.0
    assert M.abstention_correct("I could not find it.", "answerable") == 0.0


def test_sql_result_matching():
    gold = [["North", 82], ["East", 76]]
    assert M.results_match([[76, "east"], [82, "North"]], gold)          # row order, column order, case
    assert not M.results_match([["North", 82]], gold)                     # missing row
    assert M.results_match([[1.004]], [[1.0]])                            # float tolerance
    assert not M.results_match([["b", 1], ["a", 2]], [["a", 2], ["b", 1]], ordered=True)
    assert not M.results_match(None, gold)


def test_aggregation_and_gate():
    assert M.mean([1.0, 0.0, float("nan"), None]) == 0.5
    assert M.percentile([100, 200, 300, 400], 95) == 400
    failures = M.check_thresholds({"a": 0.7, "b": None, "x.latency_ms_p95": 900}, {"a": 0.8, "b": 0.9, "x.latency_ms_p95": 500})
    assert failures == ["a = 0.7 < min 0.8", "x.latency_ms_p95 = 900 > max 500"]


def test_judge_parsing_and_normalisation():
    llm = FakeListChatModel(responses=['Sure: {"reason": "ok", "correctness": 5, "faithfulness": 3}'])
    assert judge(llm, "q", "r", "c", "a") == {"correctness": 1.0, "faithfulness": 0.5, "reason": "ok"}
    assert judge(FakeListChatModel(responses=["garbage"]), "q", "r", "c", "a")["correctness"] is None


def test_datasets_are_well_formed():
    rag, sql = load_jsonl("rag_golden.jsonl"), load_jsonl("sql_golden.jsonl")
    assert len({e["id"] for e in rag}) == len(rag) and len({e["id"] for e in sql}) == len(sql)
    assert all(e["category"] in ("answerable", "unanswerable") for e in rag)
    assert all((e["category"] == "unanswerable") == (not e["sources"]) for e in rag)


def test_rag_suite_end_to_end_with_fake_llms():
    # Example 1: answerable → route, grade, generate, grounding. Example 2: … same, but the assistant hallucinates.
    flow = lambda ans: ['{"route": "vectorstore", "standalone_question": "q"}', '{"relevant": [1]}', ans, '{"grounded": "yes"}']  # noqa: E731
    llm = FakeListChatModel(responses=flow("Up to 10 days carry forward [1].") + flow("You get 20 sick days."))
    judge_llm = FakeListChatModel(responses=[
        '{"reason": "correct", "correctness": 5, "faithfulness": 5}',
        '{"reason": "wrong number", "correctness": 1, "faithfulness": 1}',
    ])
    result = run_rag_suite(embeddings=DeterministicFakeEmbedding(size=64), llm=llm, judge_llm=judge_llm, limit=2)
    m = result["metrics"]
    assert result["mode"] == "end-to-end"
    assert m["answer.fact_recall"] == 0.5 and m["judge.correctness"] == 0.5 and m["answer.error_rate"] == 0.0
    assert result["examples"][1]["judge_reason"] == "wrong number"


def test_sql_suite_execution_accuracy(tmp_path):
    gold = load_jsonl("sql_golden.jsonl")[:2]
    responses = [
        '{"tables": ["customers"]}', gold[0]["gold_sql"], "Customers per region.",        # correct
        '{"tables": ["orders"]}', "SELECT channel, COUNT(*) FROM orders GROUP BY channel", "Wrong query.",  # wrong
    ]
    result = run_sql_suite(llm=FakeListChatModel(responses=responses), db_path=tmp_path / "eval.db", limit=2)
    assert result["metrics"]["sql.execution_accuracy"] == 0.5
    assert result["metrics"]["sql.executable_rate"] == 1.0
    assert [e["exec_match"] for e in result["examples"]] == [1.0, 0.0]


def test_cli_gate_exit_code(tmp_path, monkeypatch):
    """The CLI exits non-zero when a threshold is missed, which is what fails a CI job."""
    from evals import run as cli

    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(cli, "THRESHOLDS", {"rag": {"retrieval.mrr": 1.01}})  # impossible threshold
    monkeypatch.setattr(sys, "argv", ["evals.run", "--suite", "rag", "--mode", "retrieval", "--limit", "3"])
    monkeypatch.setattr("evals.suites.run_rag_suite", lambda **kw: run_rag_suite(embeddings=DeterministicFakeEmbedding(size=64), **kw))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["gate"]["passed"] is False and saved["suite"] == "rag"
    assert next(tmp_path.glob("*.md")).read_text().startswith("# Eval report: rag")


def test_module_entrypoint_help():
    out = subprocess.run([sys.executable, "-m", "evals.run", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "--suite" in out.stdout
