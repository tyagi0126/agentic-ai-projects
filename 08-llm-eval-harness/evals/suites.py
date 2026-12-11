"""Evaluation suites for project 01 (Agentic RAG) and project 02 (NL2SQL agent).

The systems under test are imported straight from their project folders, so the harness always
evaluates the code that is in the repo, not a copy of it.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from evals import metrics as M
from evals.judge import judge

REPO = Path(__file__).resolve().parents[2]
RAG_PROJECT = REPO / "01-agentic-rag-langgraph"
SQL_PROJECT = REPO / "02-nl2sql-agent"
DATASETS = Path(__file__).resolve().parent / "datasets"

for project in (RAG_PROJECT, SQL_PROJECT):
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))


def load_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATASETS / name).read_text().splitlines() if line.strip()]


Progress = Callable[[str], None]


# ----------------------------------------------------------------------------- RAG
def run_rag_suite(
    *,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    judge_llm: BaseChatModel | None = None,
    k: int = 4,
    limit: int | None = None,
    progress: Progress = lambda _: None,
) -> dict[str, Any]:
    """mode = retrieval-only when llm is None (deterministic, no API key: suitable for a CI gate)."""
    from rag.graph import build_graph
    from rag.ingest import build_retriever, load_directory

    data = load_jsonl("rag_golden.jsonl")[:limit]
    retriever = build_retriever(load_directory(RAG_PROJECT / "data"), embeddings=embeddings, k=k)
    graph = build_graph(llm, retriever) if llm else None

    examples = []
    for ex in data:
        row: dict[str, Any] = {"id": ex["id"], "question": ex["question"], "category": ex["category"]}
        retrieved = [d.metadata["source"] for d in retriever.invoke(ex["question"])]
        row.update({
            "retrieved": retrieved,
            "hit@k": M.hit_at_k(retrieved, ex["sources"], k),
            "recall@k": M.recall_at_k(retrieved, ex["sources"], k),
            "rr": M.reciprocal_rank(retrieved, ex["sources"]),
        })
        if graph is not None:
            t0 = time.perf_counter()
            try:
                out = graph.invoke({"question": ex["question"], "chat_history": []})
                answer, docs, error = out.get("answer", ""), out.get("documents", []), None
            except Exception as exc:  # one failing example must not kill the whole run
                answer, docs, error = "", [], str(exc)
            row.update({
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "answer": answer,
                "error": error,
                "fact_recall": M.fact_recall(answer, ex["facts"]),
                "abstention_correct": M.abstention_correct(answer, ex["category"]),
                "steps": len(out.get("steps", [])) if error is None else None,
            })
            if judge_llm is not None and error is None:
                context = "\n\n".join(d.page_content for d in docs)
                row.update({f"judge_{key}": v for key, v in judge(judge_llm, ex["question"], ex["reference"], context, answer).items()})
        examples.append(row)
        progress(f"{ex['id']} done")

    answerable = [e for e in examples if e["category"] == "answerable"]
    metrics = {
        f"retrieval.hit_rate@{k}": M.mean([e["hit@k"] for e in answerable]),
        f"retrieval.recall@{k}": M.mean([e["recall@k"] for e in answerable]),
        "retrieval.mrr": M.mean([e["rr"] for e in answerable]),
    }
    if graph is not None:
        metrics.update({
            "answer.fact_recall": M.mean([e["fact_recall"] for e in answerable]),
            "answer.abstention_accuracy": M.mean([e["abstention_correct"] for e in examples]),
            "answer.error_rate": M.mean([float(e["error"] is not None) for e in examples]),
            "answer.latency_ms_p95": M.percentile([e["latency_ms"] for e in examples], 95),
        })
    if judge_llm is not None and graph is not None:
        metrics["judge.correctness"] = M.mean([e.get("judge_correctness") for e in examples])
        metrics["judge.faithfulness"] = M.mean([e.get("judge_faithfulness") for e in examples])
    return {"suite": "rag", "mode": "end-to-end" if graph else "retrieval-only", "metrics": metrics, "examples": examples}


# ----------------------------------------------------------------------------- NL2SQL
def run_sql_suite(*, llm: BaseChatModel, db_path: Path | None = None, limit: int | None = None, progress: Progress = lambda _: None) -> dict[str, Any]:
    from nl2sql.agent import build_agent
    from nl2sql.db import Database, seed_database

    db_path = db_path or (Path(__file__).resolve().parents[1] / "results" / "eval_retail.db")
    if not db_path.exists():
        seed_database(db_path)  # deterministic seed → stable gold answers
    db = Database(db_path)
    agent = build_agent(llm, db)

    def gold(sql: str) -> list[list[Any]]:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            return [list(r) for r in con.execute(sql).fetchall()]
        finally:
            con.close()

    examples = []
    for ex in load_jsonl("sql_golden.jsonl")[:limit]:
        t0 = time.perf_counter()
        try:
            out = agent.invoke({"question": ex["question"]})
            error = None
        except Exception as exc:
            out, error = {}, str(exc)
        rows = out.get("rows") if out.get("columns") else None
        examples.append({
            "id": ex["id"], "question": ex["question"], "gold_sql": ex["gold_sql"], "pred_sql": out.get("sql"),
            "attempts": out.get("attempts"), "error": error,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "executed": float(rows is not None),
            "exec_match": float(M.results_match(rows, gold(ex["gold_sql"]), ordered=ex.get("ordered", False))),
            "first_try": float(out.get("attempts") == 1),
        })
        progress(f"{ex['id']} done")

    return {
        "suite": "sql", "mode": "end-to-end",
        "metrics": {
            "sql.execution_accuracy": M.mean([e["exec_match"] for e in examples]),
            "sql.executable_rate": M.mean([e["executed"] for e in examples]),
            "sql.first_try_rate": M.mean([e["first_try"] for e in examples]),
            "sql.latency_ms_p95": M.percentile([e["latency_ms"] for e in examples], 95),
        },
        "examples": examples,
    }
