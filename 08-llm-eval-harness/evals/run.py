"""Eval CLI: run suites, save results (JSON + Markdown) and fail the build on regressions.

    python -m evals.run --suite rag --mode retrieval      # no LLM: deterministic CI gate
    python -m evals.run --suite rag                       # end-to-end + LLM judge
    python -m evals.run --suite sql
    python -m evals.run --suite all --no-judge --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evals.metrics import check_thresholds

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
THRESHOLDS = json.loads((ROOT / "thresholds.json").read_text())


def to_markdown(result: dict[str, Any], failures: list[str]) -> str:
    lines = [
        f"# Eval report: {result['suite']} ({result['mode']})",
        f"Run `{result['run_id']}` · model `{result['config'].get('model')}` · {len(result['examples'])} examples",
        "",
        "| Metric | Value | Threshold |",
        "|---|---|---|",
    ]
    thresholds = THRESHOLDS.get(result["suite"], {})
    for name, value in result["metrics"].items():
        lines.append(f"| {name} | {value if value is not None else '–'} | {thresholds.get(name, '')} |")
    lines += ["", "**Gate: ✅ passed**" if not failures else "**Gate: ❌ failed**\n" + "\n".join(f"- {f}" for f in failures)]
    bad = [e for e in result["examples"] if e.get("hit@k") == 0 or e.get("exec_match") == 0 or e.get("fact_recall") == 0
           or e.get("abstention_correct") == 0 or e.get("error")]
    if bad:
        lines += ["", "## Failing examples", ""]
        lines += [f"- **{e['id']}** {e['question']}" + (f" (error: {e['error']})" if e.get("error") else "") for e in bad]
    return "\n".join(lines) + "\n"


def save(result: dict[str, Any], failures: list[str]) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    stem = RESULTS_DIR / f"{result['suite']}_{result['mode']}_{result['run_id']}"
    result["gate"] = {"passed": not failures, "failures": failures}
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, default=str))
    stem.with_suffix(".md").write_text(to_markdown(result, failures))
    return stem.with_suffix(".json")


def evaluate(suite: str, mode: str, judge_enabled: bool, limit: int | None) -> tuple[dict, list[str]]:
    from evals.suites import run_rag_suite, run_sql_suite

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    provider = os.getenv("LLM_PROVIDER", "groq")
    config: dict[str, Any] = {"provider": provider, "model": os.getenv("LLM_MODEL") or "(provider default)", "limit": limit}

    llm = judge_llm = None
    if mode == "e2e":
        sys.path.insert(0, str(ROOT.parent / "01-agentic-rag-langgraph"))
        from rag.llm import get_chat_model

        llm = get_chat_model()
        judge_llm = get_chat_model() if judge_enabled else None
    elif suite == "sql":
        raise SystemExit("The SQL suite needs an LLM (mode e2e).")
    else:
        config["model"] = "n/a (retrieval only)"

    log = lambda msg: print(f"  {msg}", flush=True)  # noqa: E731
    if suite == "rag":
        result = run_rag_suite(llm=llm, judge_llm=judge_llm, limit=limit, progress=log)
    else:
        result = run_sql_suite(llm=llm, limit=limit, progress=log)
    result.update({"run_id": run_id, "config": config, "timestamp": datetime.now(UTC).isoformat()})
    return result, check_thresholds(result["metrics"], THRESHOLDS.get(suite, {}))


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", choices=["rag", "sql", "all"], default="rag")
    parser.add_argument("--mode", choices=["e2e", "retrieval"], default="e2e", help="retrieval = RAG retrieval metrics only, no LLM")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge scoring")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    suites = ["rag", "sql"] if args.suite == "all" else [args.suite]
    any_failed = False
    for suite in suites:
        if suite == "sql" and args.mode == "retrieval":
            continue
        print(f"▶ {suite} ({args.mode})")
        result, failures = evaluate(suite, args.mode, not args.no_judge, args.limit)
        path = save(result, failures)
        for name, value in result["metrics"].items():
            print(f"  {name:<32} {value}")
        print(f"  gate: {'PASSED' if not failures else 'FAILED → ' + '; '.join(failures)}\n  saved {path}")
        any_failed |= bool(failures)
    sys.exit(1 if any_failed else 0)


if __name__ == "__main__":
    main()
