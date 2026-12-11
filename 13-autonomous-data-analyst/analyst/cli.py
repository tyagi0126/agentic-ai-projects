"""Run the autonomous analyst team from a terminal and watch it work.

    python -m analyst.cli                                   # default goal on the bundled dataset
    python -m analyst.cli --goal "Why did margin fall?" --questions 10 --depth 3 --minutes 15
    python -m analyst.cli --resume 20261203-101500-ab12     # continue a crashed or interrupted run
    LLM_PROVIDER=demo python -m analyst.cli                 # offline, no API key
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from analyst.models import Budget
from analyst.runner import DEFAULT_GOAL, Runner

ICONS = {"start": "🚀", "profile": "🧾", "quality": "⚠️ ", "question": "❓", "select": "🎯", "code": "🐍", "code_error": "💥",
         "answer": "💬", "review": "🧐", "insight": "💡", "skip": "⏭️ ", "rejected": "🚫", "guard": "🛡 ", "human": "🙋",
         "wrap_up": "⏱ ", "done": "✅", "warning": "⚠️ ", "resume": "▶️ ", "error": "❌"}


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--goal", default=DEFAULT_GOAL)
    p.add_argument("--questions", type=int, default=12, help="max questions (initial + drill-downs)")
    p.add_argument("--depth", type=int, default=3, help="max drill-down depth")
    p.add_argument("--code-runs", type=int, default=40)
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--resume", metavar="RUN_ID")
    args = p.parse_args()

    runner = Runner(os.getenv("ANALYST_DB", "data/runs.db"))
    if args.resume:
        run_id = args.resume
        if not runner.resume(run_id, extra_seconds=args.minutes * 60):
            print(runner.state(run_id).report or "Run already finished.")
            return
    else:
        run_id = runner.start(args.goal, Budget(max_questions=args.questions, max_depth=args.depth,
                                                max_code_runs=args.code_runs, time_limit_s=args.minutes * 60))
    print(f"run {run_id}  (watch and steer it in the UI: streamlit run app.py)\n")
    seen = 0
    while True:
        alive = runner.is_alive(run_id)
        state = runner.state(run_id)
        for e in state.events[seen:]:
            print(f"{ICONS.get(e.kind, '• ')} {e.actor:<12} {e.msg}", flush=True)
        seen = len(state.events)
        if not alive:
            break
        time.sleep(0.5)

    if state.report:
        out = Path("data") / f"report_{run_id}.md"
        out.write_text(state.report)
        print(f"\n{'=' * 80}\n{state.report}\nSaved to {out}")
    else:
        print(f"\nRun {state.status}. Resume it with: python -m analyst.cli --resume {run_id}")


if __name__ == "__main__":
    main()
