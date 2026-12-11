"""Run the autonomous researcher from a terminal and watch it think.

    python -m research_agent.cli "How close are solid-state batteries to mass-market EVs?" --steps 8 --minutes 15
    python -m research_agent.cli --resume 20261203-101500-ab12      # continue a crashed or interrupted run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from research_agent.models import Budget
from research_agent.runner import Runner

ICONS = {"plan": "🗺 ", "select": "🎯", "tool": "🔎", "tool_error": "⚠️ ", "findings": "📌", "leads": "🧵",
         "task_added": "➕", "task_dropped": "✂️ ", "reprioritized": "↕️ ", "rejected": "🚫", "reasoning": "💭",
         "draft_ready": "📝", "draft": "📝", "critique": "🧐", "human": "🙋", "wrap_up": "⏱ ", "guard": "🛡 ",
         "done": "✅", "warning": "⚠️ ", "info": "ℹ️ ", "start": "🚀"}


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("goal", nargs="?")
    p.add_argument("--steps", type=int, default=8, help="max research steps")
    p.add_argument("--depth", type=int, default=2, help="max follow-up depth")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--guidance", default="", help="initial human guidance")
    p.add_argument("--resume", metavar="RUN_ID")
    args = p.parse_args()
    if not args.goal and not args.resume:
        p.error("give a goal or --resume RUN_ID")

    runner = Runner(os.getenv("RESEARCH_DB", "data/runs.db"))
    if args.resume:
        run_id, payload = args.resume, None
        if not runner.prepare_resume(run_id, extra_seconds=args.minutes * 60):
            print(runner.state(run_id).get("report", "Run already finished."))
            return
    else:
        run_id, payload = runner.new_run(args.goal, Budget(max_research_steps=args.steps, max_depth=args.depth,
                                                           time_limit_s=args.minutes * 60), args.guidance)
    print(f"run {run_id}  (steer it from the UI: streamlit run app.py)\n")
    for update in runner.stream(run_id, payload):
        for node, delta in update.items():
            for e in (delta or {}).get("events", []):
                print(f"{ICONS.get(e['kind'], '• ')} [{node}] {e['msg']}", flush=True)

    report = runner.state(run_id).get("report", "")
    out = Path("data") / f"report_{run_id}.md"
    out.write_text(report)
    print(f"\n{'=' * 80}\n{report}\nSaved to {out}")


if __name__ == "__main__":
    sys.exit(main())
