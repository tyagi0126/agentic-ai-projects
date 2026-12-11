"""Runs research jobs in the background, durably.

* Each run is a LangGraph *thread* checkpointed to SQLite after every node. If the process dies mid-run
  (container restart, provider outage), ``resume()`` continues from the last completed node without redoing finished research.
* Runs execute on background threads, so the UI stays responsive and reads live progress from the checkpoint.
* Steering and "wrap up" requests go through the ``RunStore`` inbox and are picked up at the next reflection.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.graph import RECURSION_LIMIT, build_graph
from research_agent.models import Budget
from research_agent.store import RunStore


class Runner:
    def __init__(self, db_path: str | Path, llm_factory: Optional[Callable[[], Any]] = None,
                 tools_factory: Optional[Callable[[], Any]] = None):
        if llm_factory is None and os.getenv("LLM_PROVIDER", "").lower() == "demo":
            from research_agent.demo import DemoLLM, DemoToolBox

            llm_factory, tools_factory = DemoLLM, tools_factory or DemoToolBox
        if llm_factory is None:
            from research_agent.llm import get_chat_model

            llm_factory = get_chat_model
        if tools_factory is None:
            from research_agent.tools import ToolBox

            tools_factory = ToolBox
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.store = RunStore(db_path)
        self.saver = SqliteSaver(sqlite3.connect(str(db_path), check_same_thread=False))
        self.saver.setup()
        self.graph = build_graph(llm_factory(), tools_factory(), self.store, self.saver)
        self._threads: dict[str, threading.Thread] = {}

    @staticmethod
    def config(run_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}

    # ------------------------------------------------------------------ lifecycle
    def new_run(self, goal: str, budget: Budget, guidance: str = "") -> tuple[str, dict[str, Any]]:
        run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.store.create_run(run_id, goal, json.dumps(budget.as_dict()))
        payload = {"goal": goal, "budget": budget.as_dict(), "started_at": time.time(), "llm_calls": 0,
                   "steering": [guidance] if guidance else [], "findings": [], "events": []}
        return run_id, payload

    def stream(self, run_id: str, payload: Optional[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """Run (payload) or resume (payload=None) synchronously, yielding each node's update."""
        try:
            for update in self.graph.stream(payload, self.config(run_id), stream_mode="updates"):
                yield update
            self.store.set_status(run_id, "done" if self.state(run_id).get("status") == "done" else "stopped")
        except Exception as e:
            self.store.set_status(run_id, "failed", f"{type(e).__name__}: {e}")
            raise

    def start(self, goal: str, budget: Budget, guidance: str = "") -> str:
        run_id, payload = self.new_run(goal, budget, guidance)
        self._launch(run_id, payload)
        return run_id

    def prepare_resume(self, run_id: str, extra_seconds: float = 600) -> bool:
        """Get a failed or interrupted run ready to continue from its last checkpoint. The time budget is extended,
        because the clock kept running while the run was down. Returns False if the run already finished."""
        state = self.state(run_id)
        if not state:
            raise ValueError(f"Unknown run {run_id}")
        if state.get("status") == "done":
            return False
        b = dict(state["budget"])
        b["time_limit_s"] = (time.time() - state["started_at"]) + extra_seconds
        self.graph.update_state(self.config(run_id), {"budget": b})
        self.store.set_status(run_id, "running")
        return True

    def resume(self, run_id: str, extra_seconds: float = 600) -> None:
        if self.prepare_resume(run_id, extra_seconds):
            self._launch(run_id, None)

    def _launch(self, run_id: str, payload: Optional[dict[str, Any]]) -> None:
        def work():
            try:
                for _ in self.stream(run_id, payload):
                    pass
            except Exception:  # already recorded in the store by stream()
                pass

        t = threading.Thread(target=work, name=f"research-{run_id}", daemon=True)
        self._threads[run_id] = t
        t.start()

    # ------------------------------------------------------------------ observation & steering
    def state(self, run_id: str) -> dict[str, Any]:
        return dict(self.graph.get_state(self.config(run_id)).values or {})

    def is_alive(self, run_id: str) -> bool:
        t = self._threads.get(run_id)
        return bool(t and t.is_alive())

    def steer(self, run_id: str, text: str) -> None:
        self.store.send(run_id, text, "steer")

    def wrap_up(self, run_id: str) -> None:
        self.store.send(run_id, "wrap up now", "stop")

    def wait(self, run_id: str, timeout: float = 60) -> None:
        t = self._threads.get(run_id)
        if t:
            t.join(timeout)
