"""Runs investigations in background threads, durably. The UI and CLI read live state from the store."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from analyst.agents import build_team
from analyst.data import ensure_dataset, load
from analyst.models import Budget, RunState
from analyst.orchestrator import Orchestrator
from analyst.profile import profile
from analyst.sandbox import Sandbox
from analyst.store import Store

DEFAULT_GOAL = "Find what is hurting revenue and margin this year, explain the root causes, and recommend actions."


class Runner:
    def __init__(self, db_path: str | Path = "data/runs.db", csv_path: str | Path = "data/orders.csv",
                 model_factory: Optional[Callable[[], Any]] = None, clock: Callable[[], float] = time.time):
        if model_factory is None:
            from analyst.llm import get_model

            model_factory = get_model
        csv = ensure_dataset(csv_path)
        self.store = Store(db_path)
        self.sandbox = Sandbox(csv)
        self.orchestrator = Orchestrator(build_team(model_factory()), self.sandbox, self.store,
                                         profile_fn=lambda: profile(load(csv)), clock=clock)
        self._threads: dict[str, threading.Thread] = {}
        self.clock = clock

    def new_run(self, goal: str = DEFAULT_GOAL, budget: Optional[Budget] = None, guidance: str = "") -> RunState:
        state = RunState(run_id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4], goal=goal,
                         budget=budget or Budget(), started_at=self.clock(), steering=[guidance] if guidance else [])
        state.log("orchestrator", "start", f"Goal: {goal}")
        self.store.save(state)
        return state

    def execute(self, state: RunState) -> RunState:
        """Run (or continue) synchronously. On failure the state and error are saved, so it can be resumed."""
        try:
            return self.orchestrator.run(state)
        except Exception as e:
            state.status = "failed"
            state.log("orchestrator", "error", f"{type(e).__name__}: {e}"[:300])
            self.store.save(state, error=f"{type(e).__name__}: {e}")
            raise

    def start(self, goal: str = DEFAULT_GOAL, budget: Optional[Budget] = None, guidance: str = "") -> str:
        state = self.new_run(goal, budget, guidance)
        self._launch(state)
        return state.run_id

    def prepare_resume(self, run_id: str, extra_seconds: float = 600) -> Optional[RunState]:
        state = self.store.load(run_id)
        if state is None:
            raise ValueError(f"Unknown run {run_id}")
        if state.status == "done":
            return None
        state.status = "running"
        state.budget.time_limit_s = (self.clock() - state.started_at) + extra_seconds  # the clock ran while it was down
        state.log("orchestrator", "resume", f"Resuming from the '{state.phase}' phase")
        self.store.save(state)
        return state

    def resume(self, run_id: str, extra_seconds: float = 600) -> bool:
        state = self.prepare_resume(run_id, extra_seconds)
        if state:
            self._launch(state)
        return state is not None

    def _launch(self, state: RunState) -> None:
        def work():
            try:
                self.execute(state)
            except Exception:  # recorded by execute()
                pass
        t = threading.Thread(target=work, name=f"analyst-{state.run_id}", daemon=True)
        self._threads[state.run_id] = t
        t.start()

    # ----- observation & control
    def state(self, run_id: str) -> Optional[RunState]:
        return self.store.load(run_id)

    def is_alive(self, run_id: str) -> bool:
        t = self._threads.get(run_id)
        return bool(t and t.is_alive())

    def ask(self, run_id: str, question: str) -> None:
        self.store.send(run_id, question, "ask")

    def wrap_up(self, run_id: str) -> None:
        self.store.send(run_id, "wrap up", "stop")

    def wait(self, run_id: str, timeout: float = 120) -> None:
        t = self._threads.get(run_id)
        if t:
            t.join(timeout)
