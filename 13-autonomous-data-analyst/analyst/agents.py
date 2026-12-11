"""The agent team (Pydantic AI): strategist, analyst (with a sandboxed Python tool), reviewer and reporter.

Each agent has a typed ``output_type``, so the orchestrator gets validated objects, not prose to parse. The analyst is
the only agent with a tool, and an output validator refuses an answer until code has actually run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic_ai import Agent, ModelRetry, RunContext

from analyst import prompts
from analyst.guards import ungrounded_numbers
from analyst.models import AnalysisOut, CodeRun, ReviewOut, StrategyOut
from analyst.sandbox import Sandbox


@dataclass
class AnalystDeps:
    sandbox: Sandbox
    max_runs: int  # per question
    global_left: int  # across the run
    runs: list[CodeRun] = field(default_factory=list)
    on_run: Optional[Callable[[CodeRun], None]] = None  # live progress: the orchestrator checkpoints each execution
    grounding_retry_used: bool = False


@dataclass
class Team:
    strategist: Agent[None, StrategyOut]
    analyst: Agent[AnalystDeps, AnalysisOut]
    reviewer: Agent[None, ReviewOut]
    reporter: Agent[None, str]


def build_team(model: Any) -> Team:
    strategist = Agent(model, output_type=StrategyOut, instructions=prompts.STRATEGIST, retries=2, name="strategist")
    analyst = Agent(model, output_type=AnalysisOut, deps_type=AnalystDeps, instructions=prompts.ANALYST, retries=2,
                    name="analyst")
    reviewer = Agent(model, output_type=ReviewOut, instructions=prompts.REVIEWER, retries=2, name="reviewer")
    reporter = Agent(model, output_type=str, instructions=prompts.REPORTER, retries=1, name="reporter")

    @analyst.tool
    def run_python(ctx: RunContext[AnalystDeps], code: str) -> str:
        """Run pandas code against `df` in the sandbox. Set `result` (and optionally `chart`).
        Returns `result` as JSON, the captured stdout, or the error message."""
        d = ctx.deps
        if len(d.runs) >= d.max_runs or d.global_left <= 0:
            return "Code-run budget used up. Give your final answer now from the results you already have."
        res = d.sandbox.run(code)
        run = CodeRun(code=code, ok=res.ok, output=res.for_llm(), chart=res.chart, seconds=res.seconds)
        d.runs.append(run)
        d.global_left -= 1
        if d.on_run:
            d.on_run(run)
        return run.output

    @analyst.output_validator
    def must_be_computed(ctx: RunContext[AnalystDeps], out: AnalysisOut) -> AnalysisOut:
        budget_left = len(ctx.deps.runs) < ctx.deps.max_runs and ctx.deps.global_left > 0
        if budget_left and not any(r.ok for r in ctx.deps.runs):
            raise ModelRetry("You have not run any code successfully yet. Use run_python: every number must come from code.")
        bad = ungrounded_numbers(out.key_numbers, "\n".join(r.output for r in ctx.deps.runs if r.ok))
        if bad and not ctx.deps.grounding_retry_used:  # one chance to fix; after that the orchestrator flags it
            ctx.deps.grounding_retry_used = True
            raise ModelRetry(f"These key_numbers do not appear in any code output: {bad}. Report only figures your code "
                             "printed or put in `result` (run more code if needed).")
        return out

    return Team(strategist, analyst, reviewer, reporter)
