"""Typed contracts between the agents, and the durable run state.

Each agent's output is a Pydantic model (Pydantic AI validates it, and asks the model to retry when it doesn't validate).
The orchestrator only acts on validated objects, and the whole ``RunState`` is JSON-serialisable, so it is checkpointed
to SQLite after every step.
"""

from __future__ import annotations

import time
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------- budget
class Budget(BaseModel):
    max_questions: int = 12  # total questions ever queued (initial + follow-ups + human)
    max_depth: int = 3  # drill-down chain length, e.g. month → region → channel/version
    max_code_runs: int = 40  # sandbox executions across the run
    max_runs_per_question: int = 5  # how many times the analyst may run code for one question
    time_limit_s: float = 900.0


# ---------------------------------------------------------------------------- agent outputs
class Question(BaseModel):
    question: str = Field(min_length=8)
    rationale: str = ""
    priority: int = Field(3, ge=1, le=5)


class StrategyOut(BaseModel):
    """Strategist: the opening questions."""
    questions: list[Question] = Field(min_length=1, max_length=6)


class AnalysisOut(BaseModel):
    """Analyst: the answer to one question, backed by code it actually ran."""
    answer: str = Field(description="Direct answer with the specific numbers")
    key_numbers: dict[str, Union[float, int, str]] = Field(default_factory=dict,
                                                           description="The figures the answer rests on, e.g. {'sep_vs_aug_pct': -14.2}")
    method: str = Field("", description="One line: how it was computed")
    confidence: Literal["high", "medium", "low"] = "medium"
    caveats: list[str] = Field(default_factory=list)


class InsightOut(BaseModel):
    title: str = Field(min_length=5, description="Specific, with the key number")
    detail: str
    severity: Literal["high", "medium", "low"] = "medium"
    recommendation: str = ""


class Skip(BaseModel):
    id: str
    reason: str = ""


class ReviewOut(BaseModel):
    """Reviewer: decides what the result means for the investigation."""
    verdict: Literal["insight", "drill_down", "dead_end"]
    reasoning: str = Field(description="Why, referring to the numbers")
    insight: Optional[InsightOut] = None
    follow_ups: list[Question] = Field(default_factory=list, max_length=3)
    skip: list[Skip] = Field(default_factory=list, description="Queued question ids made redundant by this result")


# ---------------------------------------------------------------------------- run state
class CodeRun(BaseModel):
    code: str
    ok: bool
    output: str
    chart: Optional[dict[str, Any]] = None
    seconds: float = 0.0


class QState(BaseModel):
    id: str
    question: str
    rationale: str = ""
    priority: int = 3
    parent_id: Optional[str] = None
    depth: int = 0
    origin: str = "strategist"  # strategist | drill_down | human
    status: str = "todo"  # todo | analyzing | analyzed | done | failed | skipped
    analysis: Optional[AnalysisOut] = None
    verdict: str = ""
    review: str = ""
    runs: list[CodeRun] = Field(default_factory=list)
    note: str = ""


class Insight(BaseModel):
    id: str
    question_id: str
    title: str
    detail: str
    severity: str
    recommendation: str = ""
    key_numbers: dict[str, Any] = Field(default_factory=dict)
    chart: Optional[dict[str, Any]] = None
    code: str = ""


class Event(BaseModel):
    t: float = Field(default_factory=time.time)
    actor: str
    kind: str
    msg: str


class RunState(BaseModel):
    run_id: str
    goal: str
    budget: Budget = Field(default_factory=Budget)
    started_at: float = Field(default_factory=time.time)
    status: str = "running"  # running | done | failed | stopped
    phase: str = "profile"  # profile | plan | investigate | report | done
    profile: str = ""
    quality_warnings: list[str] = Field(default_factory=list)
    steering: list[str] = Field(default_factory=list)
    questions: list[QState] = Field(default_factory=list)
    insights: list[Insight] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    current_id: Optional[str] = None
    code_runs: int = 0
    llm_requests: int = 0
    tokens: int = 0
    wrap_up_reason: str = ""
    report: str = ""

    def q(self, qid: str) -> QState:
        return next(q for q in self.questions if q.id == qid)

    def log(self, actor: str, kind: str, msg: str) -> None:
        self.events.append(Event(actor=actor, kind=kind, msg=msg))
