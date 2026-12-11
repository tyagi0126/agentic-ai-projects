"""Typed state and the schemas every LLM output is validated against.

The LLM's intermediate outputs (plans, findings, reflections, critiques) are *data that drives control flow*, so each
one is validated before the graph acts on it. Anything that doesn't validate is retried once, then replaced by a safe default.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired, Optional, TypedDict

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------- run budget
@dataclass
class Budget:
    max_research_steps: int = 8  # tasks researched before the agent must wrap up
    max_tasks: int = 14  # total tasks ever in the plan (stops runaway follow-up chains)
    max_depth: int = 2  # follow-up of a follow-up of an initial task, and no deeper
    max_revisions: int = 2  # draft → critique rounds
    time_limit_s: float = 900.0  # wall-clock limit for the whole run

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


# ---------------------------------------------------------------------------- graph state
class Task(TypedDict):
    id: str
    question: str
    rationale: str
    priority: int  # 1 (low) … 5 (urgent)
    status: str  # todo | doing | done | dropped
    origin: str  # initial | followup:<task id> | critic | human
    depth: int
    summary: str  # what the research found (filled when done)
    leads: NotRequired[list[str]]  # set by research, consumed by the next reflection


class Finding(TypedDict):
    task_id: str
    claim: str
    source_url: str
    confidence: str
    surprising: bool


class Event(TypedDict):
    t: float
    node: str
    kind: str
    msg: str


class ResearchState(TypedDict, total=False):
    goal: str
    budget: dict[str, Any]
    started_at: float
    plan: list[Task]
    current_task_id: Optional[str]
    findings: Annotated[list[Finding], operator.add]
    sources: dict[str, dict[str, Any]]  # url → {n, title, url, kind}
    events: Annotated[list[Event], operator.add]
    research_steps: int
    tasks_done_since_draft: int
    ready_to_draft: bool
    wrap_up: bool
    wrap_up_reason: str
    draft: str
    draft_version: int
    revisions: int
    critique: dict[str, Any]
    steering: Annotated[list[str], operator.add]
    llm_calls: int
    report: str
    status: str  # running | done


# ---------------------------------------------------------------------------- LLM output schemas
class PlannedTask(BaseModel):
    question: str = Field(min_length=5)
    rationale: str = ""
    priority: int = Field(3, ge=1, le=5)


class PlanOut(BaseModel):
    tasks: list[PlannedTask] = Field(min_length=1)


class SearchQuery(BaseModel):
    source: Literal["web", "wikipedia", "arxiv"]
    query: str = Field(min_length=2)


class QueriesOut(BaseModel):
    queries: list[SearchQuery] = Field(min_length=1, max_length=4)


class ExtractedFinding(BaseModel):
    claim: str = Field(min_length=5)
    source_url: str
    confidence: Literal["high", "medium", "low"] = "medium"
    surprising: bool = False


class ExtractOut(BaseModel):
    findings: list[ExtractedFinding] = Field(default_factory=list)
    summary: str = ""
    leads: list[str] = Field(default_factory=list)  # threads worth following that the agent noticed


class NewTask(PlannedTask):
    parent_id: Optional[str] = None  # the task whose findings motivated this follow-up


class Drop(BaseModel):
    id: str
    reason: str = ""


class Reprioritize(BaseModel):
    id: str
    priority: int = Field(ge=1, le=5)


class ReflectOut(BaseModel):
    reasoning: str = ""
    new_tasks: list[NewTask] = Field(default_factory=list)
    drop: list[Drop] = Field(default_factory=list)
    reprioritize: list[Reprioritize] = Field(default_factory=list)
    ready_to_draft: bool = False


class Gap(BaseModel):
    question: str = Field(min_length=5)
    rationale: str = ""


class CritiqueOut(BaseModel):
    score: int = Field(ge=1, le=10)
    verdict: Literal["publish", "research_more"]
    gaps: list[Gap] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
