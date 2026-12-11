"""Typed outputs for each crew task. CrewAI validates every agent's final answer against these models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class JobRequirements(BaseModel):
    title: str
    company: str = ""
    seniority: str = Field("", description="e.g. junior, mid, senior, lead")
    must_have_skills: list[str] = Field(default_factory=list, description="Hard requirements, short skill names")
    nice_to_have_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    ats_keywords: list[str] = Field(default_factory=list, description="Exact terms an applicant-tracking system will scan for")


class Evidence(BaseModel):
    requirement: str
    evidence: str = Field(description="Quote or close paraphrase from the resume that demonstrates the requirement")


class MatchReport(BaseModel):
    match_score: int = Field(ge=0, le=100)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list, description="Requirements with NO evidence in the resume")
    evidence: list[Evidence] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list, description="Gaps an interviewer is likely to probe")
    verdict: str = Field(description="One-paragraph recommendation: apply / apply with caveats / skip")


class TailoredBullet(BaseModel):
    original: str
    tailored: str
    keywords_added: list[str] = Field(default_factory=list)


class TailoredResume(BaseModel):
    headline: str
    summary: str
    bullets: list[TailoredBullet]
    skills_section: list[str] = Field(description="Skills ordered by relevance to this job; only skills the candidate has")
