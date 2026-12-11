"""Offline tests: a scripted CrewAI LLM replays each agent's final answer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from crewai.llms.base_llm import BaseLLM

from job_crew.crew import run_crew
from job_crew.guardrails import fabricated_skills, keyword_coverage, mentions
from job_crew.tools import ResumeSearchTool

DATA = Path(__file__).resolve().parent.parent / "data"
RESUME = (DATA / "sample_resume.md").read_text()
JOB = (DATA / "sample_job.md").read_text()


class ScriptedLLM(BaseLLM):
    replies: list[str] = []
    prompts: list[Any] = []

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None, **kw):
        self.prompts.append(messages)
        return self.replies.pop(0)

    def supports_function_calling(self) -> bool:
        return False


def final(obj) -> str:
    return "Thought: I have what I need.\nFinal Answer: " + (json.dumps(obj) if not isinstance(obj, str) else obj)


REQUIREMENTS = {
    "title": "Senior AI Engineer", "company": "Lumina Health", "seniority": "senior",
    "must_have_skills": ["Python", "LangGraph", "RAG", "Qdrant", "FastAPI", "Docker", "SQL", "LLM evaluation"],
    "nice_to_have_skills": ["Kubernetes", "AWS", "Neo4j"], "responsibilities": ["Build agents"],
    "ats_keywords": ["LangGraph", "RAG", "FastAPI", "Snowflake", "Kubernetes", "human-in-the-loop"],
}
MATCH = {
    "match_score": 78, "matched_skills": ["Python", "LangGraph", "RAG", "Qdrant", "FastAPI", "Docker", "SQL"],
    "missing_skills": ["Kubernetes", "AWS", "Snowflake"],
    "evidence": [{"requirement": "LangGraph", "evidence": "Built a LangGraph agent … natural-language-to-SQL"}],
    "strengths": ["NL2SQL in production"], "risks": ["No cloud deployment experience"], "verdict": "Apply.",
}
BULLET = "Built a LangGraph agent for natural-language-to-SQL with human-in-the-loop review; cut analyst tickets by 35%"
FABRICATED_RESUME = {"headline": "AI Engineer", "summary": "Python engineer deploying LangGraph agents on Kubernetes",
                     "bullets": [{"original": "x", "tailored": BULLET}], "skills_section": ["Python", "LangGraph"]}
HONEST_RESUME = {"headline": "AI Engineer: Agentic Systems & RAG", "summary": "Python engineer shipping LangGraph agents, RAG and FastAPI services",
                 "bullets": [{"original": "x", "tailored": BULLET, "keywords_added": ["human-in-the-loop"]}],
                 "skills_section": ["Python", "LangGraph", "RAG", "Qdrant", "FastAPI", "Docker", "SQL"]}
LETTER = ("Dear Lumina Health hiring team,\n\n" + "I build production LangGraph agents and RAG systems. " * 20
          + "\n\nI have not yet used Kubernetes in production and am completing a course on it.\n\nBest regards,\nAlex")


def test_mentions_handles_symbols_and_word_boundaries():
    assert mentions("Skilled in C++ and CI/CD", "C++") and mentions("CI/CD pipelines", "CI/CD")
    assert not mentions("JavaScript developer", "Java")
    assert mentions("python, SQL", "Python")


def test_fabrication_detection_ignores_skills_already_in_resume():
    assert fabricated_skills("Deployed on Kubernetes with Neo4j", ["Kubernetes", "Neo4j"], RESUME) == ["Kubernetes"]


def test_honest_gap_statements_are_allowed():
    honest = "I build RAG systems. I have not yet used Kubernetes in production and am completing a course."
    assert fabricated_skills(honest, ["Kubernetes"], RESUME) == []
    assert fabricated_skills("Expert in Kubernetes. Learning Snowflake now.", ["Kubernetes", "Snowflake"], RESUME) == ["Kubernetes"]


def test_keyword_coverage():
    score, found, missing = keyword_coverage(RESUME, ["LangGraph", "Snowflake", "FastAPI", "fastapi"])
    assert (score, found, missing) == (66.7, ["LangGraph", "FastAPI"], ["Snowflake"])


def test_resume_search_tool():
    tool = ResumeSearchTool(resume_text=RESUME)
    assert "Qdrant" in tool.run(term="Qdrant")
    assert tool.run(term="Kubernetes").startswith("No evidence")


def test_crew_end_to_end_with_guardrail_retry():
    llm = ScriptedLLM(model="scripted", replies=[
        final(REQUIREMENTS), final(MATCH),
        final(FABRICATED_RESUME),  # claims Kubernetes, so the guardrail rejects it and the task is retried
        final(HONEST_RESUME),
        final(LETTER),
    ])
    done: list[str] = []
    kit = run_crew(llm, JOB, RESUME, on_task_done=done.append)

    assert llm.replies == []  # exactly one retry happened
    assert any("Kubernetes" in str(p) and "no evidence" in str(p) for p in llm.prompts[3:4])  # feedback reached the agent
    assert kit.requirements.company == "Lumina Health" and kit.match.match_score == 78
    assert kit.resume.headline.startswith("AI Engineer: Agentic")
    assert kit.ats_after > kit.ats_before and "Snowflake" in kit.ats_missing_after
    assert done == ["analyst", "matcher", "tailor", "writer"]
    assert "# Application kit: Senior AI Engineer @ Lumina Health" in kit.to_markdown()
