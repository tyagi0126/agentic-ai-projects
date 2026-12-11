"""A four-agent CrewAI crew that turns (job description, resume) into an application kit.

  JD Analyst ─▶ Resume Matcher (tool: search_resume) ─▶ Resume Tailor ─▶ Cover-Letter Writer
  JobRequirements   MatchReport                         TailoredResume    Markdown letter
                         │ task callback stores missing skills
                         └──────────▶ truthfulness guardrails on the Tailor and the Writer (retry with feedback)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.llms.base_llm import BaseLLM

from job_crew.guardrails import keyword_coverage, make_truthfulness_guardrail
from job_crew.models import JobRequirements, MatchReport, TailoredResume
from job_crew.tools import ResumeSearchTool


@dataclass
class ApplicationKit:
    requirements: JobRequirements
    match: MatchReport
    resume: TailoredResume
    cover_letter: str
    ats_before: float
    ats_after: float
    ats_missing_after: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        r, m, t = self.requirements, self.match, self.resume
        bullets = "\n".join(f"- {b.tailored}" for b in t.bullets)
        return (
            f"# Application kit: {r.title} @ {r.company}\n\n"
            f"**Match score:** {m.match_score}/100 · **ATS keyword coverage:** {self.ats_before}% → {self.ats_after}%\n\n"
            f"## Verdict\n{m.verdict}\n\n## Missing skills\n{', '.join(m.missing_skills) or 'None'}\n\n"
            f"## Tailored resume\n### {t.headline}\n{t.summary}\n\n{bullets}\n\n**Skills:** {', '.join(t.skills_section)}\n\n"
            f"## Cover letter\n{self.cover_letter}\n"
        )


def build_crew(llm: BaseLLM, resume_text: str, on_task_done: Callable[[str], None] | None = None) -> Crew:
    state: dict[str, Any] = {}  # shared between task callbacks and guardrails

    analyst = Agent(
        role="Job Description Analyst",
        goal="Extract precise, structured hiring requirements from job descriptions",
        backstory="A technical recruiter who has screened thousands of AI/ML roles and knows what hiring managers really filter on.",
        llm=llm, allow_delegation=False, verbose=False,
    )
    matcher = Agent(
        role="Resume Matcher",
        goal="Objectively compare a resume against requirements, citing evidence for every match",
        backstory="A hiring manager who never gives credit without evidence. You verify each skill with the search_resume tool.",
        llm=llm, tools=[ResumeSearchTool(resume_text=resume_text)], allow_delegation=False, verbose=False,
    )
    tailor = Agent(
        role="Resume Tailor",
        goal="Rewrite resume content so it targets the job, using the job's keywords, without inventing anything",
        backstory="An executive resume writer known for quantified, truthful, ATS-friendly bullets.",
        llm=llm, allow_delegation=False, verbose=False,
    )
    writer = Agent(
        role="Cover Letter Writer",
        goal="Write a concise, specific, honest cover letter",
        backstory="You write letters that hiring managers actually finish: concrete, warm, under 350 words.",
        llm=llm, allow_delegation=False, verbose=False,
    )

    def remember_match(output) -> None:
        if output.pydantic is not None:
            state["missing_skills"] = output.pydantic.missing_skills
        if on_task_done:
            on_task_done("matcher")

    analyse = Task(
        description="Analyse this job description and extract the structured requirements.\n\nJOB DESCRIPTION:\n{job_description}",
        expected_output="JSON matching the JobRequirements schema. Use short canonical skill names.",
        agent=analyst, output_pydantic=JobRequirements,
        callback=(lambda _: on_task_done("analyst")) if on_task_done else None,
    )
    match = Task(
        description=(
            "Compare the candidate's resume with the job requirements from the previous task. Use search_resume to verify "
            "each must-have skill. A skill is matched only if there is evidence.\n\nRESUME:\n{resume}"
        ),
        expected_output="JSON matching the MatchReport schema, with evidence quotes for each matched requirement.",
        agent=matcher, context=[analyse], output_pydantic=MatchReport, callback=remember_match,
    )
    tailor_task = Task(
        description=(
            "Rewrite the candidate's 5-7 most relevant resume bullets and the summary for this job. Mirror the job's "
            "keywords where the candidate genuinely has the skill. Quantify impact that is already in the resume. NEVER add "
            "skills listed as missing in the match report.\n\nRESUME:\n{resume}"
        ),
        expected_output="JSON matching the TailoredResume schema.",
        agent=tailor, context=[analyse, match], output_pydantic=TailoredResume,
        guardrail=make_truthfulness_guardrail(state, resume_text), guardrail_max_retries=2,
        callback=(lambda _: on_task_done("tailor")) if on_task_done else None,
    )
    letter = Task(
        description=(
            "Write a cover letter for this job: a specific hook about the company or role, two short paragraphs mapping "
            "the candidate's strongest evidence to the top requirements, one honest sentence about a gap with a plan to "
            "close it, and a confident close. Address it to the hiring team."
        ),
        expected_output="The cover letter in Markdown, 180-350 words, with no placeholders like [Company].",
        agent=writer, context=[analyse, match, tailor_task],
        guardrail=make_truthfulness_guardrail(state, resume_text, min_words=120, max_words=400), guardrail_max_retries=2,
        callback=(lambda _: on_task_done("writer")) if on_task_done else None,
    )
    return Crew(agents=[analyst, matcher, tailor, writer], tasks=[analyse, match, tailor_task, letter],
                process=Process.sequential, verbose=False)


def run_crew(llm: BaseLLM, job_description: str, resume: str, on_task_done: Callable[[str], None] | None = None) -> ApplicationKit:
    result = build_crew(llm, resume, on_task_done).kickoff(inputs={"job_description": job_description, "resume": resume})
    req, match, tailored, letter = (t for t in result.tasks_output)
    requirements: JobRequirements = req.pydantic
    keywords = requirements.ats_keywords + requirements.must_have_skills
    tailored_text = " ".join([tailored.pydantic.summary, *(b.tailored for b in tailored.pydantic.bullets), *tailored.pydantic.skills_section])
    before, _, _ = keyword_coverage(resume, keywords)
    after, _, missing_after = keyword_coverage(tailored_text, keywords)
    return ApplicationKit(requirements, match.pydantic, tailored.pydantic, letter.raw.strip(), before, after, missing_after)
