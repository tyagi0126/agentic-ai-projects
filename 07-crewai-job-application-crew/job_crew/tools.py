from __future__ import annotations

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from job_crew.guardrails import mentions


class ResumeSearchInput(BaseModel):
    term: str = Field(description="A skill, tool or keyword to look for, e.g. 'Kubernetes'")


class ResumeSearchTool(BaseTool):
    """Lets the matcher verify evidence instead of relying on its memory of a long resume."""

    name: str = "search_resume"
    description: str = "Search the candidate's resume for a skill or keyword. Returns the lines that mention it, or says there is no evidence."
    args_schema: type[BaseModel] = ResumeSearchInput
    resume_text: str = ""

    def _run(self, term: str) -> str:
        lines = [ln.strip(" -•\t") for ln in self.resume_text.splitlines() if ln.strip() and mentions(ln, term)]
        return "\n".join(f"- {ln}" for ln in lines[:8]) if lines else f"No evidence of '{term}' in the resume."
