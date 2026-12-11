"""Deterministic checks around the LLM agents.

* Truthfulness guardrails: a tailored resume or cover letter may NOT claim skills that the matcher
  found missing from the original resume. If one does, CrewAI sends the feedback back to the
  agent and retries the task.
* ATS keyword coverage: a plain-Python score, so "before vs after" isn't an LLM's opinion.
"""

import re
from collections.abc import Callable
from typing import Any, Tuple  # noqa: UP035 - CrewAI validates the literal Tuple[bool, Any] annotation


def mentions(text: str, term: str) -> bool:
    """Whole-word, case-insensitive match that also works for terms like 'C++' or 'CI/CD'."""
    return re.search(rf"(?<![\w+#]){re.escape(term.lower())}(?![\w+#])", text.lower()) is not None


_GAP_CUES = re.compile(
    r"\b(not yet|haven't|have not|no (?:prior|production|hands-on) |new to|learning|eager to learn|keen to learn|"
    r"currently (?:studying|completing)|course|certification in progress|plan to|ramp(?:ing)? up|gap)\b",
    re.IGNORECASE,
)


def fabricated_skills(text: str, missing_skills: list[str], resume_text: str) -> list[str]:
    """Missing skills that `text` presents as experience although the original resume never mentions them.

    The check works per sentence. A sentence that frames the skill as a gap ("I have not yet used
    Kubernetes and am completing a course") is honest and allowed.
    """
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    fake = []
    for skill in missing_skills:
        if not skill.strip() or mentions(resume_text, skill):
            continue
        if any(mentions(s, skill) and not _GAP_CUES.search(s) for s in sentences):
            fake.append(skill)
    return fake


def keyword_coverage(text: str, keywords: list[str]) -> tuple[float, list[str], list[str]]:
    # Case-insensitive dedupe that keeps the first spelling seen ("FastAPI" and "fastapi" count once).
    unique = list({k.strip().lower(): k.strip() for k in reversed(keywords) if k.strip()}.values())[::-1]
    found = [k for k in unique if mentions(text, k)]
    missing = [k for k in unique if k not in found]
    return (round(100 * len(found) / len(unique), 1) if unique else 0.0), found, missing


def make_truthfulness_guardrail(state: dict[str, Any], resume_text: str, *, min_words: int = 0, max_words: int = 10_000) -> Callable:
    """CrewAI function guardrail: returns (True, output) to accept or (False, feedback) to retry."""

    # No `from __future__ import annotations` in this module: CrewAI inspects this annotation at runtime.
    def guardrail(output) -> Tuple[bool, Any]:
        text = output.raw
        if output.pydantic is not None:
            text = output.pydantic.model_dump_json()
        words = len(output.raw.split())
        if not min_words <= words <= max_words:
            return False, f"Length is {words} words; it must be between {min_words} and {max_words}. Rewrite it."
        fake = fabricated_skills(text, state.get("missing_skills", []), resume_text)
        if fake:
            return False, (
                f"You claimed experience with {', '.join(fake)}, but the candidate's resume shows no evidence of it. "
                "Remove those claims. You may say the candidate is eager to learn them, but never imply existing experience."
            )
        return True, output

    return guardrail
