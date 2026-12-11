"""LLM-as-judge with a rubric. Scores are 1-5 and normalised to 0-1.

Practices that make judge scores more trustworthy:
* a fixed rubric with anchored score descriptions instead of "rate 1-10"
* the judge sees the reference answer AND the retrieved context, so it scores correctness and
  faithfulness separately
* the judge explains its reasoning before scoring (the "reason" field comes first)
* temperature 0, and ideally a different (or stronger) model than the one being evaluated
"""

from __future__ import annotations

import json
import re

from langchain_core.language_models import BaseChatModel

JUDGE_PROMPT = """You are an impartial evaluator of a question-answering assistant.

QUESTION: {question}
REFERENCE ANSWER: {reference}
RETRIEVED CONTEXT:
{context}
ASSISTANT ANSWER: {answer}

Score two criteria from 1 to 5:

correctness: does the answer agree with the reference answer?
  5 = fully correct and complete · 3 = partially correct or missing key details · 1 = wrong or contradicts the reference.
  If the reference says the information is not available, 5 = the assistant declined to answer, 1 = it invented an answer.

faithfulness: is every claim in the answer supported by the retrieved context?
  5 = every claim is supported · 3 = some unsupported details · 1 = mostly unsupported or hallucinated.
  Declining to answer counts as 5.

Respond with JSON only, reasoning first:
{{"reason": "<one or two sentences>", "correctness": <1-5>, "faithfulness": <1-5>}}"""


def judge(llm: BaseChatModel, question: str, reference: str, context: str, answer: str) -> dict:
    raw = str(llm.invoke(JUDGE_PROMPT.format(question=question, reference=reference, context=context or "(none)", answer=answer)).content)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}

    def score(key: str) -> float | None:
        try:
            value = int(data.get(key))
        except (TypeError, ValueError):
            return None
        return (min(max(value, 1), 5) - 1) / 4  # 1→0.0, 5→1.0

    return {"correctness": score("correctness"), "faithfulness": score("faithfulness"), "reason": str(data.get("reason", ""))[:500]}
