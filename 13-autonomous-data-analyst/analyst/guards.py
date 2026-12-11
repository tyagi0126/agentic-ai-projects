"""Cheap, deterministic checks on what the agents produce."""

from __future__ import annotations

import re
from typing import Any

STOPWORDS = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "what", "how", "which", "does",
             "do", "with", "by", "its", "their", "from", "as", "be", "that", "this", "vs", "any", "there", "did", "was"}


def is_duplicate(question: str, existing: list[str], threshold: float = 0.7) -> bool:
    def tok(s: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9.\-]+", s.lower()) if w not in STOPWORDS}
    a = tok(question)
    return any(a and (b := tok(o)) and len(a & b) / len(a | b) >= threshold for o in existing)


def ungrounded_numbers(numbers: dict[str, Any], outputs: str) -> list[str]:
    """Key numbers that don't appear (allowing rounding, or a ×100 for percentages) in any code output."""
    found = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", outputs.replace(",", ""))]

    def close(a: float, b: float) -> bool:
        return abs(a - b) <= max(0.051, 0.01 * abs(b))
    bad = []
    for k, v in numbers.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if not any(close(v, f) or close(v, f * 100) or close(v, f / 100) for f in found):
            bad.append(k)
    return bad
