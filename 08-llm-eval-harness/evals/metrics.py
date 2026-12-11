"""Metric functions. Pure Python, deterministic and unit-tested; no LLM involved."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

ABSTAIN = re.compile(r"could not find|couldn't find|not (?:in|available in) the knowledge base|don't know|do not know|no information", re.I)


# ----------------------------------------------------------------------------- retrieval
def hit_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    return float(any(src in relevant for src in retrieved[:k])) if relevant else math.nan


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return math.nan
    return len(set(retrieved[:k]) & set(relevant)) / len(set(relevant))


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    if not relevant:
        return math.nan
    for rank, src in enumerate(retrieved, 1):
        if src in relevant:
            return 1.0 / rank
    return 0.0


# ----------------------------------------------------------------------------- answers
def fact_recall(answer: str, facts: list[str]) -> float:
    """Share of required key facts that appear in the answer (case-insensitive)."""
    if not facts:
        return math.nan
    return sum(f.lower() in answer.lower() for f in facts) / len(facts)


def abstained(answer: str) -> bool:
    return bool(ABSTAIN.search(answer))


def abstention_correct(answer: str, category: str) -> float:
    """Unanswerable questions should get an abstention; answerable ones should not."""
    return float(abstained(answer) == (category == "unanswerable"))


# ----------------------------------------------------------------------------- SQL
def _normalise(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, str):
        return value.strip().lower()
    return value


def results_match(pred_rows: list[list[Any]] | None, gold_rows: list[list[Any]], ordered: bool = False) -> bool:
    """Execution accuracy: same result set, compared on values only (column names and order are ignored).

    Rows are compared as multisets (or in order, when the question implies an ordering). Each row
    is compared as a sorted multiset of values, so the column order of a correct query doesn't
    matter. Floats are rounded to 2 decimals.
    """
    if pred_rows is None:
        return False
    norm = lambda rows: [tuple(sorted((_normalise(v) for v in r), key=repr)) for r in rows]  # noqa: E731
    pred, gold = norm(pred_rows), norm(gold_rows)
    return pred == gold if ordered else Counter(pred) == Counter(gold)


# ----------------------------------------------------------------------------- aggregation
def mean(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(sum(clean) / len(clean), 4) if clean else None


def percentile(values: list[float], p: float) -> float | None:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    idx = min(len(clean) - 1, max(0, math.ceil(p / 100 * len(clean)) - 1))
    return round(clean[idx], 1)


def check_thresholds(metrics: dict[str, float | None], thresholds: dict[str, float]) -> list[str]:
    """Return human-readable failures. Metrics ending in 'latency' are upper bounds; the rest are lower bounds."""
    failures = []
    for name, limit in thresholds.items():
        value = metrics.get(name)
        if value is None:
            continue  # metric not computed in this mode (e.g. judge disabled)
        if name.endswith("latency_ms_p95"):
            if value > limit:
                failures.append(f"{name} = {value} > max {limit}")
        elif value < limit:
            failures.append(f"{name} = {value} < min {limit}")
    return failures
