"""Read-only guard for LLM-generated Cypher.

There is no maintained Python Cypher parser, so the guard works on a
*sanitised* copy of the query. It removes string literals, comments and
backtick-quoted names first, so a value like 'CREATE' inside a string can't
trigger a false positive. Then it rejects any write or administrative clause.
This is layer 1. Layer 2 is that queries run in a READ transaction, where
Neo4j itself refuses writes.
"""

from __future__ import annotations

import re

FORBIDDEN = [
    r"\bCREATE\b", r"\bMERGE\b", r"\bDELETE\b", r"\bDETACH\b", r"\bSET\b", r"\bREMOVE\b",
    r"\bDROP\b", r"\bLOAD\s+CSV\b", r"\bFOREACH\b", r"\bCALL\b", r"\bGRANT\b", r"\bDENY\b",
    r"\bREVOKE\b", r"\bALTER\b", r"\bSTART\s+DATABASE\b", r"\bSTOP\s+DATABASE\b", r"\bTERMINATE\b",
]
_FORBIDDEN_RE = re.compile("|".join(FORBIDDEN), re.IGNORECASE)
_STRINGS = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_BACKTICKS = re.compile(r"`[^`]*`")
_LIMIT = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.IGNORECASE)


class UnsafeCypherError(ValueError):
    pass


def strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip().rstrip(";").strip()


def validate_cypher(cypher: str, max_rows: int = 50) -> str:
    cypher = strip_fences(cypher)
    if not cypher:
        raise UnsafeCypherError("Empty query.")
    sanitized = _BACKTICKS.sub("``", _STRINGS.sub("''", _COMMENTS.sub(" ", cypher)))
    if ";" in sanitized:
        raise UnsafeCypherError("Multiple statements are not allowed.")
    if not re.match(r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH|UNWIND|RETURN)\b", sanitized, re.IGNORECASE):
        raise UnsafeCypherError("Query must start with MATCH, OPTIONAL MATCH, WITH, UNWIND or RETURN.")
    hit = _FORBIDDEN_RE.search(sanitized)
    if hit:
        raise UnsafeCypherError(f"Forbidden clause: {hit.group(0).upper()} (read-only queries only).")
    if not re.search(r"\bRETURN\b", sanitized, re.IGNORECASE):
        raise UnsafeCypherError("Query must RETURN something.")

    limit = _LIMIT.search(sanitized.strip())
    if limit is None:
        cypher = f"{cypher}\nLIMIT {max_rows}"
    elif int(limit.group(1)) > max_rows:
        cypher = _LIMIT.sub(f"LIMIT {max_rows}", cypher.strip())
    return cypher
