"""SQL safety guard: never execute LLM-written SQL without it.

Uses a real SQL parser (sqlglot), not regexes, to enforce:
  * exactly one statement
  * read-only: the root must be a query (SELECT / WITH / UNION …) with no
    DML, DDL, PRAGMA or ATTACH anywhere in the tree
  * only allow-listed tables
  * a row LIMIT (added if missing)
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

FORBIDDEN = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.Merge, exp.TruncateTable,
)


class UnsafeSQLError(ValueError):
    pass


@dataclass
class ValidatedSQL:
    sql: str
    tables: list[str]


def strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip().rstrip(";").strip()


def validate_sql(sql: str, allowed_tables: set[str], max_rows: int = 500, dialect: str = "sqlite") -> ValidatedSQL:
    sql = strip_fences(sql)
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except ParseError as exc:
        raise UnsafeSQLError(f"SQL does not parse: {exc}") from exc
    if len(statements) != 1:
        raise UnsafeSQLError(f"Expected exactly 1 statement, got {len(statements)}.")
    tree = statements[0]

    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError(f"Only read-only queries are allowed, got {type(tree).__name__}.")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN):
            raise UnsafeSQLError(f"Forbidden operation: {type(node).__name__}.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    referenced = {t.name.lower() for t in tree.find_all(exp.Table)} - cte_names
    allowed = {t.lower() for t in allowed_tables}
    unknown = referenced - allowed
    if unknown:
        raise UnsafeSQLError(f"Unknown or disallowed table(s): {', '.join(sorted(unknown))}. Allowed: {', '.join(sorted(allowed))}.")

    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(max_rows)
    else:
        try:
            if int(limit.expression.name) > max_rows:
                tree = tree.limit(max_rows)
        except (AttributeError, ValueError):
            pass

    return ValidatedSQL(sql=tree.sql(dialect=dialect, pretty=True), tables=sorted(referenced))
