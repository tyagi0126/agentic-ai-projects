"""NL → SQL agent as a LangGraph state machine with a self-repair loop.

    select_tables ─▶ generate_sql ─▶ validate ──ok──▶ execute ──ok──▶ summarize ─▶ END
                                       │                 │
                                     error             error
                                       ▼                 ▼
                                     repair_sql ◀────────┘   (max MAX_ATTEMPTS, then fail gracefully)
                                       │
                                       └──────▶ validate
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from nl2sql import prompts
from nl2sql.db import TABLE_DESCRIPTIONS, Database
from nl2sql.guard import UnsafeSQLError, strip_fences, validate_sql

MAX_ATTEMPTS = 3


class SQLState(TypedDict, total=False):
    question: str
    tables: list[str]
    schema: str
    sql: str
    error: str | None
    attempts: int
    columns: list[str]
    rows: list[list[Any]]
    elapsed_ms: float
    answer: str
    trace: Annotated[list[str], operator.add]


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def build_agent(llm: BaseChatModel, db: Database, max_rows: int = 500):
    all_tables = db.tables
    catalog = "\n".join(f"- {t}: {TABLE_DESCRIPTIONS.get(t, '')}" for t in all_tables)

    def ask(prompt: str) -> str:
        return str(llm.invoke(prompt).content).strip()

    def select_tables(state: SQLState) -> SQLState:
        # Schema linking: show the SQL writer only relevant tables. On a
        # 200-table warehouse this keeps prompts small and accurate.
        picked = _parse_json(ask(prompts.TABLE_SELECTOR.format(catalog=catalog, question=state["question"]))).get("tables", [])
        tables = [t for t in picked if t in all_tables] or all_tables
        return {"tables": tables, "schema": db.table_ddl(tables), "attempts": 0, "error": None, "trace": [f"select_tables → {tables}"]}

    def generate_sql(state: SQLState) -> SQLState:
        sql = strip_fences(ask(prompts.SQL_WRITER.format(schema=state["schema"], question=state["question"])))
        return {"sql": sql, "attempts": 1, "trace": ["generate_sql"]}

    def validate(state: SQLState) -> SQLState:
        try:
            checked = validate_sql(state["sql"], set(all_tables), max_rows=max_rows)
            return {"sql": checked.sql, "error": None, "trace": ["validate → ok"]}
        except UnsafeSQLError as exc:
            return {"error": f"Validation error: {exc}", "trace": [f"validate → {exc}"]}

    def execute(state: SQLState) -> SQLState:
        try:
            res = db.execute(state["sql"])
            return {
                "columns": res.columns,
                "rows": [list(r) for r in res.rows],
                "elapsed_ms": round(res.elapsed_ms, 1),
                "error": None,
                "trace": [f"execute → {len(res.rows)} rows in {res.elapsed_ms:.1f} ms"],
            }
        except Exception as exc:  # sqlite3.Error, timeout interrupt, …
            return {"error": f"Execution error: {exc}", "trace": [f"execute → {exc}"]}

    def repair_sql(state: SQLState) -> SQLState:
        # Feed the exact database/validator error back to the model (self-correction).
        sql = strip_fences(ask(prompts.SQL_REPAIR.format(schema=db.table_ddl(), question=state["question"], sql=state["sql"], error=state["error"])))
        return {"sql": sql, "attempts": state["attempts"] + 1, "trace": [f"repair_sql (attempt {state['attempts'] + 1})"]}

    def summarize(state: SQLState) -> SQLState:
        preview = "\n".join([" | ".join(state["columns"])] + [" | ".join(map(str, r)) for r in state["rows"][:20]])
        answer = ask(prompts.ANSWER.format(question=state["question"], sql=state["sql"], row_count=len(state["rows"]), preview=preview))
        return {"answer": answer, "trace": ["summarize"]}

    def give_up(state: SQLState) -> SQLState:
        return {
            "answer": f"Sorry, I couldn't produce a working query after {state['attempts']} attempts. Last error: {state['error']}",
            "columns": [],
            "rows": [],
            "trace": ["give_up"],
        }

    def on_error(next_ok: str):
        def route(state: SQLState) -> str:
            if not state.get("error"):
                return next_ok
            return "repair_sql" if state["attempts"] < MAX_ATTEMPTS else "give_up"

        return route

    g = StateGraph(SQLState)
    for name, fn in [
        ("select_tables", select_tables), ("generate_sql", generate_sql), ("validate", validate),
        ("execute", execute), ("repair_sql", repair_sql), ("summarize", summarize), ("give_up", give_up),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "select_tables")
    g.add_edge("select_tables", "generate_sql")
    g.add_edge("generate_sql", "validate")
    g.add_conditional_edges("validate", on_error("execute"), ["execute", "repair_sql", "give_up"])
    g.add_conditional_edges("execute", on_error("summarize"), ["summarize", "repair_sql", "give_up"])
    g.add_edge("repair_sql", "validate")
    g.add_edge("summarize", END)
    g.add_edge("give_up", END)
    return g.compile()
