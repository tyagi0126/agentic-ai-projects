"""FastAPI service exposing the NL→SQL agent.

Run:  uvicorn api:app --reload        (docs at http://localhost:8000/docs)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from nl2sql.agent import build_agent
from nl2sql.db import Database
from nl2sql.llm import get_chat_model

load_dotenv()

EXAMPLES = [
    "What is the total revenue by product category?",
    "Show monthly revenue for 2025",
    "Who are the top 5 customers by lifetime spend?",
    "Which region has the highest return rate?",
    "What is the average order value by sales channel?",
    "Which 3 products were sold the most in the South region?",
]


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["What is the total revenue by product category?"])


class QueryResponse(BaseModel):
    question: str
    answer: str
    sql: str | None
    tables: list[str]
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    attempts: int
    elapsed_ms: float | None
    trace: list[str]


@lru_cache
def get_db() -> Database:
    return Database()


@lru_cache
def get_agent():
    return build_agent(get_chat_model(), get_db())


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_db()  # seeds the demo database on first start
    yield


app = FastAPI(
    title="NL2SQL Agent API",
    description="Ask questions about a retail database in plain English. LangGraph agent with schema linking, a SQL safety guard and self-repair.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/schema")
def schema(db: Database = Depends(get_db)) -> dict:
    return {"tables": db.tables, "ddl": db.table_ddl(sample_rows=0)}


@app.get("/examples")
def examples() -> list[str]:
    return EXAMPLES


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, agent=Depends(get_agent)) -> QueryResponse:
    try:
        # The graph is synchronous (LLM + sqlite I/O), so keep it off the event loop.
        state = await run_in_threadpool(agent.invoke, {"question": req.question})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM/agent failure: {exc}") from exc
    return QueryResponse(
        question=req.question,
        answer=state.get("answer", ""),
        sql=state.get("sql"),
        tables=state.get("tables", []),
        columns=state.get("columns", []),
        rows=state.get("rows", []),
        row_count=len(state.get("rows", [])),
        attempts=state.get("attempts", 0),
        elapsed_ms=state.get("elapsed_ms"),
        trace=state.get("trace", []),
    )
