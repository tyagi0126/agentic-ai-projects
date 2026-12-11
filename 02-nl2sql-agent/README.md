# 02 · NL2SQL Agent (LangGraph + FastAPI + Streamlit)

Ask a retail database questions in plain English: *"Which region has the highest return rate?"*.
A LangGraph agent links the question to the right tables, writes SQL, **checks it with a real SQL
parser before execution**, runs it read-only, repairs its own mistakes from the database error,
and explains the result. A FastAPI service exposes the agent, and a Streamlit app adds charts.

![stack](https://img.shields.io/badge/LangGraph-agent-1f6feb) ![stack](https://img.shields.io/badge/FastAPI-REST-009688) ![stack](https://img.shields.io/badge/sqlglot-SQL%20guard-orange) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

## Architecture

```mermaid
flowchart LR
    U([Question]) --> ST[select_tables<br/>schema linking]
    ST --> GS[generate_sql<br/>schema + sample rows + few-shot]
    GS --> V{validate<br/>sqlglot guard}
    V -- ok --> X{execute<br/>read-only SQLite}
    V -- unsafe / invalid --> R[repair_sql<br/>error fed back]
    X -- error --> R
    R --> V
    X -- rows --> S[summarize] --> E([answer + SQL + rows])
    R -. attempts ≥ 3 .-> F[give_up] --> E
```

```
Streamlit (ui.py) ──HTTP──▶ FastAPI (api.py) ──▶ LangGraph agent ──▶ SQLite (read-only)
```

### Safety in layers
LLM-written SQL is untrusted input. It passes three independent barriers:
1. **AST guard** (`nl2sql/guard.py`): sqlglot parses the SQL. The guard rejects multiple statements, any DML/DDL/PRAGMA/ATTACH anywhere in the tree, and tables outside the allow-list (including `sqlite_master`). It also adds a row `LIMIT` or caps an existing one.
2. **Read-only connection**: `mode=ro` URI and `PRAGMA query_only = ON`.
3. **Query timeout**: a SQLite progress handler aborts runaway queries such as accidental cartesian joins.

### Agentic behaviour
- **Schema linking**: the LLM first picks the relevant tables, so the SQL writer sees a small, focused schema. This matters on wide warehouses.
- **Self-repair loop**: validator and database errors (e.g. `no such column: state`) are fed back to the model. The loop stops after 3 attempts and then fails gracefully.
- **Grounded explanation**: the final answer is written from the actual result rows.

## How it works

**In short:** Ask a business question in English and get the SQL, the result table, a chart and a one-line
answer. The interesting part is safety and reliability. LLM-written SQL passes an **AST-level guard** and runs on a
**read-only connection with a timeout**. When it fails, the database error goes back to the model in a **bounded self-repair loop**.

### One question, step by step
1. **`select_tables`**: schema linking. The LLM picks only the relevant tables, so the prompt stays small on wide schemas.
2. **`generate_sql`**: the LLM writes SQLite SQL from the DDL of those tables plus sample rows.
3. **`validate`**: `guard.validate_sql()` parses the SQL with **sqlglot** and rejects anything that isn't a single read-only
   query (no INSERT/UPDATE/DELETE/DDL/PRAGMA/ATTACH anywhere in the tree), checks a table allowlist, and adds a `LIMIT`.
4. **`execute`**: runs on `file:…?mode=ro` with a **progress-handler timeout** that kills runaway queries.
5. **On any error** (guard or database): **`repair_sql`** gets the failing SQL and the exact error, then goes back to `validate`.
   After `MAX_ATTEMPTS = 3`, **`give_up`** returns a graceful message.
6. **`summarize`**: a one-sentence natural-language answer from the result rows.
7. **API/UI**: FastAPI returns SQL, rows, attempts and errors. Streamlit picks a chart automatically (time series → line, category + number → bar).

### Module map
| File | Responsibility |
|---|---|
| `nl2sql/agent.py` | `SQLState`, nodes, the repair loop, `build_agent()` |
| `nl2sql/guard.py` | `validate_sql()`: sqlglot AST checks, table allowlist, LIMIT injection, `UnsafeSQLError` |
| `nl2sql/db.py` | `seed_database()` (deterministic synthetic retail DB), `Database` (DDL + samples, read-only execution, timeout) |
| `nl2sql/prompts.py` | Table-selection, generation, repair and summary prompts |
| `api.py` | FastAPI: `/query`, `/schema`, `/examples`, `/health` |
| `ui.py` | Streamlit client with SQL view, table and `auto_chart()` |
| `tests/test_nl2sql.py` | 18 tests: guard attacks (DML/DDL, stacked statements, PRAGMA, ATTACH, system/unknown tables), read-only DB, repair loop, give-up, API |

### Design Q&A
- **Why not just trust the model's SQL?** Prompt injection and plain mistakes happen. Defence in depth means an AST guard
  (not regex: comments and string literals fool regexes), a read-only connection *and* a timeout.
- **Why parse instead of regex?** `SELECT 'DROP TABLE x'` is harmless, but `SELECT 1; DROP TABLE x` is not, and comments can hide
  keywords. Only a parser sees the real statement tree.
- **How does self-repair help?** Most failures are a wrong column name or a dialect slip. The database error message is the best
  hint you can give the model. Bounding the loop prevents runaway cost.
- **How do you measure accuracy?** By *execution accuracy*: compare result sets with gold queries, not SQL strings. See project 08.
- **Scaling to 500 tables?** Embed table descriptions and retrieve candidate tables first, then let the LLM choose among them.

## Run it

```bash
cd 02-nl2sql-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add GROQ_API_KEY or switch provider

python -m nl2sql.db               # optional: (re)seed data/retail.db (auto-seeded on first start)
uvicorn api:app --reload          # API + Swagger docs at http://localhost:8000/docs
streamlit run ui.py               # in a 2nd terminal → http://localhost:8501
```

### API

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Who are the top 5 customers by lifetime spend?"}' | jq
```

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | `{question}` → `{answer, sql, columns, rows, attempts, trace, …}` |
| `GET` | `/schema` | Tables and DDL |
| `GET` | `/examples` | Sample questions |
| `GET` | `/health` | Liveness |

## Dataset
`nl2sql/db.py` seeds a deterministic synthetic retail database: 300 customers across 4 Indian regions,
40 products in 5 categories, and 3,000 orders (2024–2025) with line items, discounts, returns and cancellations.

## Tests
```bash
pytest -q
```
18 offline tests:
- The guard blocks DROP, DELETE, UPDATE, INSERT, stacked statements, PRAGMA, ATTACH, system tables and unknown tables.
- The agent's happy path works.
- The agent repairs a bad column and an unsafe query.
- The agent gives up after max attempts.
- Unknown tables fall back to the full schema.
- The API endpoint works, using FastAPI dependency overrides and a fake LLM.

## Ideas to extend
- Swap SQLite for Postgres or Snowflake by changing the sqlglot `dialect` and the connection.
- Store a few hundred vetted question→SQL pairs and retrieve similar ones as dynamic few-shot examples.
- Add a human-approval step (LangGraph `interrupt`) before running expensive queries.
