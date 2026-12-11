"""Offline tests for the guard, the agent's repair loop, and the API (fake LLM, temp DB)."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import api
from nl2sql.agent import MAX_ATTEMPTS, build_agent
from nl2sql.db import Database, seed_database
from nl2sql.guard import UnsafeSQLError, validate_sql

TABLES = {"customers", "orders", "order_items", "products"}
REVENUE_BY_CATEGORY = (
    "SELECT p.category, ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue "
    "FROM order_items oi JOIN products p ON p.product_id = oi.product_id "
    "JOIN orders o ON o.order_id = oi.order_id WHERE o.status = 'completed' "
    "GROUP BY p.category ORDER BY revenue DESC"
)


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return Database(seed_database(tmp_path_factory.mktemp("db") / "retail.db", n_customers=50, n_orders=200))


# ----------------------------------------------------------------------------- guard
@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "UPDATE customers SET name = 'x'",
        "INSERT INTO products VALUES (1, 'a', 'b', 1)",
        "SELECT 1; DROP TABLE orders",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM users",
    ],
)
def test_guard_blocks_unsafe_sql(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql, TABLES)


def test_guard_allows_cte_and_adds_limit():
    out = validate_sql("```sql\nWITH c AS (SELECT * FROM orders) SELECT COUNT(*) FROM c;\n```", TABLES)
    assert "LIMIT 500" in out.sql
    assert out.tables == ["orders"]


def test_guard_caps_large_limit():
    assert "LIMIT 50" in validate_sql("SELECT * FROM orders LIMIT 100000", TABLES, max_rows=50).sql


def test_database_is_read_only(db):
    with pytest.raises(Exception):
        db.execute("DELETE FROM orders")  # even if the guard were bypassed


# ----------------------------------------------------------------------------- agent
def test_agent_happy_path(db):
    llm = FakeListChatModel(responses=['{"tables": ["order_items", "products", "orders"]}', REVENUE_BY_CATEGORY, "Electronics leads revenue."])
    out = build_agent(llm, db).invoke({"question": "Revenue by category?"})
    assert out["attempts"] == 1
    assert out["columns"] == ["category", "revenue"]
    assert len(out["rows"]) == 5
    assert out["answer"] == "Electronics leads revenue."


def test_agent_repairs_bad_column(db):
    llm = FakeListChatModel(responses=[
        '{"tables": ["customers"]}',
        "SELECT region, COUNT(*) AS n FROM customers GROUP BY state",  # 'state' does not exist
        "SELECT region, COUNT(*) AS n FROM customers GROUP BY region",
        "Four regions.",
    ])
    out = build_agent(llm, db).invoke({"question": "Customers per region"})
    assert out["attempts"] == 2
    assert any("repair_sql" in t for t in out["trace"])
    assert len(out["rows"]) == 4


def test_agent_repairs_unsafe_sql(db):
    llm = FakeListChatModel(responses=['{"tables": ["orders"]}', "DELETE FROM orders", "SELECT COUNT(*) AS n FROM orders", "There are 200 orders."])
    out = build_agent(llm, db).invoke({"question": "delete all orders"})
    assert out["rows"] == [[200]]
    assert any("Forbidden" in t or "read-only" in t for t in out["trace"])


def test_agent_gives_up_after_max_attempts(db):
    llm = FakeListChatModel(responses=['{"tables": ["orders"]}'] + ["SELECT nope FROM orders"] * MAX_ATTEMPTS)
    out = build_agent(llm, db).invoke({"question": "?"})
    assert out["attempts"] == MAX_ATTEMPTS
    assert out["trace"][-1] == "give_up"
    assert out["rows"] == []


def test_unknown_tables_fall_back_to_full_schema(db):
    llm = FakeListChatModel(responses=['{"tables": ["invoices"]}', "SELECT COUNT(*) AS n FROM customers", "50 customers."])
    out = build_agent(llm, db).invoke({"question": "How many customers?"})
    assert set(out["tables"]) == TABLES


# ----------------------------------------------------------------------------- API
def test_api_query_endpoint(db):
    llm = FakeListChatModel(responses=['{"tables": ["customers"]}', "SELECT COUNT(*) AS n FROM customers", "There are 50 customers."])
    api.app.dependency_overrides[api.get_agent] = lambda: build_agent(llm, db)
    api.app.dependency_overrides[api.get_db] = lambda: db
    try:
        client = TestClient(api.app)
        r = client.post("/query", json={"question": "How many customers?"})
        assert r.status_code == 200
        body = r.json()
        assert body["rows"] == [[50]] and body["answer"] == "There are 50 customers."
        assert client.get("/schema").json()["tables"] == sorted(TABLES)
        assert client.post("/query", json={"question": ""}).status_code == 422
    finally:
        api.app.dependency_overrides.clear()
