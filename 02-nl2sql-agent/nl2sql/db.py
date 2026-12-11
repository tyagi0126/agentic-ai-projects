"""Synthetic retail database (SQLite) plus schema introspection and read-only execution."""

from __future__ import annotations

import random
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "retail.db"

TABLE_DESCRIPTIONS = {
    "customers": "One row per customer: name, email, city, region, customer segment and signup date.",
    "products": "Product catalogue: product name, category and list price.",
    "orders": "One row per order: customer, order date, status (completed/returned/cancelled) and sales channel.",
    "order_items": "Line items of each order: product, quantity, the unit price charged and discount fraction. Revenue = quantity * unit_price * (1 - discount).",
}

DDL = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL,
    city          TEXT NOT NULL,
    region        TEXT NOT NULL,       -- North | South | East | West
    segment       TEXT NOT NULL,       -- Consumer | SMB | Enterprise
    signup_date   DATE NOT NULL
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,       -- Electronics | Home | Fitness | Books | Fashion
    unit_price    REAL NOT NULL
);
CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date    DATE NOT NULL,
    status        TEXT NOT NULL,       -- completed | returned | cancelled
    channel       TEXT NOT NULL        -- web | mobile | store
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,
    discount      REAL NOT NULL DEFAULT 0  -- fraction, e.g. 0.1 = 10% off
);
"""

_CITIES = {
    "North": ["Delhi", "Chandigarh", "Lucknow", "Jaipur"],
    "South": ["Bengaluru", "Chennai", "Hyderabad", "Kochi"],
    "East": ["Kolkata", "Bhubaneswar", "Patna", "Guwahati"],
    "West": ["Mumbai", "Pune", "Ahmedabad", "Goa"],
}
_PRODUCTS = {
    "Electronics": ["Wireless Earbuds", "Smartwatch", "Bluetooth Speaker", "4K Monitor", "Mechanical Keyboard", "USB-C Hub", "Webcam HD", "Portable SSD"],
    "Home": ["Air Purifier", "Coffee Maker", "Robot Vacuum", "LED Desk Lamp", "Ceramic Cookware Set", "Smart Plug", "Water Filter", "Electric Kettle"],
    "Fitness": ["Yoga Mat", "Adjustable Dumbbells", "Resistance Bands", "Running Shoes", "Fitness Tracker", "Foam Roller", "Jump Rope", "Exercise Bike"],
    "Books": ["Designing Data-Intensive Apps", "Deep Learning Basics", "Clean Code", "The Pragmatic Programmer", "Atomic Habits", "Thinking Fast and Slow", "Sapiens", "Zero to One"],
    "Fashion": ["Denim Jacket", "Leather Wallet", "Sneakers", "Sunglasses", "Backpack", "Wrist Watch", "Cotton Kurta", "Rain Jacket"],
}
_PRICE_RANGE = {"Electronics": (1500, 25000), "Home": (800, 18000), "Fitness": (300, 30000), "Books": (300, 1200), "Fashion": (600, 9000)}
_FIRST = ["Aarav", "Diya", "Kabir", "Ananya", "Rohan", "Isha", "Vihaan", "Meera", "Arjun", "Saanvi", "Aditya", "Kiara", "Reyansh", "Nisha", "Dev"]
_LAST = ["Sharma", "Iyer", "Patel", "Reddy", "Gupta", "Nair", "Das", "Khan", "Singh", "Menon", "Joshi", "Bose"]


def seed_database(path: str | Path = DEFAULT_DB, n_customers: int = 300, n_orders: int = 3000, seed: int = 42) -> Path:
    """Create a deterministic synthetic retail database (2024-01-01 … 2025-12-31)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript(DDL)

    start = date(2024, 1, 1)
    customers = []
    for cid in range(1, n_customers + 1):
        region = rng.choice(list(_CITIES))
        first, last = rng.choice(_FIRST), rng.choice(_LAST)
        customers.append((
            cid, f"{first} {last}", f"{first.lower()}.{last.lower()}{cid}@example.com",
            rng.choice(_CITIES[region]), region,
            rng.choices(["Consumer", "SMB", "Enterprise"], weights=[6, 3, 1])[0],
            (start + timedelta(days=rng.randint(0, 600))).isoformat(),
        ))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", customers)

    products, pid = [], 1
    for category, names in _PRODUCTS.items():
        lo, hi = _PRICE_RANGE[category]
        for name in names:
            products.append((pid, name, category, round(rng.uniform(lo, hi), -1)))
            pid += 1
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

    orders, items, item_id = [], [], 1
    for oid in range(1, n_orders + 1):
        cust = rng.choice(customers)
        signup = date.fromisoformat(cust[6])
        d = signup + timedelta(days=rng.randint(0, max(1, (date(2025, 12, 31) - signup).days)))
        orders.append((
            oid, cust[0], d.isoformat(),
            rng.choices(["completed", "returned", "cancelled"], weights=[88, 7, 5])[0],
            rng.choices(["web", "mobile", "store"], weights=[5, 4, 2])[0],
        ))
        for prod in rng.sample(products, rng.randint(1, 4)):
            items.append((item_id, oid, prod[0], rng.randint(1, 3), prod[3], rng.choice([0, 0, 0, 0.05, 0.1, 0.2])))
            item_id += 1
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)
    con.commit()
    con.close()
    return path


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    elapsed_ms: float


class Database:
    def __init__(self, path: str | Path = DEFAULT_DB, timeout_s: float = 5.0):
        self.path = Path(path)
        if not self.path.exists():
            seed_database(self.path)
        self.timeout_s = timeout_s

    def _connect(self) -> sqlite3.Connection:
        # Defence in depth: OS-level read-only open + query_only pragma, on top of the SQL guard.
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        con.execute("PRAGMA query_only = ON")
        return con

    @property
    def tables(self) -> list[str]:
        with self._connect() as con:
            return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]

    def table_ddl(self, tables: list[str] | None = None, sample_rows: int = 3) -> str:
        """CREATE statements + a few sample rows: the context the LLM sees for schema linking."""
        out = []
        with self._connect() as con:
            for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"):
                if tables and name not in tables:
                    continue
                if sample_rows <= 0:
                    out.append(f"{sql};")
                    continue
                cur = con.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}')
                cols = [c[0] for c in cur.description]
                rows = "\n".join("  " + " | ".join(map(str, r)) for r in cur.fetchall())
                out.append(f"{sql};\n/* sample rows ({' | '.join(cols)}):\n{rows}\n*/")
        return "\n\n".join(out)

    def execute(self, sql: str) -> QueryResult:
        con = self._connect()
        deadline = time.monotonic() + self.timeout_s
        # Abort runaway queries (e.g. accidental cartesian joins).
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            t0 = time.perf_counter()
            cur = con.execute(sql)
            rows = cur.fetchall()
            return QueryResult([c[0] for c in cur.description or []], rows, (time.perf_counter() - t0) * 1000)
        finally:
            con.close()


if __name__ == "__main__":
    print(f"Seeded {seed_database()}")
