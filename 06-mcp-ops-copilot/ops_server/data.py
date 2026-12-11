"""Synthetic production-ops data (SQLite): services, hourly metrics, deployments, incidents, runbooks.

The data tells a story the agent can investigate. `payments-api` started failing about
3 hours ago, right after deployment v2.14.0, which changed the connection-pool size.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "ops.db"

SCHEMA = """
CREATE TABLE services (name TEXT PRIMARY KEY, team TEXT, tier INTEGER, slo_availability REAL, description TEXT);
CREATE TABLE metrics (service TEXT, ts TEXT, error_rate REAL, p95_ms REAL, rps REAL);
CREATE TABLE deployments (id INTEGER PRIMARY KEY, service TEXT, version TEXT, deployed_at TEXT, author TEXT, status TEXT, notes TEXT);
CREATE TABLE incidents (id TEXT PRIMARY KEY, service TEXT, severity TEXT, status TEXT, title TEXT, summary TEXT, opened_at TEXT, resolved_at TEXT);
CREATE TABLE runbooks (slug TEXT PRIMARY KEY, service TEXT, title TEXT, content TEXT);
"""

SERVICES = [
    ("payments-api", "payments", 1, 99.95, "Card and UPI payment authorisation"),
    ("checkout-web", "storefront", 1, 99.9, "Checkout front-end"),
    ("search-service", "discovery", 2, 99.5, "Product search (OpenSearch)"),
    ("notification-worker", "platform", 3, 99.0, "Email/SMS/push notification queue consumer"),
    ("auth-service", "identity", 1, 99.99, "OAuth2/OIDC login and token service"),
]

RUNBOOKS = [
    ("payments-rollback", "payments-api", "Roll back a payments-api deployment",
     "1. Confirm the error spike correlates with a deploy (`get_recent_deployments`).\n"
     "2. Announce in #inc-payments and page the payments on-call.\n"
     "3. Run `deployctl rollback payments-api --to <previous-version>`.\n"
     "4. Watch error_rate and p95 for 15 minutes; it should be back below 0.5%.\n"
     "5. Open a SEV ticket and schedule a post-incident review within 48h."),
    ("db-connection-exhaustion", "payments-api", "Database connection-pool exhaustion",
     "Symptoms: rising p95 latency, 'too many connections' or pool timeout errors, 5xx spikes.\n"
     "Check pool size changes in the latest deployment notes. The safe pool size for payments-api is 50 per pod.\n"
     "Mitigation: roll back, or hot-patch DB_POOL_SIZE and restart pods one at a time."),
    ("search-latency", "search-service", "High search latency",
     "Check OpenSearch cluster health and heap usage. Scale the data nodes if the CPU is above 80%. Clear slow queries."),
    ("notification-backlog", "notification-worker", "Notification queue backlog",
     "Scale consumers via HPA max replicas. Check the SMS provider status page for outages."),
]


def seed(path: str | Path = DEFAULT_DB, seed_value: int = 7, now: datetime | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    now = (now or datetime.now(UTC)).replace(minute=0, second=0, microsecond=0)
    rng = random.Random(seed_value)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.executemany("INSERT INTO services VALUES (?,?,?,?,?)", SERVICES)

    base = {"payments-api": (0.2, 180, 450), "checkout-web": (0.3, 220, 600), "search-service": (0.4, 320, 900),
            "notification-worker": (0.8, 90, 120), "auth-service": (0.05, 60, 1200)}
    rows = []
    for name, (err, p95, rps) in base.items():
        for h in range(48, 0, -1):
            ts = now - timedelta(hours=h)
            e, l = err * rng.uniform(0.7, 1.3), p95 * rng.uniform(0.85, 1.15)
            if name == "payments-api" and h <= 3:  # the incident
                e, l = rng.uniform(6.5, 9.0), rng.uniform(1800, 2600)
            if name == "search-service" and 20 <= h <= 22:  # a resolved blip from yesterday
                l = rng.uniform(900, 1100)
            rows.append((name, ts.isoformat(), round(e, 3), round(l, 1), round(rps * rng.uniform(0.8, 1.2), 1)))
    con.executemany("INSERT INTO metrics VALUES (?,?,?,?,?)", rows)

    deployments = [
        ("payments-api", "v2.13.2", now - timedelta(days=3, hours=4), "asha", "succeeded", "Bump Stripe SDK"),
        ("payments-api", "v2.14.0", now - timedelta(hours=3, minutes=10), "dev", "succeeded",
         "Refactor DB layer; reduce DB_POOL_SIZE from 50 to 10 per pod to cut idle connections"),
        ("checkout-web", "v5.2.0", now - timedelta(days=1, hours=2), "maya", "succeeded", "New address autocomplete"),
        ("search-service", "v1.30.1", now - timedelta(hours=23), "li", "succeeded", "Reindex with new synonyms"),
        ("auth-service", "v3.8.4", now - timedelta(days=6), "omar", "succeeded", "Rotate signing keys"),
    ]
    con.executemany("INSERT INTO deployments (service, version, deployed_at, author, status, notes) VALUES (?,?,?,?,?,?)",
                    [(s, v, t.isoformat(), a, st, n) for s, v, t, a, st, n in deployments])

    incidents = [
        ("INC-1041", "search-service", "SEV3", "resolved", "Search latency after reindex",
         "p95 rose to ~1s after the v1.30.1 reindex; resolved by scaling data nodes.",
         (now - timedelta(hours=22)).isoformat(), (now - timedelta(hours=19)).isoformat()),
        ("INC-1032", "payments-api", "SEV2", "resolved", "Pool exhaustion during sale",
         "Connection pool exhausted under 3x traffic; mitigated by raising DB_POOL_SIZE to 50.",
         (now - timedelta(days=21)).isoformat(), (now - timedelta(days=21, hours=-2)).isoformat()),
    ]
    con.executemany("INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?)", incidents)
    con.executemany("INSERT INTO runbooks VALUES (?,?,?,?)", RUNBOOKS)
    con.commit()
    con.close()
    return path
