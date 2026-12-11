"""Ops MCP server: exposes production-ops data to any MCP client (Claude Desktop, IDEs, custom agents).

It uses all three MCP primitives:
  * tools     - read-only queries plus one write action (create_incident), annotated with hints
  * resources - runbooks addressable as runbook://<slug>
  * prompts   - a reusable incident-triage prompt

Run:
    python -m ops_server.server                 # stdio (what Claude Desktop / IDEs launch)
    python -m ops_server.server --http          # streamable HTTP on http://127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ops_server.data import DEFAULT_DB, seed

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def create_server(db_path: str | Path | None = None) -> FastMCP:
    db_path = Path(db_path or os.getenv("OPS_DB", DEFAULT_DB))
    if not db_path.exists():
        seed(db_path)

    def query(sql: str, params: tuple = ()) -> list[dict]:
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()

    def known_service(service: str) -> str:
        names = [r["name"] for r in query("SELECT name FROM services")]
        if service not in names:
            raise ValueError(f"Unknown service {service!r}. Known services: {', '.join(names)}")
        return service

    mcp = FastMCP(
        "ops-copilot",
        instructions="Production-operations data: service health, metrics, deployments, incidents and runbooks.",
        host="127.0.0.1",
        port=int(os.getenv("MCP_PORT", "8765")),
    )

    # ------------------------------------------------------------------ tools
    @mcp.tool(annotations=READ_ONLY)
    def list_services() -> list[dict]:
        """List all services with owning team, tier (1 = most critical), availability SLO and current health
        (error rate and p95 latency over the last hour)."""
        return query(
            """SELECT s.name, s.team, s.tier, s.slo_availability, m.error_rate AS error_rate_pct_last_hour,
                      m.p95_ms AS p95_ms_last_hour,
                      CASE WHEN m.error_rate > 2 OR m.p95_ms > 1000 THEN 'degraded' ELSE 'healthy' END AS health
               FROM services s JOIN metrics m ON m.service = s.name
               WHERE m.ts = (SELECT MAX(ts) FROM metrics WHERE service = s.name) ORDER BY s.tier, s.name"""
        )

    @mcp.tool(annotations=READ_ONLY)
    def get_service_metrics(service: str, hours: int = 12) -> list[dict]:
        """Hourly error rate (%), p95 latency (ms) and requests/sec for one service over the last `hours` (max 48)."""
        known_service(service)
        # Anchor the window at the newest data point, so a demo database seeded earlier still works.
        latest = datetime.fromisoformat(query("SELECT MAX(ts) AS ts FROM metrics")[0]["ts"])
        since = (latest - timedelta(hours=min(max(hours, 1), 48) - 1)).isoformat()
        return query("SELECT ts, error_rate, p95_ms, rps FROM metrics WHERE service = ? AND ts >= ? ORDER BY ts", (service, since))

    @mcp.tool(annotations=READ_ONLY)
    def get_recent_deployments(service: str | None = None, limit: int = 5) -> list[dict]:
        """Most recent deployments, newest first, optionally for one service. Includes version, time, author and change notes."""
        if service:
            known_service(service)
            return query("SELECT * FROM deployments WHERE service = ? ORDER BY deployed_at DESC LIMIT ?", (service, limit))
        return query("SELECT * FROM deployments ORDER BY deployed_at DESC LIMIT ?", (limit,))

    @mcp.tool(annotations=READ_ONLY)
    def search_incidents(text: str = "", service: str | None = None, status: Literal["open", "resolved", "any"] = "any") -> list[dict]:
        """Search past and current incidents by free text (title/summary), service and status."""
        sql, params = "SELECT * FROM incidents WHERE (title LIKE ? OR summary LIKE ?)", [f"%{text}%", f"%{text}%"]
        if service:
            sql += " AND service = ?"
            params.append(known_service(service))
        if status != "any":
            sql += " AND status = ?"
            params.append(status)
        return query(sql + " ORDER BY opened_at DESC LIMIT 20", tuple(params))

    @mcp.tool(annotations=READ_ONLY)
    def search_runbooks(text: str) -> list[dict]:
        """Find runbooks whose title, service or content matches the text. Returns slug, title and service.
        Read the full runbook with get_runbook."""
        like = f"%{text}%"
        return query("SELECT slug, service, title FROM runbooks WHERE title LIKE ? OR content LIKE ? OR service LIKE ?", (like, like, like))

    @mcp.tool(annotations=READ_ONLY)
    def get_runbook(slug: str) -> str:
        """Full step-by-step content of a runbook by slug."""
        rows = query("SELECT title, content FROM runbooks WHERE slug = ?", (slug,))
        if not rows:
            raise ValueError(f"No runbook {slug!r}")
        return f"# {rows[0]['title']}\n{rows[0]['content']}"

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
    def create_incident(service: str, severity: Literal["SEV1", "SEV2", "SEV3"], title: str, summary: str) -> dict:
        """Open a new incident ticket. This is a WRITE action: only use it after investigating, and include
        evidence (metrics, suspected deployment, runbook) in the summary."""
        known_service(service)
        n = query("SELECT COUNT(*) AS n FROM incidents")[0]["n"]
        incident = {
            "id": f"INC-{1050 + n}", "service": service, "severity": severity, "status": "open",
            "title": title[:200], "summary": summary[:4000], "opened_at": datetime.now(UTC).isoformat(), "resolved_at": None,
        }
        con = sqlite3.connect(db_path)
        with con:
            con.execute("INSERT INTO incidents VALUES (:id,:service,:severity,:status,:title,:summary,:opened_at,:resolved_at)", incident)
        con.close()
        return incident

    # ------------------------------------------------------------------ resources & prompts
    @mcp.resource("runbook://{slug}", mime_type="text/markdown")
    def runbook_resource(slug: str) -> str:
        """A runbook as a readable resource."""
        return get_runbook(slug)

    @mcp.prompt(title="Incident triage")
    def triage(service: str) -> str:
        """Step-by-step triage instructions for a degraded service."""
        return (
            f"Investigate {service}: 1) check current health and metrics for the last 6 hours, "
            "2) correlate with recent deployments, 3) look for similar past incidents, "
            "4) find the relevant runbook, 5) recommend a mitigation and, if the impact is ongoing, open an incident."
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="serve over streamable HTTP instead of stdio")
    args = parser.parse_args()
    create_server().run(transport="streamable-http" if args.http else "stdio")


if __name__ == "__main__":
    main()
