"""Run registry and the steering inbox (SQLite, next to LangGraph's checkpoints).

The inbox is how a human talks to a run *while it is running*. The UI writes messages, and the reflector reads them at its
next step. No pause is needed, because the run never blocks waiting for a human, but it listens.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class RunStore:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, goal TEXT, budget TEXT, status TEXT,
                    created_at REAL, updated_at REAL, error TEXT);
                CREATE TABLE IF NOT EXISTS inbox (id INTEGER PRIMARY KEY, run_id TEXT, at REAL, kind TEXT, text TEXT,
                    consumed INTEGER DEFAULT 0);
            """)

    # ----- runs
    def create_run(self, run_id: str, goal: str, budget: str) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,NULL)", (run_id, goal, budget, "running", time.time(), time.time()))
            self.conn.commit()

    def set_status(self, run_id: str, status: str, error: str | None = None) -> None:
        with self.lock:
            self.conn.execute("UPDATE runs SET status = ?, updated_at = ?, error = ? WHERE run_id = ?", (status, time.time(), error, run_id))
            self.conn.commit()

    def runs(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT run_id, goal, status, created_at, error FROM runs ORDER BY created_at DESC").fetchall()
        return [dict(zip(["run_id", "goal", "status", "created_at", "error"], r)) for r in rows]

    def run(self, run_id: str) -> dict[str, Any] | None:
        return next((r for r in self.runs() if r["run_id"] == run_id), None)

    # ----- inbox
    def send(self, run_id: str, text: str, kind: str = "steer") -> None:
        with self.lock:
            self.conn.execute("INSERT INTO inbox (run_id, at, kind, text) VALUES (?,?,?,?)", (run_id, time.time(), kind, text))
            self.conn.commit()

    def receive(self, run_id: str) -> list[dict[str, str]]:
        """Return unread messages for the run and mark them read."""
        with self.lock:
            rows = self.conn.execute("SELECT id, kind, text FROM inbox WHERE run_id = ? AND consumed = 0 ORDER BY id", (run_id,)).fetchall()
            if rows:
                self.conn.execute(f"UPDATE inbox SET consumed = 1 WHERE id IN ({','.join('?' * len(rows))})", [r[0] for r in rows])
                self.conn.commit()
        return [{"kind": k, "text": t} for _, k, t in rows]
