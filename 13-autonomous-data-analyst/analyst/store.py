"""Durable run storage (SQLite): one row per run holding the full ``RunState`` as JSON, plus the steering inbox."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from analyst.models import RunState


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, goal TEXT, status TEXT, created_at REAL,
                    updated_at REAL, error TEXT, state TEXT);
                CREATE TABLE IF NOT EXISTS inbox (id INTEGER PRIMARY KEY, run_id TEXT, at REAL, kind TEXT, text TEXT,
                    consumed INTEGER DEFAULT 0);
            """)

    # ----- checkpoints
    def save(self, state: RunState, error: Optional[str] = None) -> None:
        with self.lock:
            self.conn.execute("""INSERT INTO runs VALUES (?,?,?,?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET
                                 status=excluded.status, updated_at=excluded.updated_at, error=excluded.error, state=excluded.state""",
                              (state.run_id, state.goal, state.status, state.started_at, time.time(), error, state.model_dump_json()))
            self.conn.commit()

    def load(self, run_id: str) -> Optional[RunState]:
        with self.lock:
            row = self.conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return RunState.model_validate_json(row[0]) if row else None

    def runs(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT run_id, goal, status, created_at, error FROM runs ORDER BY created_at DESC").fetchall()
        return [dict(zip(["run_id", "goal", "status", "created_at", "error"], r)) for r in rows]

    def meta(self, run_id: str) -> Optional[dict[str, Any]]:
        return next((r for r in self.runs() if r["run_id"] == run_id), None)

    # ----- inbox
    def send(self, run_id: str, text: str, kind: str = "ask") -> None:
        with self.lock:
            self.conn.execute("INSERT INTO inbox (run_id, at, kind, text) VALUES (?,?,?,?)", (run_id, time.time(), kind, text))
            self.conn.commit()

    def receive(self, run_id: str) -> list[dict[str, str]]:
        with self.lock:
            rows = self.conn.execute("SELECT id, kind, text FROM inbox WHERE run_id = ? AND consumed = 0 ORDER BY id", (run_id,)).fetchall()
            if rows:
                self.conn.execute(f"UPDATE inbox SET consumed = 1 WHERE id IN ({','.join('?' * len(rows))})", [r[0] for r in rows])
                self.conn.commit()
        return [{"kind": k, "text": t} for _, k, t in rows]
