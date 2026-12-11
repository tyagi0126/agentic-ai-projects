"""SQLite store for approved invoices, with duplicate detection (the classic AP double-payment guard)."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from invoice.schema import Invoice

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "approved.db"


def _key(vendor: str, number: str) -> str:
    return re.sub(r"[^a-z0-9]", "", vendor.lower()) + "|" + re.sub(r"[^a-z0-9]", "", number.lower())


class InvoiceStore:
    def __init__(self, path: Path | str = DB_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS invoices (
            id INTEGER PRIMARY KEY, dedup_key TEXT UNIQUE, vendor_name TEXT, invoice_number TEXT, invoice_date TEXT,
            currency TEXT, total REAL, source_file TEXT, reviewer_note TEXT, approved_at TEXT, data TEXT)""")

    def find_duplicate(self, inv: Invoice) -> Optional[dict[str, Any]]:
        row = self.conn.execute("SELECT id, source_file, approved_at FROM invoices WHERE dedup_key = ?",
                                (_key(inv.vendor_name, inv.invoice_number),)).fetchone()
        return {"id": row[0], "source_file": row[1], "approved_at": row[2]} if row else None

    def approve(self, inv: Invoice, source_file: str = "", reviewer_note: str = "") -> int:
        if dup := self.find_duplicate(inv):
            raise ValueError(f"Duplicate: {inv.vendor_name} #{inv.invoice_number} was already approved (id {dup['id']})")
        cur = self.conn.execute(
            "INSERT INTO invoices (dedup_key, vendor_name, invoice_number, invoice_date, currency, total, source_file, "
            "reviewer_note, approved_at, data) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (_key(inv.vendor_name, inv.invoice_number), inv.vendor_name, inv.invoice_number, inv.invoice_date.isoformat(),
             inv.currency, inv.total, source_file, reviewer_note, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             inv.model_dump_json()))
        self.conn.commit()
        return int(cur.lastrowid)

    def list(self) -> list[dict[str, Any]]:
        cols = ["id", "vendor_name", "invoice_number", "invoice_date", "currency", "total", "source_file", "reviewer_note", "approved_at"]
        return [dict(zip(cols, r)) for r in self.conn.execute(f"SELECT {', '.join(cols)} FROM invoices ORDER BY id DESC")]

    def get(self, invoice_id: int) -> Optional[Invoice]:
        row = self.conn.execute("SELECT data FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        return Invoice.model_validate(json.loads(row[0])) if row else None
