"""Field-level accuracy of the extractor against ground truth.

Run:  python -m invoice.evaluate            (needs an API key: it calls the real text + vision models)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from invoice.samples import SAMPLES

HEADER_FIELDS = ["vendor_name", "vendor_tax_id", "customer_name", "invoice_number", "invoice_date", "due_date",
                 "po_number", "currency"]
NUMERIC_FIELDS = ["subtotal", "discount", "tax_rate", "tax_amount", "total"]
EXPECTED_STATUS = {"inv_003_northwind_eur_error.pdf": "needs_review"}  # everything else should auto-approve


def _norm(v: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v).lower()) if v is not None else ""


def _num_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return (a or 0) == (b or 0)
    return abs(float(a) - float(b)) <= 0.011


def score(pred: dict[str, Any] | None, truth: dict[str, Any]) -> dict[str, bool]:
    """Per-field correctness. Text is compared after normalisation (case, punctuation, spaces)."""
    if pred is None:
        return {f: False for f in HEADER_FIELDS + NUMERIC_FIELDS + ["line_items.count", "line_items.amounts"]}
    out = {f: _norm(pred.get(f)) == _norm(truth.get(f)) for f in HEADER_FIELDS}
    out |= {f: _num_eq(pred.get(f), truth.get(f)) for f in NUMERIC_FIELDS}
    p_items, t_items = pred.get("line_items") or [], truth["line_items"]
    out["line_items.count"] = len(p_items) == len(t_items)
    out["line_items.amounts"] = out["line_items.count"] and all(
        _num_eq(p["amount"], t["amount"]) and _num_eq(p["quantity"], t["quantity"]) and _num_eq(p["unit_price"], t["unit_price"])
        for p, t in zip(p_items, t_items))
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = rows[0]["fields"].keys()
    per_field = {f: round(sum(r["fields"][f] for r in rows) / len(rows), 3) for f in fields}
    return {
        "documents": len(rows),
        "field_accuracy": round(sum(sum(r["fields"].values()) for r in rows) / sum(len(r["fields"]) for r in rows), 3),
        "documents_fully_correct": round(sum(all(r["fields"].values()) for r in rows) / len(rows), 3),
        "routing_accuracy": round(sum(r["status"] == r["expected_status"] for r in rows) / len(rows), 3),
        "per_field": per_field,
    }


def run(extractor, samples: Path = SAMPLES) -> dict[str, Any]:
    truth = json.loads((samples / "ground_truth.json").read_text())
    rows = []
    for name, t in truth.items():
        res = extractor.extract_file(samples / name)
        pred = res.invoice.model_dump(mode="json") if res.invoice else None
        rows.append({"file": name, "route": res.route, "status": res.status, "attempts": res.attempts,
                     "expected_status": EXPECTED_STATUS.get(name, "auto_approved"), "latency_ms": res.latency_ms,
                     "fields": score(pred, t)})
    return {"summary": summarize(rows), "rows": rows}


if __name__ == "__main__":
    from dotenv import load_dotenv

    from invoice.extract import InvoiceExtractor
    from invoice.llm import get_text_llm, get_vision_llm

    load_dotenv()
    report = run(InvoiceExtractor(get_text_llm(), get_vision_llm()))
    for r in report["rows"]:
        wrong = [f for f, ok in r["fields"].items() if not ok]
        print(f"{r['file']:36} {r['route']:6} {r['status']:14} attempts={r['attempts']} wrong={wrong or '-'}")
    print(json.dumps(report["summary"], indent=2))
