"""FastAPI service: upload → extract → validate → approve (with duplicate protection).

Run:  uvicorn api:app --reload     (docs at http://localhost:8000/docs)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from invoice.extract import InvoiceExtractor, load_document
from invoice.schema import Invoice
from invoice.store import InvoiceStore
from invoice.validate import validate

load_dotenv()
MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(title="Invoice Extraction API", version="1.0",
              description="PDF/image invoices → validated JSON, with self-correction and human review routing.")


@lru_cache
def get_extractor() -> InvoiceExtractor:
    from invoice.llm import get_text_llm, get_vision_llm

    return InvoiceExtractor(get_text_llm(), get_vision_llm())


@lru_cache
def get_store() -> InvoiceStore:
    return InvoiceStore()


class ApproveRequest(BaseModel):
    invoice: Invoice
    source_file: str = ""
    reviewer_note: str = ""
    override_errors: bool = False


@app.post("/extract")
async def extract(file: UploadFile = File(...), extractor: InvoiceExtractor = Depends(get_extractor),
                  store: InvoiceStore = Depends(get_store)) -> dict[str, Any]:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (15 MB max)")
    try:
        doc = load_document(data, file.filename or "upload")
    except ValueError as e:
        raise HTTPException(415, str(e)) from e
    try:
        result = extractor.extract(doc)
    except Exception as e:  # provider/auth errors
        raise HTTPException(502, f"Extraction failed: {type(e).__name__}: {e}") from e
    out = result.to_dict()
    out["duplicate_of"] = store.find_duplicate(result.invoice) if result.invoice else None
    return out


@app.post("/validate")
def validate_invoice(inv: Invoice) -> dict[str, Any]:
    return {"issues": [i.dict() for i in validate(inv)]}


@app.post("/invoices", status_code=201)
def approve(req: ApproveRequest, store: InvoiceStore = Depends(get_store)) -> dict[str, Any]:
    issues = validate(req.invoice)
    if any(i.severity == "error" for i in issues) and not req.override_errors:
        raise HTTPException(422, {"message": "Validation errors; set override_errors with a reviewer_note to approve anyway",
                                  "issues": [i.dict() for i in issues]})
    if req.override_errors and not req.reviewer_note.strip():
        raise HTTPException(422, "An override needs a reviewer_note")
    try:
        return {"id": store.approve(req.invoice, req.source_file, req.reviewer_note)}
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/invoices")
def list_invoices(store: InvoiceStore = Depends(get_store)) -> list[dict[str, Any]]:
    return store.list()
