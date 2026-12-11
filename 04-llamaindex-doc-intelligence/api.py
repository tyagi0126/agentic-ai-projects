"""FastAPI service for the LlamaIndex document-intelligence engine.

Run:  uvicorn api:app --reload        (docs at http://localhost:8000/docs)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from docintel.engine import SUPPORTED_SUFFIXES, DocumentIntelligence
from docintel.models import FastEmbedEmbedding, make_llm

load_dotenv()

ROOT = Path(__file__).resolve().parent
STORAGE_DIR = ROOT / "storage"
UPLOAD_DIR = ROOT / "uploads"
SAMPLE_DIR = ROOT / "data"
MAX_UPLOAD_MB = 20


@lru_cache
def get_engine() -> DocumentIntelligence:
    engine = DocumentIntelligence(STORAGE_DIR, llm=make_llm(), embed_model=FastEmbedEmbedding())
    if not engine.documents():  # first start: index the sample documents
        engine.ingest(sorted(SAMPLE_DIR.glob("*.md")))
    return engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title="Document Intelligence API",
    description="Upload PDFs or notes and query them with LlamaIndex: cited Q&A, summaries, LLM routing and multi-document comparison.",
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: Literal["auto", "qa", "summary", "compare"] = "auto"
    top_k: int = Field(5, ge=1, le=20)
    file_names: list[str] | None = Field(None, description="Restrict the query to these documents")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def list_documents(engine: DocumentIntelligence = Depends(get_engine)) -> dict[str, int]:
    """file name → number of indexed chunks."""
    return engine.documents()


@app.post("/documents")
async def upload(files: list[UploadFile] = File(...), engine: DocumentIntelligence = Depends(get_engine)) -> dict:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.filename or "").name  # strip any client-supplied directories
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            raise HTTPException(400, f"{name!r}: only {sorted(SUPPORTED_SUFFIXES)} are supported")
        content = await f.read()
        if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{name!r} exceeds {MAX_UPLOAD_MB} MB")
        path = UPLOAD_DIR / name
        path.write_bytes(content)
        saved.append(path)
    ingested = await run_in_threadpool(engine.ingest, saved)
    return {"ingested": ingested, "documents": engine.documents()}


@app.delete("/documents/{file_name}")
def delete_document(file_name: str, engine: DocumentIntelligence = Depends(get_engine)) -> dict:
    if not engine.delete(file_name):
        raise HTTPException(404, f"{file_name!r} is not indexed")
    return {"deleted": file_name}


@app.post("/query")
async def query(req: QueryRequest, engine: DocumentIntelligence = Depends(get_engine)) -> dict:
    try:
        result = await run_in_threadpool(engine.query, req.question, req.mode, req.top_k, req.file_names)
    except Exception as exc:
        raise HTTPException(502, f"LLM/engine failure: {exc}") from exc
    return asdict(result)
