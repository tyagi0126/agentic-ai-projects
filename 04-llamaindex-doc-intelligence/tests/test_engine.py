"""Offline tests with a scripted LLM and mock embeddings (no network, no API key)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from llama_index.core.base.llms.types import CompletionResponse, CompletionResponseGen, LLMMetadata
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import CustomLLM

import api
from docintel.engine import DocumentIntelligence

DATA = Path(__file__).resolve().parent.parent / "data"


class ScriptedLLM(CustomLLM):
    """Answers each LlamaIndex prompt type with a well-formed canned reply."""

    prompts: list[str] = []

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=8000, num_output=256, model_name="scripted")

    def _reply(self, prompt: str) -> str:
        if "<Tools>" in prompt:  # SubQuestionQueryEngine question generator
            items = [
                {"sub_question": "What is the uptime commitment?", "tool_name": "acme_cloud_sla"},
                {"sub_question": "What is the uptime commitment?", "tool_name": "zenith_cloud_sla"},
            ]
            return f"```json\n{json.dumps({'items': items})}\n```"
        if "return the choice" in prompt:  # RouterQueryEngine selector
            choice = 2 if "summar" in prompt.split("question:")[-1].lower() else 1
            return json.dumps([{"choice": choice, "reason": "scripted"}])
        return "Scripted answer [1]."

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        self.prompts.append(prompt)
        return CompletionResponse(text=self._reply(prompt))

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        yield self.complete(prompt)


@pytest.fixture
def engine(tmp_path):
    eng = DocumentIntelligence(tmp_path / "storage", llm=ScriptedLLM(), embed_model=MockEmbedding(embed_dim=16))
    eng.ingest(sorted(DATA.glob("*.md")))
    return eng


def test_ingest_lists_documents(engine):
    docs = engine.documents()
    assert set(docs) == {"acme_cloud_sla.md", "zenith_cloud_sla.md"}
    assert all(n >= 1 for n in docs.values())


def test_reingest_replaces_not_duplicates(engine):
    before = engine.documents()
    engine.ingest([DATA / "acme_cloud_sla.md"])
    assert engine.documents() == before


def test_persist_and_reload(engine, tmp_path):
    reloaded = DocumentIntelligence(tmp_path / "storage", llm=ScriptedLLM(), embed_model=MockEmbedding(embed_dim=16))
    assert reloaded.documents() == engine.documents()


def test_delete(engine):
    assert engine.delete("acme_cloud_sla.md")
    assert list(engine.documents()) == ["zenith_cloud_sla.md"]
    assert not engine.delete("missing.pdf")


def test_qa_returns_citations_filtered_to_file(engine):
    res = engine.query("What are the support response times?", mode="qa", top_k=3, file_names=["zenith_cloud_sla.md"])
    assert res.answer == "Scripted answer [1]."
    assert res.sources and {s.file_name for s in res.sources} == {"zenith_cloud_sla.md"}


def test_router_picks_summary_or_qa(engine):
    assert engine.query("Summarize the documents", mode="auto").mode == "auto → summary"
    assert engine.query("What is the backup retention?", mode="auto").mode == "auto → qa"


def test_compare_generates_sub_questions_per_document(engine):
    res = engine.query("Compare uptime commitments of Acme and Zenith", mode="compare")
    assert len(res.sub_questions) == 2
    assert {s.file_name for s in res.sources} <= {"acme_cloud_sla.md", "zenith_cloud_sla.md"}


def test_empty_index_message(tmp_path):
    eng = DocumentIntelligence(tmp_path / "empty", llm=ScriptedLLM(), embed_model=MockEmbedding(embed_dim=16))
    assert "No documents" in eng.query("anything").answer


def test_api_upload_query_delete(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    api.app.dependency_overrides[api.get_engine] = lambda: engine
    try:
        client = TestClient(api.app)
        note = b"# Team notes\nThe offsite is in Goa in March."
        r = client.post("/documents", files=[("files", ("notes.md", note, "text/markdown"))])
        assert r.status_code == 200 and r.json()["ingested"] == ["notes.md"]
        assert "notes.md" in client.get("/documents").json()

        r = client.post("/query", json={"question": "Where is the offsite?", "mode": "qa", "file_names": ["notes.md"]})
        assert r.status_code == 200 and r.json()["sources"][0]["file_name"] == "notes.md"

        assert client.post("/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).status_code == 400
        assert client.delete("/documents/notes.md").status_code == 200
        assert client.delete("/documents/notes.md").status_code == 404
    finally:
        api.app.dependency_overrides.clear()
        shutil.rmtree(tmp_path / "uploads", ignore_errors=True)
