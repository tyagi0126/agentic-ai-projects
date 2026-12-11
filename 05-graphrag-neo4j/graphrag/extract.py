"""LLM-based knowledge-graph extraction and the ingestion pipeline."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_text_splitters import RecursiveCharacterTextSplitter

from graphrag.store import ENTITY_TYPES, GraphStore, entity_id

EXTRACTION_PROMPT = """Extract a knowledge graph from the text.

Entity types (use exactly one of): {types}
Relationship types: short UPPER_SNAKE_CASE verbs, for example WORKS_AT, FOUNDED, LEADS, ACQUIRED,
PARTNERED_WITH, BUILT, USES, LOCATED_IN, INVESTED_IN, PREVIOUSLY_WORKED_AT, COMPETES_WITH, REPORTS_TO.

Rules:
- Use the most complete name for each entity (e.g. "Priya Raman", not "Priya" or "she").
- Only extract relationships that the text states explicitly.
- Every relationship's source and target must also appear in "entities".
- Keep descriptions to one sentence, grounded in the text.

Text:
\"\"\"{text}\"\"\"

Respond with JSON only:
{{"entities": [{{"name": "...", "type": "...", "description": "..."}}],
  "relations": [{{"source": "...", "target": "...", "type": "...", "description": "..."}}]}}"""


def parse_extraction(raw: str) -> tuple[list[dict], list[dict]]:
    """Parse and clean the LLM's JSON: drop malformed items, dedupe, and drop relations to unknown entities."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return [], []

    entities: dict[str, dict] = {}
    for ent in data.get("entities", []):
        name = str(ent.get("name", "")).strip() if isinstance(ent, dict) else ""
        if not name or len(name) > 120:
            continue
        etype = str(ent.get("type", "Concept")).strip().title()
        entities.setdefault(entity_id(name), {
            "name": name,
            "type": etype if etype in ENTITY_TYPES else "Concept",
            "description": str(ent.get("description", ""))[:400],
        })

    relations, seen = [], set()
    for rel in data.get("relations", []):
        if not isinstance(rel, dict):
            continue
        src, dst = entity_id(str(rel.get("source", ""))), entity_id(str(rel.get("target", "")))
        rtype = str(rel.get("type", "RELATED_TO"))
        key = (src, rtype.upper(), dst)
        if src in entities and dst in entities and src != dst and key not in seen:
            seen.add(key)
            relations.append({
                "source": entities[src]["name"], "target": entities[dst]["name"],
                "type": rtype, "description": str(rel.get("description", ""))[:300],
            })
    return list(entities.values()), relations


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap, separators=["\n## ", "\n\n", "\n", ". ", " "])
    return [c for c in splitter.split_text(text) if c.strip()]


def ingest_documents(
    paths: list[Path],
    store: GraphStore,
    llm: BaseChatModel,
    embeddings: Embeddings,
    on_progress: Callable[[str], None] = print,
) -> dict[str, int]:
    store.setup_schema()
    totals = {"chunks": 0, "entities": 0, "relations": 0}
    for path in paths:
        chunks = chunk_text(path.read_text(encoding="utf-8"))
        vectors = embeddings.embed_documents(chunks)
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            chunk_id = f"{path.name}:{i}:{hashlib.sha1(chunk.encode()).hexdigest()[:8]}"
            store.upsert_chunk(path.name, chunk_id, chunk, vector)
            entities, relations = parse_extraction(str(llm.invoke(EXTRACTION_PROMPT.format(types=", ".join(ENTITY_TYPES), text=chunk)).content))
            store.upsert_graph(chunk_id, entities, relations)
            totals["chunks"] += 1
            totals["entities"] += len(entities)
            totals["relations"] += len(relations)
            on_progress(f"{path.name} chunk {i + 1}/{len(chunks)}: {len(entities)} entities, {len(relations)} relations")
    return totals
