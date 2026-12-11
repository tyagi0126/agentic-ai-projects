"""GraphRAG question answering as a LangGraph state machine.

    route_and_link ──cypher/hybrid──▶ generate_cypher ─▶ run_cypher ──error & retries──▶ repair_cypher ─┐
          │                                                 │  ▲                                          │
          │                                                 │  └──────────────────────────────────────────┘
          │                                                 ├─ rows & route=cypher ─────────────────▶ synthesize ─▶ END
          │                                                 └─ hybrid / empty / failed ─▶ vector_search ─▶ synthesize
          └──vector──────────────────────────────────────────────────────────────▶ vector_search ─┘

* Text-to-Cypher answers structured, multi-hop questions ("who leads the team that built X?").
* Vector search with 1-hop graph expansion answers fuzzy or descriptive questions.
* If Cypher fails or returns nothing, the agent falls back to vector search.
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from graphrag.cypher_guard import UnsafeCypherError, strip_fences, validate_cypher

MAX_CYPHER_ATTEMPTS = 3

ROUTER_PROMPT = """Classify how to answer the question over a knowledge graph of companies, people, products and technologies.
- "cypher": precise or structured questions about entities and their relationships: who/which/how many,
  multi-hop chains ("products built by teams led by former X employees"), lists and counts.
- "vector": open-ended or descriptive questions answered best by reading passages ("what is the strategy for…", "summarise…").
- "hybrid": needs both precise relationships and descriptive context.

Question: {question}
Respond with JSON only: {{"route": "cypher" | "vector" | "hybrid"}}"""

CYPHER_PROMPT = """You write Neo4j Cypher (version 5) to answer a question. Output a single READ-ONLY query.

Graph schema:
{schema}

Entities in the graph that look relevant to the question (exact names):
{linked}

Rules:
- Only MATCH / OPTIONAL MATCH / WITH / WHERE / UNWIND / RETURN / ORDER BY / LIMIT. Never write data.
- Match entities by exact name from the list above, e.g. (p:Person {{name: "Priya Raman"}}), or by
  case-insensitive search: WHERE toLower(e.name) CONTAINS "orbital".
- Relationship direction may be uncertain, so prefer undirected patterns like (a)-[:LEADS]-(b) for 1-hop.
- Return human-readable properties with clear aliases (e.g. RETURN p.name AS person), not whole nodes.
- Return just the Cypher, with no explanation and no markdown.

Example:
Q: Which companies did Nimbus Labs acquire?
Cypher: MATCH (:Organization {{name: "Nimbus Labs"}})-[:ACQUIRED]->(c:Organization) RETURN c.name AS company

Question: {question}
Cypher:"""

REPAIR_PROMPT = """The Cypher query below failed or was rejected. Write a corrected read-only query.

Graph schema:
{schema}

Relevant entity names: {linked}
Question: {question}
Failed query:
{cypher}
Error: {error}

Return only the corrected Cypher."""

ANSWER_PROMPT = """Answer the question using ONLY the evidence below. Be concise and specific.
When you use a passage, cite its document in brackets like [company_profile.md].
If the evidence does not answer the question, say so.

Question: {question}

Graph query results (from Cypher):
{graph}

Passages (vector search, with related graph facts):
{passages}

Answer:"""


class Store(Protocol):
    def schema_text(self) -> str: ...
    def entity_names(self, limit: int = 300) -> list[str]: ...
    def run_read(self, cypher: str, params: dict | None = None, timeout_s: float = 10.0) -> list[dict[str, Any]]: ...
    def vector_search(self, embedding: list[float], k: int = 4) -> list[dict[str, Any]]: ...


class GraphRAGState(TypedDict, total=False):
    question: str
    route: Literal["cypher", "vector", "hybrid"]
    linked_entities: list[str]
    schema: str
    cypher: str
    cypher_error: str | None
    attempts: int
    graph_rows: list[dict[str, Any]]
    passages: list[dict[str, Any]]
    answer: str
    trace: Annotated[list[str], operator.add]


def link_entities(question: str, names: list[str], limit: int = 10) -> list[str]:
    """Cheap deterministic entity linking: full-name or distinctive-token matches in the question."""
    q = question.lower()
    q_tokens = set(re.findall(r"[a-z0-9]+", q))
    scored = []
    for name in names:
        lname = name.lower()
        if lname in q:
            scored.append((2.0 + len(lname) / 100, name))
            continue
        tokens = [t for t in re.findall(r"[a-z0-9]+", lname) if len(t) > 3]
        hits = sum(t in q_tokens for t in tokens)
        if tokens and hits:
            scored.append((hits / len(tokens), name))
    return [name for _, name in sorted(scored, reverse=True)[:limit]]


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def build_agent(llm: BaseChatModel, store: Store, embeddings: Embeddings, top_k: int = 4):
    def ask(prompt: str) -> str:
        return str(llm.invoke(prompt).content).strip()

    def route_and_link(state: GraphRAGState) -> GraphRAGState:
        route = _json(ask(ROUTER_PROMPT.format(question=state["question"]))).get("route", "hybrid")
        route = route if route in ("cypher", "vector", "hybrid") else "hybrid"
        linked = link_entities(state["question"], store.entity_names())
        return {"route": route, "linked_entities": linked, "attempts": 0, "graph_rows": [], "passages": [],
                "trace": [f"route → {route}; linked entities: {linked or 'none'}"]}

    def generate_cypher(state: GraphRAGState) -> GraphRAGState:
        schema = store.schema_text()
        cypher = strip_fences(ask(CYPHER_PROMPT.format(schema=schema, linked=", ".join(state["linked_entities"]) or "(none found)", question=state["question"])))
        return {"schema": schema, "cypher": cypher, "attempts": 1, "trace": ["generate_cypher"]}

    def run_cypher(state: GraphRAGState) -> GraphRAGState:
        try:
            safe = validate_cypher(state["cypher"])
            rows = store.run_read(safe)
            return {"cypher": safe, "graph_rows": rows, "cypher_error": None, "trace": [f"run_cypher → {len(rows)} rows"]}
        except UnsafeCypherError as exc:
            return {"cypher_error": f"Rejected by guard: {exc}", "trace": [f"run_cypher → guard: {exc}"]}
        except Exception as exc:  # Neo4j syntax/semantic errors, timeouts
            msg = str(getattr(exc, "message", None) or exc)[:500]
            return {"cypher_error": msg, "trace": [f"run_cypher → error: {msg[:120]}"]}

    def repair_cypher(state: GraphRAGState) -> GraphRAGState:
        cypher = strip_fences(ask(REPAIR_PROMPT.format(
            schema=state["schema"], linked=", ".join(state["linked_entities"]), question=state["question"],
            cypher=state["cypher"], error=state["cypher_error"])))
        return {"cypher": cypher, "attempts": state["attempts"] + 1, "trace": [f"repair_cypher (attempt {state['attempts'] + 1})"]}

    def vector_search(state: GraphRAGState) -> GraphRAGState:
        hits = store.vector_search(embeddings.embed_query(state["question"]), k=top_k)
        return {"passages": hits, "trace": [f"vector_search → {len(hits)} chunks (+ graph neighbourhood)"]}

    def synthesize(state: GraphRAGState) -> GraphRAGState:
        graph = json.dumps(state.get("graph_rows", [])[:50], default=str) if state.get("graph_rows") else "(none)"
        passages = "\n\n".join(
            f"[{p['document']}] {p['text']}\nRelated facts: {'; '.join(p.get('facts') or []) or '-'}" for p in state.get("passages", [])
        ) or "(none)"
        return {"answer": ask(ANSWER_PROMPT.format(question=state["question"], graph=graph, passages=passages)), "trace": ["synthesize"]}

    def after_route(state: GraphRAGState) -> str:
        return "vector_search" if state["route"] == "vector" else "generate_cypher"

    def after_cypher(state: GraphRAGState) -> str:
        if state.get("cypher_error") and state["attempts"] < MAX_CYPHER_ATTEMPTS:
            return "repair_cypher"
        if state["route"] == "cypher" and state.get("graph_rows"):
            return "synthesize"
        return "vector_search"  # hybrid, empty result, or Cypher gave up → fall back to passages

    g = StateGraph(GraphRAGState)
    for name, fn in [("route_and_link", route_and_link), ("generate_cypher", generate_cypher), ("run_cypher", run_cypher),
                     ("repair_cypher", repair_cypher), ("vector_search", vector_search), ("synthesize", synthesize)]:
        g.add_node(name, fn)
    g.add_edge(START, "route_and_link")
    g.add_conditional_edges("route_and_link", after_route, ["generate_cypher", "vector_search"])
    g.add_edge("generate_cypher", "run_cypher")
    g.add_conditional_edges("run_cypher", after_cypher, ["repair_cypher", "synthesize", "vector_search"])
    g.add_edge("repair_cypher", "run_cypher")
    g.add_edge("vector_search", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()
