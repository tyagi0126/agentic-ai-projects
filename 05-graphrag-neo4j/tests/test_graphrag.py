"""Offline unit tests (fake LLM + fake store) and an optional Neo4j integration test."""

import os
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from graphrag.agent import MAX_CYPHER_ATTEMPTS, build_agent, link_entities
from graphrag.cypher_guard import UnsafeCypherError, validate_cypher
from graphrag.extract import parse_extraction
from graphrag.store import entity_id, safe_label, safe_rel_type

EMB = DeterministicFakeEmbedding(size=384)


# ----------------------------------------------------------------------------- guard
@pytest.mark.parametrize("cypher", [
    "CREATE (n:Person {name: 'x'}) RETURN n",
    "MATCH (n) DETACH DELETE n",
    "MATCH (n) SET n.name = 'x' RETURN n",
    "MERGE (n:Entity {id: 'x'}) RETURN n",
    "MATCH (n) RETURN n; MATCH (m) DELETE m",
    "CALL dbms.components()",
    "MATCH (n) CALL { WITH n DELETE n } RETURN 1",
    "LOAD CSV FROM 'file:///x' AS row RETURN row",
    "MATCH (n) REMOVE n:Person RETURN n",
    "DROP CONSTRAINT entity_id",
])
def test_guard_blocks_writes(cypher):
    with pytest.raises(UnsafeCypherError):
        validate_cypher(cypher)


def test_guard_ignores_keywords_inside_strings_and_adds_limit():
    out = validate_cypher("```cypher\nMATCH (e:Entity) WHERE e.description CONTAINS 'CREATE a DELETE' RETURN e.name AS name\n```")
    assert out.endswith("LIMIT 50")


def test_guard_caps_limit():
    assert validate_cypher("MATCH (e) RETURN e.name LIMIT 10000", max_rows=20).endswith("LIMIT 20")


# ----------------------------------------------------------------------------- extraction & sanitisation
def test_parse_extraction_cleans_llm_output():
    raw = """Here you go:
    {"entities": [{"name": "Priya Raman", "type": "person", "description": "CEO"},
                  {"name": "priya  raman", "type": "Person"},
                  {"name": "Nimbus Labs", "type": "Company"},
                  {"name": ""}],
     "relations": [{"source": "Priya Raman", "target": "Nimbus Labs", "type": "founded"},
                   {"source": "Priya Raman", "target": "Ghost Corp", "type": "WORKS_AT"},
                   {"source": "Priya Raman", "target": "Nimbus Labs", "type": "FOUNDED"}]}"""
    entities, relations = parse_extraction(raw)
    assert [(e["name"], e["type"]) for e in entities] == [("Priya Raman", "Person"), ("Nimbus Labs", "Concept")]
    assert len(relations) == 1  # unknown target dropped, duplicate dropped
    assert parse_extraction("not json") == ([], [])


def test_label_and_relationship_sanitisation_blocks_injection():
    assert safe_label("Person") == "Person"
    assert safe_label("Person) DETACH DELETE (n") == "Concept"
    assert safe_rel_type("works at") == "WORKS_AT"
    assert safe_rel_type("X]->() DELETE n //") == "X_DELETE_N"
    assert safe_rel_type("123") == "RELATED_TO"
    assert entity_id("  Nimbus   Labs ") == "nimbus labs"


def test_entity_linking():
    names = ["Nimbus Labs", "Nimbus Insight", "Orbital Systems", "Priya Raman", "Qdrant"]
    linked = link_entities("Which products does Nimbus Labs build, and who worked at Orbital?", names)
    assert linked[0] == "Nimbus Labs" and "Orbital Systems" in linked and "Qdrant" not in linked


# ----------------------------------------------------------------------------- agent with a fake store
class FakeStore:
    def __init__(self, rows=None, fail_times=0):
        self.rows, self.fail_times, self.queries = rows or [], fail_times, []

    def schema_text(self):
        return "Node labels: Person, Organization"

    def entity_names(self, limit=300):
        return ["Nimbus Labs", "Priya Raman"]

    def run_read(self, cypher, params=None, timeout_s=10.0):
        self.queries.append(cypher)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("Invalid input 'RETRUN'")
        return self.rows

    def vector_search(self, embedding, k=4):
        return [{"text": "Nimbus Labs was founded in 2019.", "document": "company_profiles.md", "score": 0.9, "entities": ["Nimbus Labs"], "facts": ["Priya Raman -[FOUNDED]- Nimbus Labs"]}]


def run(responses, store, question="Who founded Nimbus Labs?"):
    return build_agent(FakeListChatModel(responses=responses), store, EMB).invoke({"question": question})


def test_cypher_route_answers_from_graph():
    store = FakeStore(rows=[{"founder": "Priya Raman"}])
    out = run(['{"route": "cypher"}', "MATCH (p:Person)-[:FOUNDED]->(:Organization {name: 'Nimbus Labs'}) RETURN p.name AS founder", "Priya Raman."], store)
    assert out["graph_rows"] == [{"founder": "Priya Raman"}] and out["passages"] == []
    assert out["linked_entities"][0] == "Nimbus Labs"
    assert store.queries[0].endswith("LIMIT 50")


def test_cypher_error_is_repaired():
    store = FakeStore(rows=[{"n": 1}], fail_times=1)
    # Passes the guard, fails in the database (fail_times=1), then the repaired query succeeds.
    out = run(['{"route": "cypher"}', "MATCH (n) RETURN n.nme AS n", "MATCH (n) RETURN count(n) AS n", "One."], store)
    assert out["attempts"] == 2 and any("repair_cypher" in t for t in out["trace"])


def test_unsafe_cypher_is_never_executed():
    store = FakeStore(rows=[{"n": 1}])
    run(['{"route": "cypher"}', "MATCH (n) DETACH DELETE n", "MATCH (n) RETURN count(n) AS n", "One."], store)
    assert all("DELETE" not in q for q in store.queries)


def test_gives_up_on_cypher_and_falls_back_to_vector():
    store = FakeStore(fail_times=99)
    responses = ['{"route": "cypher"}', "MATCH (n) RETRUN n"] + ["MATCH (n) RETRUN n"] * (MAX_CYPHER_ATTEMPTS - 1) + ["Founded in 2019 [company_profiles.md]."]
    out = run(responses, store)
    assert out["attempts"] == MAX_CYPHER_ATTEMPTS and out["passages"]
    assert out["answer"].startswith("Founded in 2019")


def test_vector_route_skips_cypher():
    store = FakeStore()
    out = run(['{"route": "vector"}', "Answer."], store, "Summarise the 2026 strategy")
    assert store.queries == [] and len(out["passages"]) == 1


def test_hybrid_uses_both():
    store = FakeStore(rows=[{"x": 1}])
    out = run(['{"route": "hybrid"}', "MATCH (n) RETURN n.name AS x", "Both."], store)
    assert out["graph_rows"] and out["passages"]


# ----------------------------------------------------------------------------- Neo4j integration (optional)
@pytest.mark.neo4j
@pytest.mark.skipif(not os.getenv("NEO4J_URI"), reason="set NEO4J_URI (and NEO4J_USER/NEO4J_PASSWORD) to run against a real Neo4j")
def test_neo4j_end_to_end(tmp_path: Path):
    from graphrag.extract import ingest_documents
    from graphrag.store import GraphStore

    store = GraphStore(os.environ["NEO4J_URI"], os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password123"))
    store.clear()
    doc = tmp_path / "mini.md"
    doc.write_text("Priya Raman founded Nimbus Labs. Nimbus Labs acquired Fathom AI.")
    extraction = """{"entities": [{"name": "Priya Raman", "type": "Person"}, {"name": "Nimbus Labs", "type": "Organization"},
                                  {"name": "Fathom AI", "type": "Organization"}],
                     "relations": [{"source": "Priya Raman", "target": "Nimbus Labs", "type": "FOUNDED"},
                                   {"source": "Nimbus Labs", "target": "Fathom AI", "type": "ACQUIRED"}]}"""
    ingest_documents([doc], store, FakeListChatModel(responses=[extraction]), EMB, on_progress=lambda _: None)
    assert store.stats() == {"entities": 3, "relations": 2, "chunks": 1, "documents": 1}
    assert "(:Organization)-[:ACQUIRED]->(:Organization)" in store.schema_text()

    # Two-hop question answered by a real Cypher query, through the agent.
    agent = build_agent(FakeListChatModel(responses=[
        '{"route": "cypher"}',
        'MATCH (p:Person)-[:FOUNDED]->(o:Organization)-[:ACQUIRED]->(c:Organization) RETURN p.name AS founder, c.name AS acquired',
        "Priya Raman's company acquired Fathom AI.",
    ]), store, EMB)
    out = agent.invoke({"question": "What did the company founded by Priya Raman acquire?"})
    assert out["graph_rows"] == [{"founder": "Priya Raman", "acquired": "Fathom AI"}]

    hits = store.vector_search(EMB.embed_query("Nimbus Labs"), k=1)
    assert hits and hits[0]["document"] == "mini.md" and "Nimbus Labs" in hits[0]["entities"]

    # The READ transaction refuses writes even if the guard were bypassed.
    with pytest.raises(Exception):
        store.run_read("CREATE (:Entity {id: 'evil'})")
    store.clear()
    store.close()
