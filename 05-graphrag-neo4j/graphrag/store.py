"""Neo4j access layer: schema setup, idempotent upserts, read-only Cypher, vector search.

Graph model
-----------
    (:Document {name})-[:HAS_CHUNK]->(:Chunk {id, text, embedding})-[:MENTIONS]->(:Entity:<Type> {id, name, description})
    (:Entity)-[:<RELATION_TYPE> {description}]->(:Entity)

Labels and relationship types can't be passed as Cypher parameters. Every
label and type is checked against an allow-list or a strict regex before it
reaches a query string. Everything else is a bound parameter.
"""

from __future__ import annotations

import re
from typing import Any

from neo4j import Driver, GraphDatabase, Query, unit_of_work

ENTITY_TYPES = ("Person", "Organization", "Product", "Technology", "Location", "Event", "Concept")
_REL_TYPE = re.compile(r"^[A-Z][A-Z0-9_]{0,49}$")


def entity_id(name: str) -> str:
    """Canonical key so 'Nimbus Labs', 'nimbus labs' and 'Nimbus  Labs' merge into one node."""
    return re.sub(r"\s+", " ", name).strip().lower()


def safe_label(label: str) -> str:
    return label if label in ENTITY_TYPES else "Concept"


def safe_rel_type(rel: str) -> str:
    rel = re.sub(r"[^A-Za-z0-9]+", "_", rel).strip("_").upper()
    return rel if _REL_TYPE.match(rel) else "RELATED_TO"


class GraphStore:
    def __init__(self, uri: str, user: str, password: str, embedding_dim: int = 384, database: str = "neo4j"):
        self.driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        self.embedding_dim = embedding_dim

    def close(self) -> None:
        self.driver.close()

    def verify(self) -> None:
        self.driver.verify_connectivity()

    # ------------------------------------------------------------------ setup
    def setup_schema(self) -> None:
        statements = [
            "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT document_name IF NOT EXISTS FOR (d:Document) REQUIRE d.name IS UNIQUE",
            (
                "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON (c.embedding) "
                f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(self.embedding_dim)}, `vector.similarity_function`: 'cosine'}}}}"
            ),
        ]
        for stmt in statements:
            self.driver.execute_query(stmt, database_=self.database)
        self.driver.execute_query("CALL db.awaitIndexes(60)", database_=self.database)

    def clear(self) -> None:
        self.driver.execute_query("MATCH (n) DETACH DELETE n", database_=self.database)

    # ------------------------------------------------------------------ writes (ingestion only)
    def upsert_chunk(self, document: str, chunk_id: str, text: str, embedding: list[float]) -> None:
        self.driver.execute_query(
            """
            MERGE (d:Document {name: $document})
            MERGE (c:Chunk {id: $chunk_id})
            SET c.text = $text, c.document = $document
            WITH d, c
            CALL db.create.setNodeVectorProperty(c, 'embedding', $embedding)
            MERGE (d)-[:HAS_CHUNK]->(c)
            """,
            document=document, chunk_id=chunk_id, text=text, embedding=embedding, database_=self.database,
        )

    def upsert_graph(self, chunk_id: str, entities: list[dict], relations: list[dict]) -> None:
        with self.driver.session(database=self.database) as session:
            for ent in entities:
                label = safe_label(ent.get("type", "Concept"))
                session.run(
                    Query(  # label is allow-listed above; every value is a parameter
                        f"""
                        MERGE (e:Entity {{id: $id}})
                        ON CREATE SET e.name = $name, e.description = $description
                        ON MATCH SET e.description = CASE WHEN size(coalesce(e.description, '')) < size($description)
                                                          THEN $description ELSE e.description END
                        SET e:{label}
                        WITH e
                        MATCH (c:Chunk {{id: $chunk_id}})
                        MERGE (c)-[:MENTIONS]->(e)
                        """
                    ),
                    id=entity_id(ent["name"]), name=ent["name"].strip(), description=ent.get("description", ""), chunk_id=chunk_id,
                )
            for rel in relations:
                rel_type = safe_rel_type(rel.get("type", "RELATED_TO"))
                session.run(
                    Query(
                        f"""
                        MATCH (a:Entity {{id: $source}}), (b:Entity {{id: $target}})
                        MERGE (a)-[r:{rel_type}]->(b)
                        SET r.description = $description
                        """
                    ),
                    source=entity_id(rel["source"]), target=entity_id(rel["target"]), description=rel.get("description", ""),
                )

    # ------------------------------------------------------------------ reads (query time)
    def run_read(self, cypher: str, params: dict | None = None, timeout_s: float = 10.0) -> list[dict[str, Any]]:
        """Execute in a READ transaction. Neo4j itself rejects any write here (defence in depth)."""

        @unit_of_work(timeout=timeout_s)
        def work(tx):
            return [r.data() for r in tx.run(cypher, params or {})]

        with self.driver.session(database=self.database) as session:
            return session.execute_read(work)

    def vector_search(self, embedding: list[float], k: int = 4) -> list[dict[str, Any]]:
        """Top-k chunks plus the entities they mention and those entities' 1-hop relations (graph expansion)."""
        return self.run_read(
            """
            CALL db.index.vector.queryNodes('chunk_embedding', $k, $embedding) YIELD node, score
            OPTIONAL MATCH (node)-[:MENTIONS]->(e:Entity)
            OPTIONAL MATCH (e)-[r]-(n:Entity)
            WITH node, score, e, collect(DISTINCT e.name + ' -[' + type(r) + ']- ' + n.name)[..8] AS facts
            RETURN node.text AS text, node.document AS document, score,
                   collect(DISTINCT e.name) AS entities, reduce(acc = [], f IN collect(facts) | acc + f) AS facts
            ORDER BY score DESC
            """,
            {"embedding": embedding, "k": k},
        )

    def schema_text(self) -> str:
        """Compact schema description for the Text-to-Cypher prompt, built from the live graph."""
        labels = [r["label"] for r in self.run_read(
            "MATCH (e:Entity) UNWIND labels(e) AS label WITH label WHERE label <> 'Entity' "
            "RETURN label, count(*) AS n ORDER BY n DESC"
        )]
        rels = self.run_read(
            "MATCH (a:Entity)-[r]->(b:Entity) "
            "WITH [l IN labels(a) WHERE l <> 'Entity'][0] AS src, type(r) AS rel, [l IN labels(b) WHERE l <> 'Entity'][0] AS dst "
            "RETURN src, rel, dst, count(*) AS n ORDER BY n DESC LIMIT 60"
        )
        lines = [
            "Node labels: Entity (every entity) plus one type label: " + ", ".join(labels),
            "Entity properties: id (lowercase name), name, description",
            "Other nodes: (:Document {name})-[:HAS_CHUNK]->(:Chunk {id, text})-[:MENTIONS]->(:Entity)",
            "Relationship patterns (source label)-[TYPE]->(target label):",
        ]
        lines += [f"  (:{r['src']})-[:{r['rel']}]->(:{r['dst']})" for r in rels]
        return "\n".join(lines)

    def entity_names(self, limit: int = 300) -> list[str]:
        return [r["name"] for r in self.run_read("MATCH (e:Entity) RETURN e.name AS name ORDER BY name LIMIT $limit", {"limit": limit})]

    def stats(self) -> dict[str, int]:
        row = self.run_read(
            "CALL () { MATCH (e:Entity) RETURN count(e) AS entities } "
            "CALL () { MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS relations } "
            "CALL () { MATCH (c:Chunk) RETURN count(c) AS chunks } "
            "CALL () { MATCH (d:Document) RETURN count(d) AS documents } "
            "RETURN entities, relations, chunks, documents"
        )
        return row[0] if row else {}

    def edges(self, limit: int = 300) -> list[dict[str, Any]]:
        return self.run_read(
            "MATCH (a:Entity)-[r]->(b:Entity) "
            "RETURN a.name AS source, [l IN labels(a) WHERE l <> 'Entity'][0] AS source_type, type(r) AS rel, "
            "b.name AS target, [l IN labels(b) WHERE l <> 'Entity'][0] AS target_type LIMIT $limit",
            {"limit": limit},
        )
