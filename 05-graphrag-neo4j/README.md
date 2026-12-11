# 05 · GraphRAG on Neo4j (LangGraph)

Vector RAG struggles with **multi-hop questions** such as *"Which products are built by teams led by
people who previously worked at Orbital Systems?"*. The answer is spread across several documents,
and no single chunk contains it. This project builds a **knowledge graph** from documents with an LLM,
stores it in **Neo4j** next to chunk embeddings, and answers questions with a LangGraph agent. The agent
chooses between **Text-to-Cypher** (precise graph traversal), **vector search with graph expansion**
(descriptive questions), or both.

![stack](https://img.shields.io/badge/Neo4j-5.x-018bff) ![stack](https://img.shields.io/badge/LangGraph-agent-1f6feb) ![stack](https://img.shields.io/badge/Text--to--Cypher-read--only%20guard-orange) ![stack](https://img.shields.io/badge/UI-Streamlit%20%2B%20pyvis-ff4b4b)

## Architecture

```mermaid
flowchart TB
    subgraph Ingestion
      D[Documents] --> C[Chunk] --> E[LLM extraction<br/>entities + relations JSON] --> S[Sanitise labels<br/>dedupe · canonical ids]
      C --> V[bge-small embeddings]
      S --> N[(Neo4j<br/>Entity graph + Chunk vector index)]
      V --> N
    end
    subgraph Query[LangGraph agent]
      Q([Question]) --> R{route + entity linking}
      R -- cypher / hybrid --> G[generate_cypher<br/>live schema + linked names]
      G --> X{run_cypher<br/>guard + READ tx}
      X -- error --> F[repair_cypher] --> X
      X -- rows --> A[synthesize]
      X -- hybrid / empty / gave up --> VS[vector_search<br/>+ 1-hop graph facts]
      R -- vector --> VS --> A
    end
    N -.-> X & VS
```

**Graph model**
```
(:Document)-[:HAS_CHUNK]->(:Chunk {text, embedding})-[:MENTIONS]->(:Entity:Person|Organization|Product|Technology|…)
(:Entity)-[:FOUNDED|LEADS|ACQUIRED|USES|PREVIOUSLY_WORKED_AT|…]->(:Entity)
```

## What's interesting

| Problem | Solution |
|---|---|
| The LLM invents label and relationship names, which are injection risks because Cypher can't parameterise them | Labels go through an allow-list, and relationship types are normalised to `UPPER_SNAKE` by a strict regex. Every value is a bound parameter. |
| The same entity appears under different names ("Priya", "priya  raman") | Canonical `id` (normalised lowercase) with `MERGE`. In the sample, 28 extracted mentions collapse into 7 nodes. |
| Text-to-Cypher misses because entity names don't match | **Entity linking**: exact graph names found in the question are injected into the Cypher prompt. The **schema is read from the live graph**, so the prompt always matches the data. |
| LLM-written Cypher could modify data | **Two layers**. (1) A guard rejects CREATE, MERGE, SET, DELETE, CALL, LOAD CSV and similar clauses. It ignores keywords inside strings and comments, and adds or caps `LIMIT`. (2) Queries run in a **READ transaction** with a timeout, so Neo4j itself refuses writes. |
| Cypher errors | A self-repair loop feeds the Neo4j error back to the LLM (max 3 attempts). After that, the agent falls back to vector search. |
| Vector hits lack relational context | Each retrieved chunk is expanded with the 1-hop facts of the entities it mentions. |

## How it works

**In short:** Vector RAG can't answer "which teams depend on a vendor that had an outage?" because the answer
spans several documents. This project has the LLM **extract a knowledge graph** into Neo4j, then answers with **guarded
Text-to-Cypher** for multi-hop questions and **vector search plus 1-hop graph facts** for everything else, with
automatic fallback between the two.

### Ingestion, step by step
1. `chunk_text()` splits documents. Each chunk is embedded (bge-small, 384 dimensions) and stored as `(:Chunk)` with a vector index.
2. The LLM extracts entities and relations as JSON. `parse_extraction()` dedupes them, normalises types to an allowlist
   (`safe_label`), sanitises relationship types with a regex (`safe_rel_type`, otherwise `RELATED_TO`), and drops relations whose endpoints are unknown.
3. `upsert_graph()` MERGEs `(:Entity)` nodes and the relationships, and links them to their source chunks (`MENTIONS`).

### A question, step by step
1. **`route_and_link`**: classify the question as `cypher`, `vector` or `hybrid`, and **link entity names** in it to real graph
   nodes (deterministic matching, so the Cypher uses names that actually exist).
2. **`generate_cypher`**: the LLM writes Cypher from the live schema (`schema_text()`) and the linked entities.
3. **`run_cypher`**: `validate_cypher()` strips strings and comments, rejects any write clause, `CALL`, `LOAD CSV` or `;`, and caps
   `LIMIT`. The query then runs in a **read transaction with a timeout** (`@unit_of_work`).
4. **Branch**: error with attempts left → **`repair_cypher`** (max 3). Rows found → **`synthesize`**. Empty result or
   still failing → **`vector_search`** fallback.
5. **`vector_search`**: `db.index.vector.queryNodes` plus the 1-hop facts around mentioned entities.
6. **`synthesize`**: an answer citing graph facts and/or passages.

### Module map
| File | Responsibility |
|---|---|
| `graphrag/store.py` | `GraphStore`: schema and vector index, upserts, `run_read` (read transaction plus timeout), vector search, stats |
| `graphrag/extract.py` | Extraction prompt, `parse_extraction()`, `chunk_text()`, `ingest_documents()` |
| `graphrag/cypher_guard.py` | `validate_cypher()`: the read-only allowlist guard |
| `graphrag/agent.py` | The LangGraph flow above, `link_entities()`, `MAX_CYPHER_ATTEMPTS` |
| `graphrag/embeddings.py`, `llm.py`, `ingest.py` | Local embeddings, LLM factory, ingestion CLI |
| `app.py` | Streamlit: Ask view, and an interactive pyvis graph explorer |
| `docker-compose.yml` | Local Neo4j 5 |
| `tests/` | 21 offline tests and 1 real-Neo4j integration test (runs in CI against a Neo4j service container) |

### Design Q&A
- **When is GraphRAG better than vector RAG?** For multi-hop, aggregation and relationship questions ("how many", "who depends on").
  Vector RAG is better for "what does the doc say about X".
- **Isn't LLM-generated Cypher dangerous?** It runs through three layers: a lexical guard, a *read* transaction (the database refuses writes),
  and a timeout plus LIMIT.
- **Why entity linking before Cypher?** LLMs paraphrase names ("Acme Corp" vs "ACME Corporation"). Matching against
  actual node names makes the queries hit.
- **How do you keep the graph clean?** A type allowlist, relationship-type sanitisation, MERGE on a stable `entity_id`, and dropping orphan
  relations.

## Run it

```bash
cd 05-graphrag-neo4j
docker compose up -d                 # Neo4j 5 → browser at http://localhost:7474 (neo4j / password123)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # add GROQ_API_KEY (or switch provider)

python -m graphrag.ingest data/ --clear   # build the graph (or use the "Ingest" button in the UI)
streamlit run app.py
```

Try asking:
- *Which products are built by teams led by people who previously worked at Orbital Systems?* (multi-hop Cypher)
- *Who founded Nimbus Labs and what did the company acquire?*
- *Which technologies does the Nimbus Guard team use?*
- *Summarise Nimbus Labs' 2026 strategy.* (vector route)

The **Explore graph** view draws the knowledge graph interactively. In the Neo4j browser you can run
`MATCH (n:Entity)-[r]->(m:Entity) RETURN n, r, m`.

## Tests

```bash
pytest -q                                                      # 21 offline tests
NEO4J_URI=bolt://localhost:7687 NEO4J_PASSWORD=password123 pytest -q   # + Neo4j integration test
```

The offline tests cover:
- 10 write and admin attacks on the Cypher guard
- string-literal false positives
- label and relationship-type injection
- extraction clean-up
- entity linking
- every agent branch (cypher, repair, unsafe query never executed, give-up fallback, vector, hybrid), using a fake store

The integration test runs against a **real Neo4j**:
- ingestion into the vector index
- a 2-hop question answered by real Cypher
- graph-expanded vector search
- proof that the READ transaction refuses a `CREATE`
