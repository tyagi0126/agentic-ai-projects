# 01 · Self-Correcting Agentic RAG (LangGraph)

A knowledge assistant that doesn't just *retrieve-then-generate*: a **LangGraph state machine**
decides whether to retrieve, grades the evidence, reformulates the query when retrieval fails,
and checks its own answer for hallucinations before returning it.

![stack](https://img.shields.io/badge/LangGraph-state%20machine-1f6feb) ![stack](https://img.shields.io/badge/Retrieval-FAISS%20%2B%20BM25%20%2B%20RRF-orange) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b) ![stack](https://img.shields.io/badge/LLM-Groq%20%7C%20OpenAI%20%7C%20Ollama-6e40c9)

## Architecture

```mermaid
flowchart TD
    Q([User question + chat history]) --> R{route_question<br/>+ condense follow-up}
    R -- direct --> D[direct_answer] --> E([END])
    R -- vectorstore --> RET[retrieve<br/>FAISS + BM25 → RRF]
    RET --> G{grade_documents<br/>batched LLM grader}
    G -- none relevant & retries left --> RW[rewrite_query] --> RET
    G -- relevant / out of retries --> GEN[generate<br/>with inline citations]
    GEN --> H{check_grounding}
    H -- hallucination & retries left --> GEN
    H -- grounded --> E
```

| Agentic behaviour | Where | Why it matters |
|---|---|---|
| **Routing + query condensation** | `route_question` | Skips retrieval for small talk. Rewrites "what about personal devices?" into a standalone question using chat history. |
| **Hybrid retrieval** | `rag/retriever.py` | Dense vectors catch paraphrases. BM25 catches exact tokens like `NI-429` or `SEC-07`. Reciprocal Rank Fusion merges the two rankings without score calibration. |
| **Corrective RAG** | `grade_documents` → `rewrite_query` | Irrelevant evidence triggers a rewritten query instead of a confident wrong answer. |
| **Self-RAG grounding check** | `check_grounding` | Each answer is verified against its context. A hallucination triggers a stricter regeneration. |
| **Abstention** | `generate` | With no relevant evidence the agent says "not found" instead of guessing. |
| **Observability** | `steps` reducer in state | Every node appends to an execution trace, which the UI streams live. |

Design choices:
- **One batched grading call** instead of N per-document calls, which cuts latency and cost.
- **JSON-in-prompt outputs plus a tolerant parser** instead of native tool calling, so the graph also works with open models.
- **Bounded loops** (`MAX_REWRITES`, `MAX_GENERATIONS`) so the agent always terminates.
- **Dependency injection** of the LLM and retriever, so the whole graph is unit-tested offline with a scripted fake LLM.

## How it works

**In short:** A document Q&A assistant that doesn't trust its first attempt. A LangGraph state machine
routes each question, retrieves with hybrid search, *grades* the evidence, rewrites the query if the evidence is
weak, and checks the final answer against the sources before showing it. Every loop is bounded, so it always
finishes, and every LLM call is injectable, so the whole graph is unit-tested offline.

### One question, step by step
1. **`route_question`**: the LLM decides between `direct` (small talk) and `vectorstore`. It also condenses follow-ups
   ("what about personal devices?") into a standalone question using the chat history.
2. **`retrieve`**: `HybridRetriever` runs FAISS (dense, catches paraphrases) and BM25 (sparse, catches exact IDs like
   `NI-429`), then fuses the two rankings with **Reciprocal Rank Fusion**: `score = Σ 1/(k + rank)`.
3. **`grade_documents`**: one *batched* LLM call marks each passage relevant or not.
4. **Branch**: no relevant passages and rewrites left (`MAX_REWRITES = 2`) → **`rewrite_query`** → back to step 2.
5. **`generate`**: answers *only* from the graded passages, with inline citations. With no evidence, it abstains.
6. **`check_grounding`**: a second LLM call checks that every claim is supported. If not, and `MAX_GENERATIONS` allows,
   it regenerates with a stricter instruction.
7. Every node appends to `state["steps"]`, which the Streamlit UI streams as a live trace.

### Module map
| File | Responsibility |
|---|---|
| `rag/graph.py` | `RAGState` (TypedDict), the 7 nodes, conditional edges, loop limits, `build_graph()` |
| `rag/retriever.py` | `HybridRetriever`: FAISS + BM25 + `reciprocal_rank_fusion()` |
| `rag/ingest.py` | Loads .md/.txt/.pdf, chunks with a recursive splitter, local `FastEmbedEmbeddings` (bge-small, ONNX) |
| `rag/prompts.py` | Router, grader, rewriter, generator and grounding prompts. Each returns JSON. |
| `rag/llm.py` | `get_chat_model()`: Groq / OpenAI / Ollama behind one interface |
| `app.py` | Streamlit chat, live node trace, cited sources |
| `tests/test_graph.py` | 8 tests with a scripted fake LLM: routing, rewrite loop, abstention, grounding retry, RRF maths |

### Design Q&A
- **Why LangGraph instead of a simple chain?** The flow has *cycles* (rewrite → retrieve, regenerate) and branches.
  A graph makes those explicit, inspectable and bounded. A chain can't loop.
- **Why hybrid retrieval?** Embeddings miss exact tokens (policy codes, SKUs), and BM25 misses paraphrases. RRF merges the two
  without calibrating their incompatible scores.
- **How do you stop hallucinations?** Three layers: grade the evidence before generating, generate from graded context only
  (or abstain), then verify grounding afterwards.
- **What does a request cost?** The happy path is 4 LLM calls: route, grade (batched), generate and ground. The worst case is bounded by the loop limits.
- **How would you productionise it?** Swap FAISS for a managed vector DB, add a reranker, cache embeddings,
  and track groundedness and abstention rates with the eval harness in project 08.

## Run it

```bash
cd 01-agentic-rag-langgraph
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY (free at console.groq.com) or switch provider
streamlit run app.py
```

Embeddings run locally (`BAAI/bge-small-en-v1.5` via ONNX/fastembed), so you need no embedding API key.
Upload your own PDFs, Markdown or text files from the sidebar.

Try these, in order:
1. *How many days of annual leave can I carry forward?* (retrieval + citations)
2. *What does error NI-429 mean?* (BM25 exact match)
3. *Can I use public wifi when working remotely?* then *And what about personal devices?* (follow-up condensation)
4. *What is the CEO's favourite colour?* (rewrite loop, then abstention)

## Tests

```bash
pytest -q
```
The tests drive every branch of the graph (direct, happy path, rewrite → abstain, hallucination → regenerate,
follow-up condensation) with a scripted `FakeListChatModel`. They need no API key or network.
