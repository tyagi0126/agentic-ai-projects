# 04 · Document Intelligence API (LlamaIndex + FastAPI + Streamlit)

Upload contracts, reports or notes (PDF, Markdown or text) and interrogate them through four
**LlamaIndex** query strategies behind a REST API: cited Q&A, whole-document summaries, an LLM router
that picks between them, and **multi-document comparison** through sub-question decomposition.

![stack](https://img.shields.io/badge/LlamaIndex-0.14-7b3fe4) ![stack](https://img.shields.io/badge/FastAPI-REST-009688) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b) ![stack](https://img.shields.io/badge/Embeddings-local%20bge--small-orange)

## Architecture

```mermaid
flowchart TB
    subgraph Ingestion
      UP[Upload PDF/MD/TXT] --> RD[SimpleDirectoryReader] --> SP[SentenceSplitter] --> EM[bge-small embeddings<br/>fastembed, local] --> IX[(VectorStoreIndex<br/>persisted to ./storage)]
    end
    subgraph Query modes
      Q([Question]) --> M{mode}
      M -- qa --> CQ[CitationQueryEngine<br/>top-k + inline citations]
      M -- summary --> SU[SummaryIndex<br/>tree_summarize]
      M -- auto --> RT{RouterQueryEngine<br/>LLMSingleSelector} --> CQ & SU
      M -- compare --> SQ[SubQuestionQueryEngine] --> T1[doc A tool] & T2[doc B tool] --> SY[synthesise]
    end
    IX -.-> CQ & SU & T1 & T2
```

| Mode | LlamaIndex component | Best for |
|---|---|---|
| `qa` | `CitationQueryEngine` with metadata filters | "What is Acme's backup retention?" Precise answers with `[n]` citations. |
| `summary` | `SummaryIndex` + `tree_summarize` | "Summarize the agreement." Uses every chunk, not just the top-k. |
| `auto` | `RouterQueryEngine` + `LLMSingleSelector` | Users who don't know which mode they need. The LLM picks per question. |
| `compare` | `SubQuestionQueryEngine` + one `QueryEngineTool` per document | "Compare uptime, credits and exit terms of Acme vs Zenith." Splits into per-document sub-questions, then synthesises. |

Engineering details:
- **Idempotent ingestion**: re-uploading a file replaces its chunks instead of duplicating them. Each file is tracked as a ref-doc and deleted with `delete_ref_doc`.
- **Document scoping**: an optional `file_names` filter becomes a `MetadataFilters(IN)` on the retriever.
- **Persistence**: the index survives restarts (`StorageContext.persist`, then `load_index_from_storage`).
- **Provider-agnostic**: the prompt-based `LLMQuestionGenerator` and `LLMSingleSelector` work with open models, not just OpenAI function calling.
- **Local embeddings**: a small custom `BaseEmbedding` wraps `fastembed` (ONNX, CPU). The official integration pins an outdated release.
- **Upload hardening**: an extension allow-list, a 20 MB size limit, and path stripping on file names.

## How it works

**In short:** Upload PDFs or Markdown files and ask questions in four modes: cited Q&A, whole-document summaries,
an automatic mode where an LLM router picks the right engine, and *compare*, which breaks a cross-document question into
per-document sub-questions. It's built on LlamaIndex with local embeddings and a persisted index.

### One request, step by step
1. **Upload** (`POST /documents`): files are validated (type and size), parsed by `SimpleDirectoryReader`, split by `SentenceSplitter`
   (256 tokens, 32 overlap), embedded locally and **persisted** to `storage/`.
2. **Query** (`POST /query` with `mode`):
   - `qa` → **CitationQueryEngine**: top-k retrieval (optionally filtered to some files with `MetadataFilters`), then an
     answer with `[n]` citations that map back to source chunks.
   - `summary` → **SummaryIndex + tree_summarize** over *every* chunk of the selected files. Retrieval would miss content, so a summary must read everything.
   - `auto` → **RouterQueryEngine** with `LLMSingleSelector`: the LLM reads the two tool descriptions and picks one.
   - `compare` → **SubQuestionQueryEngine**: one `QueryEngineTool` per document. The LLM generates sub-questions
     ("What does A say about X?", "What does B say about X?"), answers each, and then synthesises.
3. The response carries the answer, the mode used, and source snippets with file names and scores.

### Module map
| File | Responsibility |
|---|---|
| `docintel/engine.py` | `DocumentIntelligence`: ingest/delete/persist, and builders for the 4 query engines |
| `docintel/models.py` | `FastEmbedEmbedding` (custom LlamaIndex embedding over fastembed) and `make_llm()` |
| `api.py` | FastAPI: `/documents` (list, upload, delete), `/query`, `/health` |
| `ui.py` | Streamlit client: upload, mode picker, answer and sources |
| `tests/` | 9 tests with LlamaIndex `MockEmbedding` and a scripted LLM: ingest/re-ingest/persist/delete, cited QA with file filter, router choice, per-document sub-questions, API flow |

### Design Q&A
- **Why do summaries use a different index?** Top-k retrieval returns a few chunks. "Summarise this contract" needs all of
  them. `tree_summarize` reduces hierarchically, so it fits the context window.
- **What does the router actually do?** It sends one LLM call with the tool descriptions and gets back a choice. That's cheap, and the
  descriptions are effectively the routing prompt.
- **Why `SubQuestionQueryEngine` for comparison?** A single retrieval over mixed documents favours whichever one
  embeds closer. Per-document sub-questions give each document a fair hearing.
- **Why pass the question generator explicitly?** Otherwise LlamaIndex defaults to an OpenAI-specific one, which breaks with
  Groq. It's a real gotcha found while building this.

## Run it

```bash
cd 04-llamaindex-doc-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add GROQ_API_KEY or switch provider
uvicorn api:app --reload          # http://localhost:8000/docs (two sample SLAs are auto-indexed)
streamlit run ui.py               # in a 2nd terminal → http://localhost:8501
```

### API
| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Multipart upload (`files`), which ingests and indexes them |
| `GET` | `/documents` | `{file_name: chunk_count}` |
| `DELETE` | `/documents/{file_name}` | Remove a document from the index |
| `POST` | `/query` | `{question, mode: auto\|qa\|summary\|compare, top_k, file_names?}` → `{answer, mode, sources[], sub_questions[]}` |

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"Compare service credits of Acme and Zenith","mode":"compare"}' | jq
```

## Tests
```bash
pytest -q
```
9 offline tests use a scripted `CustomLLM` and `MockEmbedding`. They cover:
- ingestion, re-ingestion idempotency, persistence and reload, and deletion
- citation filtering by file
- router decisions in both directions
- sub-question generation per document
- the full upload → query → delete API flow, including rejection of a bad file type

### Troubleshooting
`LookupError: Resource 'stopwords' not found … Refused, writable by other accounts`: NLTK ≥ 3.10 won't load data from a
world-writable directory, and some shared Python installs (CI runners, for example) make LlamaIndex's bundled NLTK cache world-writable. Fix:
```bash
python -m nltk.downloader -d ~/nltk_data stopwords punkt_tab
```
