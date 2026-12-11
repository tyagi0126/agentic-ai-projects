# Agentic AI Lab

[![tests](https://github.com/tyagi0126/agentic-ai-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/tyagi0126/agentic-ai-projects/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-3776ab)
![license](https://img.shields.io/badge/license-MIT-green)

Hi, I'm **Toshi**, an AI/ML developer. This repo is where I build LLM systems end to end: agents that plan and correct
themselves, retrieval over documents and graphs, multi-agent teams, voice, and the evaluation that keeps them honest.

I'm less interested in demos that work once than in the engineering around them. That means bounded loops, guardrails
enforced in code rather than prompts, typed outputs, crash recovery and tests. So each project here is a small, complete
app with a UI, a swappable model provider and an offline test suite that runs in CI.

## Start here

If you only look at four:

| | Project | Why it's worth a look |
|---|---|---|
| 🧭 | [**Autonomous Research Agent**](12-autonomous-research-agent) | Runs for minutes on its own and **rewrites its own plan** from what it finds. It drafts, critiques itself, researches the gaps, takes steering mid-run and resumes after a crash. |
| 📊 | [**Autonomous Data Analyst Team**](13-autonomous-data-analyst) | Agents write and run pandas in a sandbox, then **follow the numbers**: a September revenue dip → one region → one app release breaking payments. |
| 🕸️ | [**GraphRAG on Neo4j**](05-graphrag-neo4j) | Answers multi-hop questions that vector search can't, with guarded Text-to-Cypher that repairs its own queries. |
| 📏 | [**LLM Evaluation Harness**](08-llm-eval-harness) | Golden datasets, retrieval and SQL metrics, LLM-as-judge, and a CI gate that fails the build on regressions. |

## Everything, by theme

**Retrieval & knowledge**
- [01 · Self-correcting RAG](01-agentic-rag-langgraph) (LangGraph): routes questions, grades its own evidence, rewrites the query, and checks the answer for hallucination before replying.
- [04 · Document intelligence API](04-llamaindex-doc-intelligence) (LlamaIndex): cited Q&A, summaries and multi-document comparison behind FastAPI.
- [05 · GraphRAG on Neo4j](05-graphrag-neo4j) (LangGraph + Neo4j): an LLM-built knowledge graph, hybrid vector + Cypher retrieval, and read-only transactions.

**Agents that use tools**
- [02 · NL2SQL agent](02-nl2sql-agent) (LangGraph): plain English to SQL, with an AST-level guard, read-only execution and a self-repair loop.
- [06 · MCP Ops Copilot](06-mcp-ops-copilot) (MCP + LangChain): my own MCP server for ops data, with human approval for anything that writes.
- [09 · Churn intelligence](09-xgboost-shap-agent) (XGBoost + SHAP): a churn model you can talk to, where every number comes from the model and not the LLM.

**Multi-agent teams**
- [03 · Research team](03-autogen-research-team) (AutoGen): planner, researcher, writer and critic.
- [07 · Job-application crew](07-crewai-job-application-crew) (CrewAI): tailors a resume to a job with guardrails that block invented skills.

**Long-running autonomy**
- [12 · Autonomous research agent](12-autonomous-research-agent) (LangGraph + SQLite checkpoints)
- [13 · Autonomous data analyst team](13-autonomous-data-analyst) (Pydantic AI + subprocess sandbox)

**Documents, voice & evaluation**
- [10 · Invoice extraction](10-invoice-extraction): routes between the text layer and vision, checks the arithmetic, re-reads the document when it doesn't add up, and sends doubtful cases to a review queue.
- [11 · Real-time voice agent](11-voice-agent-pipecat) (Pipecat): speech-to-speech table bookings over WebRTC, with business rules enforced in tools.
- [08 · Evaluation harness](08-llm-eval-harness): regression testing for 01 and 02.

## How I build

- **Agents must always terminate.** Every loop has a budget (steps, depth, retries, time) that the code enforces whatever the model asks for.
- **Guardrails go in code, not prompts.** SQL and Cypher are parsed and checked before they run. Generated Python runs in an AST-guarded subprocess. Write actions need human approval. Citations and numbers must trace back to a real tool output.
- **Outputs are typed.** Pydantic schemas at every LLM boundary, with one repair attempt and then a safe default.
- **Everything is testable offline.** Models are injected, so each project has scripted fake LLMs. That's 177 tests, which run in CI with no API keys, plus a job against a real Neo4j.
- **No vendor lock-in.** One environment variable switches between Groq, OpenAI and a local Ollama model.

## Notes from building

A few things that didn't work the first time:

- **Models hallucinate sources, so I stopped trusting them to cite.** In the research agent, a finding survives only if its
  URL came back from an actual search. In the analyst team, a figure the model quotes must appear in the code's output,
  or it gets flagged.
- **Seasonality can hide the signal.** My first synthetic dataset for project 13 had a post-holiday January drop larger
  than the payment-bug dip I'd planted. Comparing *average daily* revenue instead of monthly totals, and flattening the
  seasonality, fixed it.
- **PDF tables come out scrambled.** Plain `pypdf` extraction split invoice cells onto separate lines. Layout-mode
  extraction keeps rows intact, so the arithmetic checks in project 10 can work.
- **Model churn is real.** Groq retired the Llama 3.x and Llama 4 vision models during 2026, so everything now defaults
  to `openai/gpt-oss-120b` (text) and `qwen/qwen3.8-27b` (vision). Being able to swap the provider paid off.
- **CI surprises.** NLTK 3.10 refuses data from world-writable directories, which is exactly where the GitHub runner's
  toolcache puts LlamaIndex's bundled cache. CI now downloads the corpora to a private directory.

## Run a project

Each folder has its own README and `requirements.txt`:

```bash
git clone https://github.com/tyagi0126/agentic-ai-projects.git
cd agentic-ai-projects/12-autonomous-research-agent   # or any project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add a GROQ_API_KEY (free at console.groq.com)
streamlit run app.py
pytest -q                     # offline tests, no key needed
```

12 and 13 also have a **demo mode** (`LLM_PROVIDER=demo`) that runs offline with no key.

| Variable | Values | Default |
|---|---|---|
| `LLM_PROVIDER` | `groq` \| `openai` \| `ollama` | `groq` |
| `LLM_MODEL` | any model the provider serves | groq: `openai/gpt-oss-120b`, openai: `gpt-4.1-mini`, ollama: `llama3.1` |
| `GROQ_API_KEY` / `OPENAI_API_KEY` | your key | n/a |

Embeddings run locally on CPU (`BAAI/bge-small-en-v1.5` via fastembed), so retrieval costs nothing. Project-specific
settings are in each folder's `.env.example`.

## What's next

- Benchmarks from real-model runs (quality, latency, cost per run) in each README
- Tracing and cost dashboards (Langfuse)
- Hosted demos of 12 and 13

## Contact

**Toshi Tyagi** · [Portfolio](https://ai-portfolio.toshi-tyagi-ai.workers.dev/) · [LinkedIn](https://www.linkedin.com/in/toshityagiai)
