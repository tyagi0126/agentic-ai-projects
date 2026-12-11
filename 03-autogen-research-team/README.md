# 03 · Multi-Agent Research Team (AutoGen)

Give it a topic and a team of four **AutoGen** agents plans the research, searches **Wikipedia and arXiv**
through tool calls, writes a cited Markdown report, and iterates with a critic until the report is approved.
You can watch the whole conversation stream live in Streamlit.

![stack](https://img.shields.io/badge/AutoGen-AgentChat%200.7-5c2d91) ![stack](https://img.shields.io/badge/Tools-Wikipedia%20%7C%20arXiv-555) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b) ![stack](https://img.shields.io/badge/LLM-Groq%20%7C%20OpenAI%20%7C%20Ollama-6e40c9)

## Architecture

```mermaid
flowchart LR
    U([Topic]) --> P[🗺️ Planner<br/>sub-questions + queries]
    P --> R[🔎 Researcher<br/>tools: search_wikipedia, search_arxiv]
    R --> W[✍️ Writer<br/>cited Markdown report]
    W --> C{🧐 Critic}
    C -- REVISE --> W
    C -- NEEDS_RESEARCH --> R
    C -- APPROVED --> E([Final report])
```

| Concept | Implementation |
|---|---|
| **Team orchestration** | `SelectorGroupChat` with four `AssistantAgent`s |
| **Hybrid speaker selection** | A deterministic `selector_func` enforces the workflow for known transitions. For ambiguous turns it returns `None`, and the LLM selector decides. This makes behaviour predictable and keeps the graph flexible. |
| **Tool use** | Async Python functions become tools automatically: type hints and docstrings form the JSON schema. `reflect_on_tool_use=True` makes the Researcher turn raw results into cited notes. |
| **Reflection loop** | The Critic returns `APPROVED`, `REVISE` or `NEEDS_RESEARCH`, and the team routes accordingly. |
| **Guardrails** | `TextMentionTermination("APPROVED", sources=["critic"]) \| MaxMessageTermination(n)` bounds cost. Tool errors are returned to the agent as text and never crash the run. |
| **Per-agent models** | `build_team(agent_clients={...})` lets you give, for example, the Critic a cheaper model. Tests use the same hook. |
| **Any OpenAI-compatible LLM** | Groq and Ollama run through `OpenAIChatCompletionClient` with `base_url` plus explicit `model_info` capabilities. |

## How it works

**In short:** Four AutoGen agents act like a small research team. A Planner breaks the topic down, a Researcher
calls Wikipedia and arXiv tools, a Writer drafts a cited report, and a Critic either approves it or sends it back. A
**hybrid speaker selector** keeps the workflow predictable but still lets the LLM decide in ambiguous cases, and
termination is guaranteed.

### One run, step by step
1. **User → Planner**: the topic is split into 3–4 sub-questions with suggested search queries.
2. **Researcher**: calls `search_wikipedia` / `search_arxiv` (async, no API keys) up to `max_tool_iterations = 4` and
   writes bullet notes, each with a source URL.
3. **Writer**: produces a Markdown report from *only* those notes, with numbered citations.
4. **Critic** reviews it:
   - `APPROVED` → stop.
   - `REVISE` → back to the Writer.
   - `NEEDS_RESEARCH` → back to the Researcher for the missing pieces.
5. **`workflow_selector`** handles the known transitions deterministically. For anything else it returns `None`, and
   `SelectorGroupChat` lets the LLM choose the next speaker.
6. **Termination**: `TextMentionTermination("APPROVED", sources=["critic"]) | MaxMessageTermination(24)`.
7. Streamlit streams each message live. `final_report()` extracts the Writer's last report for download.

### Module map
| File | Responsibility |
|---|---|
| `research_team/team.py` | Agent prompts, `workflow_selector`, termination conditions, `build_team()`, `final_report()` |
| `research_team/tools.py` | `search_wikipedia`, `search_arxiv`: async HTTP tools with timeouts and trimmed output |
| `research_team/config.py` | `make_model_client()`: Groq / OpenAI / Ollama via AutoGen's OpenAI-compatible client |
| `app.py` | Streamlit live conversation view and report download |
| `tests/` | 5 tests with AutoGen's `ReplayChatCompletionClient`: selector workflow, revise → approve loop, tool calling, arXiv parsing, tool errors returned not raised |

### Design Q&A
- **Why multi-agent instead of one big prompt?** Separation of concerns. Each agent has a narrow prompt and its own tools,
  so it's easier to debug and to swap models per role (e.g. a cheap model for the Researcher).
- **How do you stop agents chatting forever?** Two termination conditions OR-ed together, plus a deterministic selector
  for the known transitions.
- **Why the hybrid selector?** Pure LLM selection is non-deterministic and sometimes skips the Critic. Pure rules
  can't handle surprises. The hybrid gets the best of both.
- **How do you prevent made-up citations?** The Writer may only cite URLs that appear in the Researcher's notes, and the
  Critic checks for that.

## Run it

```bash
cd 03-autogen-research-team
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY or switch provider
streamlit run app.py
```

Example topics:
- *Agentic RAG vs. classic RAG: techniques and evaluation*
- *Small language models for on-device inference*
- *Knowledge graphs combined with LLMs (GraphRAG)*

The final report can be downloaded as `report.md`.

## Tests

```bash
pytest -q
```
The tests give each agent a scripted `ReplayChatCompletionClient` and cover:
- the selector state machine
- a full revise-then-approve run with exact speaker order
- a real tool-call round trip (`ToolCallRequestEvent` → execution → reflection) with a mocked HTTP layer
- the arXiv Atom parser
- tool error handling

The tests need no network and no API key.
