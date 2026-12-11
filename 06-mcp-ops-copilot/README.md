# 06 · MCP Ops Copilot (Model Context Protocol server + LangGraph agent)

An SRE assistant split into the two halves of the **Model Context Protocol**:

- **`ops_server/`** is an MCP server that exposes production-ops data (service health, metrics,
  deployments, incidents, runbooks) as **tools, resources and prompts**. Any MCP client can use it:
  Claude Desktop, an IDE, or the agent below.
- **`copilot/`** is a LangChain/LangGraph tool-calling agent. It **discovers its tools from the MCP
  server at runtime** and investigates incidents. Its one write action (`create_incident`) pauses for
  **human approval**.

![stack](https://img.shields.io/badge/MCP-server%20%2B%20client-000000) ![stack](https://img.shields.io/badge/LangGraph-HITL%20interrupt-1f6feb) ![stack](https://img.shields.io/badge/transport-stdio%20%7C%20streamable%20HTTP-555) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

## Architecture

```mermaid
flowchart LR
    subgraph Clients
      A[Streamlit Ops Copilot<br/>LangChain create_agent] 
      CD[Claude Desktop / IDE]
    end
    A -- MCP over streamable HTTP or stdio --> S
    CD -- MCP stdio --> S
    subgraph S[ops-copilot MCP server · FastMCP]
      T[Tools<br/>list_services · get_service_metrics · get_recent_deployments<br/>search_incidents · search_runbooks · get_runbook · create_incident ✍️]
      R[Resources<br/>runbook://slug]
      P[Prompts<br/>triage]
    end
    S --> DB[(SQLite ops data)]
    A -. create_incident .-> H{{Human approval<br/>LangGraph interrupt}}
```

The demo data contains a live incident to investigate. `payments-api` has run at about 8% errors and 2 s p95 latency
for the past 3 hours. That began right after deployment **v2.14.0**, which cut `DB_POOL_SIZE` from 50 to 10.
A past incident (INC-1032) and the runbook `db-connection-exhaustion` point to the fix.

## What it shows

| Concept | Where |
|---|---|
| Building an MCP server with all three primitives (tools, resources, prompts) | `ops_server/server.py` |
| Tool **annotations** (`readOnlyHint`, `destructiveHint`) that tell clients what is safe | `@mcp.tool(annotations=…)` |
| Two transports: **stdio** (desktop clients) and **streamable HTTP** (networked services) | `python -m ops_server.server [--http]` |
| Runtime tool discovery and the MCP → LangChain tool bridge | `langchain-mcp-adapters` `MultiServerMCPClient` |
| **Human-in-the-loop** on write tools, with paused state persisted by a checkpointer | `HumanInTheLoopMiddleware` + `InMemorySaver` + `Command(resume=…)` |
| Tool errors (e.g. unknown service) returned to the model, not crashes | `isError` results |

## How it works

**In short:** The **Model Context Protocol** is the "USB-C for AI tools". I built an MCP *server* that
exposes a company's ops data (services, metrics, deployments, incidents, runbooks) as tools, resources and prompts. Any MCP
client can use it: my LangChain agent, or Claude Desktop with no code changes. The agent investigates on its own, but
**write actions need human approval**.

### One investigation, step by step
1. **Connect**: `mcp_connection()` starts the server over **stdio** (as a subprocess) or connects over **streamable HTTP**
   (`MCP_TRANSPORT`). `load_mcp_tools()` turns the server's tool list into LangChain tools: the agent discovers its
   capabilities at runtime.
2. **Ask**: "payments-api is throwing errors, what happened?"
3. **The agent calls tools**: `get_service_metrics` (errors spike) → `get_recent_deployments` (v2.14.0 just shipped) →
   `search_runbooks` and `get_runbook` → `search_incidents` (similar past incidents).
4. **Conclusion**: the deploy cut `DB_POOL_SIZE` from 50 to 10, so it suggests a rollback and cites the runbook.
5. **Write action**: if it wants to `create_incident`, **`HumanInTheLoopMiddleware`** *pauses* the graph. The UI shows an
   approval card. Approve → `Command(resume={"decisions":[{"type":"approve"}]})` creates the ticket. Reject → the agent is told no.
6. State lives in a checkpointer (`InMemorySaver`), so the paused run resumes exactly where it stopped.

### Module map
| File | Responsibility |
|---|---|
| `ops_server/server.py` | `create_server()`: FastMCP with 7 tools (6 read-only, annotated; 1 write), a `runbook://{slug}` resource, and a `triage` prompt; `--http` flag |
| `ops_server/data.py` | Seeded SQLite: services, metrics, deployments, incidents, runbooks (the bad-deploy story) |
| `copilot/agent.py` | `SYSTEM_PROMPT`, `mcp_connection()`, `load_ops_tools()`, `build_copilot()` with HITL middleware |
| `app.py` | Streamlit chat with a tool-call trace and approve/reject card |
| `tests/` | 6 tests using an **in-memory MCP client/server pair**: tool listing, errors, an agent run, approve vs reject |

### Design Q&A
- **MCP vs function calling?** Function calling is *how a model asks* for a tool. MCP is *how tools are packaged and
  discovered* across apps. You write the server once and every MCP client can use it.
- **Tools vs resources vs prompts?** Tools are actions the model calls. Resources are data the client can read (runbooks).
  Prompts are reusable templates the user picks (triage).
- **stdio vs HTTP?** stdio is for local, single-user use (Claude Desktop launches the process). Streamable HTTP is for a shared
  remote server behind auth.
- **How is the write tool made safe?** A tool annotation (`readOnlyHint=False`), plus a HITL interrupt in the agent, plus the
  server validating its inputs. The approval is enforced in code, not left to the prompt.

## Run it

```bash
cd 06-mcp-ops-copilot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # add GROQ_API_KEY (or switch provider)

python -m ops_server.server --http      # terminal 1: MCP server at http://127.0.0.1:8765/mcp
streamlit run app.py                    # terminal 2
```

Ask: *"Is anything degraded right now?"* → *"Why is payments-api failing?"* → *"Open a SEV2 incident with your findings"*.
For the last one, an approval card appears. Nothing is written until you click **Approve**.

To spawn the server as a subprocess instead of over HTTP, set `MCP_TRANSPORT=stdio`.

### Use the same server from Claude Desktop

Add this to `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "ops-copilot": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "ops_server.server"],
      "cwd": "/absolute/path/to/06-mcp-ops-copilot"
    }
  }
}
```
You can inspect the server with the MCP Inspector: `npx @modelcontextprotocol/inspector python -m ops_server.server`.

## Tests

```bash
pytest -q
```
The tests run the **real MCP server in memory** (client ⇄ server over memory streams). They cover:
- tool, resource and prompt discovery, and the tool annotations
- tool error handling
- the seeded incident story
- a full agent run that calls MCP tools through the LangChain bridge
- **HITL approve and reject**: the ticket is written only after approval

A scripted tool-calling fake model drives the agent, so the tests need no API key.
