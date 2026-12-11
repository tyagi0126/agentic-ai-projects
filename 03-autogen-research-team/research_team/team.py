"""A four-agent research team on AutoGen AgentChat (v0.4+ API).

    user ─▶ Planner ─▶ Researcher (tools: Wikipedia, arXiv) ─▶ Writer ─▶ Critic ─┬─ APPROVED ─▶ done
                           ▲                                    ▲                │
                           └──────── NEEDS_RESEARCH ────────────┴── REVISE ──────┘

Speaker selection is hybrid. A deterministic ``selector_func`` enforces the
workflow for known transitions. For anything else it returns ``None``, and
SelectorGroupChat falls back to LLM-based speaker selection.
"""

from __future__ import annotations

from collections.abc import Sequence

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TerminationCondition
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core.models import ChatCompletionClient

from research_team.tools import search_arxiv, search_wikipedia

PLANNER_PROMPT = """You are the Planner of a research team. Break the user's research topic into 3-4
focused sub-questions and suggest the search queries the Researcher should run (Wikipedia for
background, arXiv for recent research). Be concise. Do not answer the questions yourself."""

RESEARCHER_PROMPT = """You are the Researcher. Use your tools to gather evidence for the Planner's
sub-questions. Run several targeted searches. Then write compact research notes: bullet-point
facts, each followed by its source URL. Never invent sources. If asked for more research,
search only for what is missing."""

WRITER_PROMPT = """You are the Writer. Using ONLY the Researcher's notes, write a well-structured
Markdown report:
# <Title>
## Executive summary (3-4 bullets)
## Key findings (sections with inline citations like [1])
## Open questions & limitations
## References (numbered list of the URLs you cited)
If the Critic asks for revisions, rewrite the full report with the changes applied."""

CRITIC_PROMPT = """You are the Critic, a strict reviewer. Check the Writer's latest report for:
unsupported claims, missing citations, factual inconsistencies with the notes, structure and clarity.
- If it is publication-ready, reply with a one-line justification followed by the word APPROVED.
- If the report needs edits, give a numbered list of specific fixes and end with REVISE.
- If facts are missing and need new searches, list them and end with NEEDS_RESEARCH.
Approve after at most two revision rounds unless there are factual errors."""

AGENT_NAMES = ("planner", "researcher", "writer", "critic")


def _last_chat_message(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> BaseChatMessage | None:
    for msg in reversed(messages):
        if isinstance(msg, BaseChatMessage):
            return msg
    return None


def workflow_selector(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> str | None:
    """Deterministic routing for known transitions; None → let the LLM choose."""
    last = _last_chat_message(messages)
    if last is None or last.source == "user":
        return "planner"
    text = last.to_text()
    transitions = {"planner": "researcher", "researcher": "writer", "writer": "critic"}
    if last.source in transitions:
        return transitions[last.source]
    if last.source == "critic":
        if "NEEDS_RESEARCH" in text:
            return "researcher"
        if "REVISE" in text:
            return "writer"
    return None


def build_team(
    model_client: ChatCompletionClient,
    *,
    agent_clients: dict[str, ChatCompletionClient] | None = None,
    use_tools: bool = True,
    max_messages: int = 24,
) -> SelectorGroupChat:
    """``agent_clients`` can override the client per agent (e.g. a cheaper model for the
    Critic, or scripted clients in tests)."""
    clients = {name: (agent_clients or {}).get(name, model_client) for name in AGENT_NAMES}

    planner = AssistantAgent("planner", clients["planner"], system_message=PLANNER_PROMPT,
                             description="Breaks the topic into sub-questions and search queries.")
    researcher = AssistantAgent(
        "researcher",
        clients["researcher"],
        system_message=RESEARCHER_PROMPT,
        description="Searches Wikipedia and arXiv and writes cited research notes.",
        tools=[search_wikipedia, search_arxiv] if use_tools else [],
        reflect_on_tool_use=True,  # summarise tool output into notes instead of dumping raw results
        max_tool_iterations=4,
    )
    writer = AssistantAgent("writer", clients["writer"], system_message=WRITER_PROMPT,
                            description="Writes and revises the Markdown report.")
    critic = AssistantAgent("critic", clients["critic"], system_message=CRITIC_PROMPT,
                            description="Reviews the report and approves it or requests changes.")

    termination: TerminationCondition = TextMentionTermination("APPROVED", sources=["critic"]) | MaxMessageTermination(max_messages)
    return SelectorGroupChat(
        [planner, researcher, writer, critic],
        model_client=model_client,
        selector_func=workflow_selector,
        termination_condition=termination,
        allow_repeated_speaker=True,
    )


def final_report(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> str:
    """The Writer's latest report is the deliverable."""
    for msg in reversed(messages):
        if isinstance(msg, BaseChatMessage) and msg.source == "writer":
            return msg.to_text()
    return ""
