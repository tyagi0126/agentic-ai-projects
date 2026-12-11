"""Self-correcting Agentic RAG built as a LangGraph state machine.

    route ──direct──────────────────────────────▶ direct_answer ─▶ END
      │
      └─vectorstore─▶ retrieve ─▶ grade ─(none relevant & retries left)─▶ rewrite ─┐
                         ▲                 │                                       │
                         └─────────────────┼───────────────────────────────────────┘
                                           ▼
                                       generate ─▶ check_grounding ─(hallucination & retries left)─▶ generate
                                                          │
                                                          └─grounded─▶ END

The graph decides its own path: whether to retrieve, whether the evidence is
good enough, when to reformulate the query, and whether its answer is grounded.
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from rag import prompts

MAX_REWRITES = 2
MAX_GENERATIONS = 2


class Retriever(Protocol):
    def invoke(self, query: str) -> list[Document]: ...


class RAGState(TypedDict, total=False):
    question: str  # raw user input
    chat_history: list[tuple[str, str]]  # (role, content)
    standalone_question: str
    search_query: str
    route: Literal["vectorstore", "direct"]
    documents: list[Document]
    answer: str
    grounded: bool
    rewrites: int
    generations: int
    steps: Annotated[list[str], operator.add]  # execution trace, appended by every node


# --------------------------------------------------------------------------- helpers
def parse_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a model reply (tolerates prose / code fences)."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def format_passages(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        page = f", p.{d.metadata['page']}" if "page" in d.metadata else ""
        parts.append(f"[{i}] (source: {src}{page})\n{d.page_content}")
    return "\n\n".join(parts)


def format_history(history: list[tuple[str, str]], max_turns: int = 6) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{role}: {content}" for role, content in history[-max_turns:])


# --------------------------------------------------------------------------- graph
def build_graph(llm: BaseChatModel, retriever: Retriever, topics: str = "HR policies, IT security, product docs"):
    def ask(prompt: str) -> str:
        return str(llm.invoke(prompt).content).strip()

    def route_question(state: RAGState) -> RAGState:
        reply = parse_json(
            ask(prompts.ROUTER.format(topics=topics, history=format_history(state.get("chat_history", [])), question=state["question"]))
        )
        route = reply.get("route", "vectorstore")
        route = route if route in ("vectorstore", "direct") else "vectorstore"  # fail safe: retrieve
        standalone = reply.get("standalone_question") or state["question"]
        return {
            "route": route,
            "standalone_question": standalone,
            "search_query": standalone,
            "rewrites": 0,
            "generations": 0,
            "steps": [f"route → {route} (standalone: {standalone!r})"],
        }

    def direct_answer(state: RAGState) -> RAGState:
        return {"answer": ask(prompts.DIRECT.format(question=state["question"])), "documents": [], "grounded": True, "steps": ["direct_answer"]}

    def retrieve(state: RAGState) -> RAGState:
        docs = retriever.invoke(state["search_query"])
        return {"documents": docs, "steps": [f"retrieve {len(docs)} chunks for {state['search_query']!r}"]}

    def grade_documents(state: RAGState) -> RAGState:
        docs = state["documents"]
        if not docs:
            return {"documents": [], "steps": ["grade → 0 relevant"]}
        # One batched LLM call grades every passage (vs. N calls): lower latency & cost.
        reply = parse_json(ask(prompts.GRADER.format(question=state["standalone_question"], passages=format_passages(docs))))
        keep = {int(i) for i in reply.get("relevant", []) if str(i).isdigit()}
        relevant = [d for i, d in enumerate(docs, 1) if i in keep]
        return {"documents": relevant, "steps": [f"grade → {len(relevant)}/{len(docs)} relevant"]}

    def rewrite_query(state: RAGState) -> RAGState:
        new_query = ask(prompts.REWRITER.format(question=state["standalone_question"], query=state["search_query"])).strip('"')
        return {"search_query": new_query, "rewrites": state["rewrites"] + 1, "steps": [f"rewrite → {new_query!r}"]}

    def generate(state: RAGState) -> RAGState:
        docs = state["documents"]
        if not docs:
            return {
                "answer": "I could not find information about that in the knowledge base.",
                "generations": state["generations"] + 1,
                "steps": ["generate → no evidence, abstain"],
            }
        extra = prompts.STRICT_RETRY if state["generations"] > 0 else ""
        answer = ask(prompts.GENERATOR.format(extra=extra, question=state["standalone_question"], context=format_passages(docs)))
        return {"answer": answer, "generations": state["generations"] + 1, "steps": [f"generate (attempt {state['generations'] + 1})"]}

    def check_grounding(state: RAGState) -> RAGState:
        if not state["documents"]:
            return {"grounded": True, "steps": ["grounding → n/a (abstained)"]}
        reply = parse_json(ask(prompts.GROUNDING.format(context=format_passages(state["documents"]), answer=state["answer"])))
        grounded = str(reply.get("grounded", "yes")).lower() == "yes"
        return {"grounded": grounded, "steps": [f"grounding → {'grounded' if grounded else 'HALLUCINATION detected'}"]}

    # ---- conditional edges
    def after_route(state: RAGState) -> str:
        return "direct_answer" if state["route"] == "direct" else "retrieve"

    def after_grade(state: RAGState) -> str:
        if state["documents"] or state["rewrites"] >= MAX_REWRITES:
            return "generate"
        return "rewrite_query"

    def after_grounding(state: RAGState) -> str:
        if state["grounded"] or state["generations"] >= MAX_GENERATIONS:
            return END
        return "generate"

    g = StateGraph(RAGState)
    g.add_node("route_question", route_question)
    g.add_node("direct_answer", direct_answer)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("generate", generate)
    g.add_node("check_grounding", check_grounding)

    g.add_edge(START, "route_question")
    g.add_conditional_edges("route_question", after_route, ["direct_answer", "retrieve"])
    g.add_edge("direct_answer", END)
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", after_grade, ["generate", "rewrite_query"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", "check_grounding")
    g.add_conditional_edges("check_grounding", after_grounding, ["generate", END])
    return g.compile()
