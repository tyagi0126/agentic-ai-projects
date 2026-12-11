"""The autonomous research loop as a LangGraph state machine.

    START → plan → select_task ─(task)→ research → reflect ─(continue)→ select_task …
                       │                              │
                   (no task / budget)          (ready to draft / wrap up)
                       ▼                              ▼
                     draft ◀──────────────────────────┘
                       ▼
                    critique ─(gaps & budget left)→ select_task …
                       │
                    (publish / out of budget)
                       ▼
                    finalize → END

What makes it *dynamic*: the plan is data in the state, and it is rewritten mid-run by the outputs of earlier steps.
* **Findings → reflector**: a surprising finding or a lead adds a follow-up task (with lineage to its parent), and
  already-answered tasks get dropped or reprioritized.
* **Draft → critic**: the intermediate report is critiqued, and its gaps become new research tasks.
* **Human → inbox**: steering messages sent while the run is going are read at the next reflection.
Every loop is bounded by a ``Budget`` (research steps, total tasks, follow-up depth, revisions, wall clock), and the
code enforces those limits whatever the LLM asks for.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Optional, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from research_agent import prompts
from research_agent.models import (Budget, CritiqueOut, ExtractOut, Finding, PlanOut, QueriesOut, ResearchState,
                                   ReflectOut, SearchQuery, Task)
from research_agent.store import RunStore
from research_agent.tools import Source

M = TypeVar("M", bound=BaseModel)
STOPWORDS = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "what", "how", "which", "does",
             "do", "with", "by", "its", "their", "about", "from", "as", "be", "that", "this", "vs"}


# ---------------------------------------------------------------------------- helpers
def parse_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def is_duplicate(question: str, existing: list[str], threshold: float = 0.6) -> bool:
    a = _tokens(question)
    for other in existing:
        b = _tokens(other)
        if a and b and len(a & b) / len(a | b) >= threshold:
            return True
    return False


def _content(msg: AIMessage) -> str:
    c = msg.content
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c if isinstance(p, dict))


def ev(node: str, kind: str, msg: str) -> dict[str, Any]:
    return {"t": time.time(), "node": node, "kind": kind, "msg": msg}


def _plan_table(plan: list[Task]) -> str:
    return "\n".join(f"- {t['id']} [{t['status']}] p{t['priority']} ({t['origin']}): {t['question']}"
                     + (f"\n    answer so far: {t['summary']}" if t["summary"] else "") for t in plan)


# ---------------------------------------------------------------------------- graph
def build_graph(llm: BaseChatModel, tools: Any, store: Optional[RunStore] = None, checkpointer: Any = None,
                clock: Callable[[], float] = time.time):

    def ask_json(system: str, user: str, schema: type[M]) -> tuple[Optional[M], int, str]:
        """One call plus one repair attempt. Returns (parsed or None, calls used, error)."""
        messages = [SystemMessage(system), HumanMessage(user)]
        err = ""
        for attempt in (1, 2):
            raw = _content(llm.invoke(messages))
            try:
                return schema.model_validate(parse_json(raw)), attempt, ""
            except (ValueError, ValidationError) as e:
                err = str(e)[:400]
                messages += [AIMessage(raw), HumanMessage(f"Invalid output: {err}\nReply with corrected JSON only.")]
        return None, 2, err

    def budget(state: ResearchState) -> Budget:
        return Budget(**state["budget"])

    def exhausted(state: ResearchState) -> Optional[str]:
        b = budget(state)
        if state.get("research_steps", 0) >= b.max_research_steps:
            return f"research budget used ({b.max_research_steps} steps)"
        if clock() - state["started_at"] > b.time_limit_s:
            return f"time limit reached ({b.time_limit_s / 60:.0f} min)"
        return None

    def add_task(plan: list[Task], question: str, rationale: str, priority: int, origin: str, depth: int,
                 b: Budget, node: str) -> tuple[Optional[Task], dict[str, Any]]:
        if len(plan) >= b.max_tasks:
            return None, ev(node, "rejected", f"Not adding '{question}': task limit ({b.max_tasks}) reached")
        if depth > b.max_depth:
            return None, ev(node, "rejected", f"Not adding '{question}': follow-up depth {depth} > {b.max_depth}")
        if is_duplicate(question, [t["question"] for t in plan]):
            return None, ev(node, "rejected", f"Not adding '{question}': duplicates an existing task")
        task: Task = {"id": f"t{len(plan) + 1}", "question": question, "rationale": rationale, "priority": priority,
                      "status": "todo", "origin": origin, "depth": depth, "summary": ""}
        plan.append(task)
        return task, ev(node, "task_added", f"{task['id']} ({origin}, p{priority}): {question}  ← {rationale}")

    # ------------------------------------------------------------------ nodes
    def plan(state: ResearchState) -> dict[str, Any]:
        steering = state.get("steering") or []
        user = f"Research goal: {state['goal']}" + (f"\nHuman guidance: {' | '.join(steering)}" if steering else "")
        out, n, err = ask_json(prompts.PLANNER, user, PlanOut)
        events = [ev("plan", "start", f"Goal: {state['goal']}")]
        if out is None:
            out = PlanOut(tasks=[{"question": state["goal"], "rationale": "planner output was invalid", "priority": 5}])
            events.append(ev("plan", "warning", f"Planner output invalid ({err}); researching the goal directly"))
        tasks: list[Task] = [{"id": f"t{i + 1}", "question": t.question, "rationale": t.rationale, "priority": t.priority,
                              "status": "todo", "origin": "initial", "depth": 0, "summary": ""}
                             for i, t in enumerate(out.tasks[:5])]
        events.append(ev("plan", "plan", f"Initial plan with {len(tasks)} tasks: " + "; ".join(t["question"] for t in tasks)))
        return {"plan": tasks, "events": events, "llm_calls": state.get("llm_calls", 0) + n, "research_steps": 0,
                "tasks_done_since_draft": 0, "draft": "", "draft_version": 0, "revisions": 0, "sources": {},
                "wrap_up": False, "wrap_up_reason": "", "ready_to_draft": False, "status": "running",
                "started_at": state.get("started_at") or clock()}

    def select_task(state: ResearchState) -> dict[str, Any]:
        plan_ = [dict(t) for t in state["plan"]]
        reason = state.get("wrap_up_reason") if state.get("wrap_up") else exhausted(state)
        todo = [t for t in plan_ if t["status"] == "todo"]
        if reason or not todo:
            msg = reason or "no open tasks left"
            return {"current_task_id": None, "wrap_up": bool(reason) or state.get("wrap_up", False),
                    "wrap_up_reason": reason or state.get("wrap_up_reason", ""),
                    "events": [ev("select_task", "wrap_up" if reason else "info", f"Moving to drafting: {msg}")]}
        task = max(todo, key=lambda t: (t["priority"], -t["depth"], -int(t["id"][1:])))
        task["status"] = "doing"
        return {"plan": plan_, "current_task_id": task["id"],
                "events": [ev("select_task", "select", f"Researching {task['id']} (p{task['priority']}): {task['question']}")]}

    def research(state: ResearchState) -> dict[str, Any]:
        plan_ = [dict(t) for t in state["plan"]]
        task = next(t for t in plan_ if t["id"] == state["current_task_id"])
        events, calls = [], 0
        known = "\n".join(f"- {t['id']}: {t['summary']}" for t in plan_ if t["summary"])[:1500]

        q, n, _ = ask_json(prompts.QUERY_WRITER, f"Goal: {state['goal']}\nTask: {task['question']}\nAlready known:\n{known or '-'}", QueriesOut)
        calls += n
        queries = q.queries[:3] if q else [SearchQuery(source="web", query=task["question"])]

        results: dict[str, Source] = {}
        for sq in queries:
            try:
                found = tools.search(sq.source, sq.query)
                for s in found:
                    results.setdefault(s.url, s)
                events.append(ev("research", "tool", f"{sq.source} search '{sq.query}' → {len(found)} results"))
            except Exception as e:  # a failing tool must not end a long run
                events.append(ev("research", "tool_error", f"{sq.source} search '{sq.query}' failed: {str(e)[:160]}"))

        new_findings: list[Finding] = []
        sources = dict(state.get("sources") or {})
        if not results:
            task["summary"] = "No sources found."
            events.append(ev("research", "warning", f"{task['id']}: no sources found"))
        else:
            blocks, budget_chars = [], 9000
            for i, s in enumerate(results.values(), 1):
                body = (s.content or s.snippet)[:2500]
                blocks.append(f"[{i}] {s.title}\nURL: {s.url}\n{body}")
                if sum(map(len, blocks)) > budget_chars:
                    break
            previous = "\n".join(f"- {f['claim']}" for f in state.get("findings", [])[-15:])
            x, n, err = ask_json(prompts.EXTRACTOR, f"Goal: {state['goal']}\nTask: {task['question']}\n"
                                 f"Earlier findings (for spotting contradictions):\n{previous or '-'}\n\nSearch results:\n"
                                 + "\n\n".join(blocks), ExtractOut)
            calls += n
            x = x or ExtractOut(summary=f"(extraction failed: {err})")
            kept = [f for f in x.findings if f.source_url in results]
            if len(kept) < len(x.findings):
                events.append(ev("research", "guard", f"Discarded {len(x.findings) - len(kept)} finding(s) citing URLs "
                                                      "that were not in the search results"))
            for f in kept:
                if f.source_url not in sources:
                    s = results[f.source_url]
                    sources[f.source_url] = {"n": len(sources) + 1, "title": s.title, "url": s.url, "kind": s.kind}
                new_findings.append({"task_id": task["id"], "claim": f.claim, "source_url": f.source_url,
                                     "confidence": f.confidence, "surprising": f.surprising})
            task["summary"] = x.summary[:600]
            surprising = [f for f in new_findings if f["surprising"]]
            events.append(ev("research", "findings", f"{task['id']}: {len(new_findings)} findings"
                             + (f", {len(surprising)} surprising: " + " | ".join(f["claim"] for f in surprising) if surprising else "")))
            if x.leads:
                events.append(ev("research", "leads", f"{task['id']} leads: " + " | ".join(x.leads[:4])))
            task["leads"] = x.leads[:4]  # read by the reflector, then cleared
        task["status"] = "done"
        return {"plan": plan_, "findings": new_findings, "sources": sources, "events": events,
                "research_steps": state.get("research_steps", 0) + 1,
                "tasks_done_since_draft": state.get("tasks_done_since_draft", 0) + 1,
                "llm_calls": state.get("llm_calls", 0) + calls}

    def reflect(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        run_id = (config.get("configurable") or {}).get("thread_id", "")
        inbox = store.receive(run_id) if store and run_id else []
        new_steering = [m["text"] for m in inbox if m["kind"] == "steer"]
        events = [ev("reflect", "human", f"Steering received: {s}") for s in new_steering]
        if any(m["kind"] == "stop" for m in inbox):
            events.append(ev("reflect", "wrap_up", "Human asked to wrap up"))
            return {"wrap_up": True, "wrap_up_reason": "human asked to wrap up", "steering": new_steering, "events": events}
        reason = exhausted(state)
        if reason:  # no point paying for a reflection we can't act on
            events.append(ev("reflect", "wrap_up", f"Budget: {reason}"))
            return {"wrap_up": True, "wrap_up_reason": reason, "steering": new_steering, "events": events}

        b = budget(state)
        plan_ = [dict(t) for t in state["plan"]]
        last = plan_[[t["id"] for t in plan_].index(state["current_task_id"])] if state.get("current_task_id") else None
        latest = [f for f in state.get("findings", []) if last and f["task_id"] == last["id"]]
        steering = (state.get("steering") or []) + new_steering
        user = (f"Goal: {state['goal']}\n\nPlan:\n{_plan_table(plan_)}\n\n"
                f"Latest task: {last['id'] if last else '-'}\nLatest findings:\n"
                + ("\n".join(f"- {'SURPRISING: ' if f['surprising'] else ''}{f['claim']} ({f['confidence']})" for f in latest) or "- none")
                + f"\nLeads noticed: {', '.join(last.get('leads', [])) if last else '-'}\n"
                f"Total findings so far: {len(state.get('findings', []))}\n"
                f"Human steering: {' | '.join(steering) if steering else 'none'}"
                + (f"  (NEW: {' | '.join(new_steering)})" if new_steering else "") + "\n"
                f"Budget left: {b.max_research_steps - state['research_steps']} research steps, "
                f"{b.max_tasks - len(plan_)} task slots; follow-ups deeper than depth {b.max_depth} are refused.")
        out, n, err = ask_json(prompts.REFLECTOR, user, ReflectOut)
        if last:
            last.pop("leads", None)
        if out is None:
            events.append(ev("reflect", "warning", f"Reflection invalid ({err}); keeping the plan"))
            return {"plan": plan_, "steering": new_steering, "events": events, "llm_calls": state["llm_calls"] + n}
        if out.reasoning:
            events.append(ev("reflect", "reasoning", out.reasoning[:400]))

        by_id = {t["id"]: t for t in plan_}
        for d in out.drop:
            t = by_id.get(d.id)
            if t and t["status"] == "todo":
                t["status"] = "dropped"
                t["summary"] = f"Dropped: {d.reason}"
                events.append(ev("reflect", "task_dropped", f"Dropped {d.id}: {d.reason}"))
        for r in out.reprioritize:
            t = by_id.get(r.id)
            if t and t["status"] == "todo" and t["priority"] != r.priority:
                events.append(ev("reflect", "reprioritized", f"{r.id}: p{t['priority']} → p{r.priority}"))
                t["priority"] = r.priority
        for nt in out.new_tasks:
            if new_steering and not nt.parent_id:  # a human's request starts a fresh branch, not a deeper follow-up
                parent, origin = None, "human"
            else:
                parent = by_id.get(nt.parent_id or "") or last
                origin = f"followup:{parent['id']}" if parent else "reflection"
            _, e = add_task(plan_, nt.question, nt.rationale, nt.priority, origin, (parent["depth"] + 1) if parent else 1, b, "reflect")
            events.append(e)

        ready = out.ready_to_draft and bool(state.get("findings")) and (
            state.get("draft_version", 0) == 0 or state.get("tasks_done_since_draft", 0) >= 2)
        if ready:
            events.append(ev("reflect", "draft_ready", "Enough evidence for a draft; writing one mid-run"))
        return {"plan": plan_, "ready_to_draft": ready, "steering": new_steering, "events": events,
                "llm_calls": state["llm_calls"] + n}

    def draft(state: ResearchState) -> dict[str, Any]:
        sources = sorted((state.get("sources") or {}).values(), key=lambda s: s["n"])
        by_url = {s["url"]: s["n"] for s in sources}
        findings = "\n".join(f"- ({f['task_id']}) {f['claim']} [{by_url.get(f['source_url'], '?')}] confidence={f['confidence']}"
                             for f in state.get("findings", []))
        crit = state.get("critique") or {}
        user = (f"Goal: {state['goal']}\n\nSources:\n" + "\n".join(f"[{s['n']}] {s['title']} {s['url']}" for s in sources)
                + f"\n\nFindings:\n{findings or '- (no findings were gathered)'}\n"
                + (f"\nHuman steering: {' | '.join(state['steering'])}\n" if state.get("steering") else "")
                + (f"\nPrevious critique: gaps={[g['question'] for g in crit.get('gaps', [])]}, "
                   f"unsupported={crit.get('unsupported_claims', [])}\n" if crit else "")
                + (f"\nPrevious draft:\n{state['draft']}" if state.get("draft") else ""))
        text = _content(llm.invoke([SystemMessage(prompts.WRITER), HumanMessage(user)])).strip()
        text = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", text)
        version = state.get("draft_version", 0) + 1
        cited = set(re.findall(r"\[(\d+)\]", text))
        return {"draft": text, "draft_version": version, "tasks_done_since_draft": 0, "ready_to_draft": False,
                "llm_calls": state["llm_calls"] + 1,
                "events": [ev("draft", "draft", f"Draft v{version}: {len(text.split())} words, cites {len(cited)} sources")]}

    def critique(state: ResearchState) -> dict[str, Any]:
        b = budget(state)
        user = (f"Goal: {state['goal']}\nFindings available: {len(state.get('findings', []))}\n"
                + (f"Human steering: {' | '.join(state['steering'])}\n" if state.get("steering") else "")
                + f"\nDraft:\n{state['draft']}")
        out, n, err = ask_json(prompts.CRITIC, user, CritiqueOut)
        events = []
        if out is None:
            out = CritiqueOut(score=7, verdict="publish")
            events.append(ev("critique", "warning", f"Critique invalid ({err}); publishing"))
        revisions = state.get("revisions", 0) + 1
        plan_ = [dict(t) for t in state["plan"]]
        events.append(ev("critique", "critique", f"Score {out.score}/10 → {out.verdict}"
                         + (f"; gaps: {' | '.join(g.question for g in out.gaps)}" if out.gaps else "")))
        can_continue = not state.get("wrap_up") and not exhausted(state) and revisions < b.max_revisions
        if out.verdict == "research_more" and can_continue:
            for g in out.gaps[:3]:
                _, e = add_task(plan_, g.question, g.rationale or "gap found by the critic", 4, "critic", 1, b, "critique")
                events.append(e)
        return {"critique": out.model_dump(), "revisions": revisions, "plan": plan_, "events": events,
                "llm_calls": state["llm_calls"] + n}

    def finalize(state: ResearchState) -> dict[str, Any]:
        sources = {s["n"]: s for s in (state.get("sources") or {}).values()}
        draft_text = state.get("draft", "")
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", draft_text)})
        unknown = [n for n in cited if n not in sources]
        events = []
        for n in unknown:  # the writer cited a number that doesn't exist, so remove it rather than ship a dead citation
            draft_text = draft_text.replace(f"[{n}]", "")
        if unknown:
            events.append(ev("finalize", "guard", f"Removed citations to unknown sources: {unknown}"))
        refs = "\n".join(f"{n}. [{sources[n]['title']}]({sources[n]['url']})" for n in cited if n in sources)
        crit = state.get("critique") or {}
        gaps = [g["question"] for g in crit.get("gaps", [])] if crit.get("verdict") == "research_more" else []
        plan_ = state["plan"]
        stats = (f"{sum(t['status'] == 'done' for t in plan_)} tasks researched, "
                 f"{sum(t['origin'] != 'initial' for t in plan_)} added mid-run, "
                 f"{sum(t['status'] == 'dropped' for t in plan_)} dropped · {len(state.get('findings', []))} findings · "
                 f"{len(sources)} sources · {state['llm_calls']} LLM calls · {clock() - state['started_at']:.0f}s")
        report = (draft_text.rstrip() + ("\n\n## References\n" + refs if refs else "")
                  + ("\n\n## Known gaps\nThese were identified but not researched"
                     + (f" ({state['wrap_up_reason']})" if state.get("wrap_up_reason") else "") + ":\n"
                     + "\n".join(f"- {g}" for g in gaps) if gaps else "")
                  + f"\n\n---\n*Autonomous run: {stats}.*\n")
        events.append(ev("finalize", "done", f"Report finished: {stats}"))
        return {"report": report, "status": "done", "events": events}

    # ------------------------------------------------------------------ routing
    def after_select(state: ResearchState) -> str:
        return "research" if state.get("current_task_id") else "draft"

    def after_reflect(state: ResearchState) -> str:
        if state.get("wrap_up") or state.get("ready_to_draft"):
            return "draft"
        return "select_task" if any(t["status"] == "todo" for t in state["plan"]) else "draft"

    def after_critique(state: ResearchState) -> str:
        b = budget(state)
        more = (state["critique"]["verdict"] == "research_more" and state["revisions"] < b.max_revisions
                and not state.get("wrap_up") and not exhausted(state))
        return "select_task" if more and any(t["status"] == "todo" for t in state["plan"]) else "finalize"

    g = StateGraph(ResearchState)
    for name, fn in [("plan", plan), ("select_task", select_task), ("research", research), ("reflect", reflect),
                     ("draft", draft), ("critique", critique), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "select_task")
    g.add_conditional_edges("select_task", after_select, ["research", "draft"])
    g.add_edge("research", "reflect")
    g.add_conditional_edges("reflect", after_reflect, ["select_task", "draft"])
    g.add_edge("draft", "critique")
    g.add_conditional_edges("critique", after_critique, ["select_task", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


RECURSION_LIMIT = 250  # LangGraph super-steps. The Budget is the real limit; this is only a safety net.
