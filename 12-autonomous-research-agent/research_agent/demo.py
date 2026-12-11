"""Offline demo mode: a scripted LLM and toolbox, so the UI can be shown without API keys or network access.

The agent code is the real one: the graph, budgets, guards, checkpointing and steering all run unchanged. Only the
model's replies and the search results are scripted. The demo model reacts to what it is shown: it follows up leads from
the previous step, turns human steering into tasks, and its critic asks for one more round of research. So every
dynamic path in the graph is exercised. Enable it with ``LLM_PROVIDER=demo`` or the toggle in the UI.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_agent.tools import Source


def _line(prompt: str, label: str) -> str:
    m = re.search(rf"^{label}: ?(.*)$", prompt, re.M)
    return m.group(1).strip() if m else ""


class DemoLLM(BaseChatModel):
    delay_s: float = 1.2
    calls: dict = {}

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw: Any) -> ChatResult:
        role = re.search(r"ROLE: (\w+)", str(messages[0].content)).group(1)
        prompt = str(messages[1].content)
        n = self.calls[role] = self.calls.get(role, 0) + 1
        time.sleep(self.delay_s)
        reply = getattr(self, f"_{role.lower()}")(prompt, n)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    # ----- one method per role
    def _planner(self, p: str, n: int) -> dict:
        return {"tasks": [
            {"question": "What is the current state of the art, with concrete numbers?", "rationale": "baseline", "priority": 5},
            {"question": "Which organisations lead, and what timelines have they announced?", "rationale": "who and when", "priority": 4},
            {"question": "What technical obstacles remain unsolved?", "rationale": "risks", "priority": 4},
            {"question": "How does cost compare with the incumbent approach?", "rationale": "economics", "priority": 3},
        ]}

    def _query_writer(self, p: str, n: int) -> dict:
        task = _line(p, "Task")
        return {"queries": [{"source": "web", "query": task}, {"source": "wikipedia" if n % 2 else "arxiv", "query": task}]}

    def _extractor(self, p: str, n: int) -> dict:
        task, urls = _line(p, "Task"), re.findall(r"^URL: (\S+)", p, re.M)
        topic = task.rstrip("?").split(",")[0]
        findings = [{"claim": f"Sources on \"{topic}\" report measurable progress over the last two years.",
                     "source_url": urls[0], "confidence": "high", "surprising": False}]
        if len(urls) > 1:
            findings.append({"claim": f"A second source disagrees on timing for \"{topic}\", citing manufacturing yield.",
                             "source_url": urls[1], "confidence": "medium", "surprising": n == 1})
        leads = ["a manufacturing-yield bottleneck that two sources mention"] if n == 1 else []
        return {"findings": findings, "summary": f"Progress is real but timing is contested ({len(findings)} findings).",
                "leads": leads}

    def _reflector(self, p: str, n: int) -> dict:
        latest, leads = _line(p, "Latest task"), _line(p, "Leads noticed")
        out: dict[str, Any] = {"reasoning": "", "new_tasks": [], "drop": [], "reprioritize": [], "ready_to_draft": False}
        if leads and leads != "-":
            out["new_tasks"].append({"question": f"How severe is {leads}, and who does it affect?", "priority": 5,
                                     "rationale": f"{latest} surfaced it and it could change the conclusion", "parent_id": latest})
            out["reasoning"] = f"{latest} turned up something unexpected ({leads}); following it before the rest of the plan."
        new = re.search(r"\(NEW: (.*?)\)", p)
        if new:
            out["new_tasks"].append({"question": f"{new.group(1).rstrip('.')}: what does the evidence say?", "priority": 5,
                                     "rationale": "human steering"})
            out["reasoning"] += f" The human asked to focus on: {new.group(1)}."
        todo = re.findall(r"^- (t\d+) \[todo\] p(\d)", p, re.M)
        if n == 2 and len(todo) >= 2:
            low = min(todo, key=lambda t: int(t[1]))[0]
            out["drop"].append({"id": low, "reason": "largely answered by the findings so far"})
            out["reasoning"] += f" Dropping {low}: the evidence already covers it."
        steps_left = int(_line(p, "Budget left").split()[0] or 0) if _line(p, "Budget left") else 9
        out["ready_to_draft"] = n == 3 or steps_left <= 1
        out["reasoning"] = out["reasoning"].strip() or "Findings are consistent with the plan; continuing."
        return out

    def _writer(self, p: str, n: int) -> str:
        goal = _line(p, "Goal")
        rows = re.findall(r"^- \((t\d+)\) (.*?) \[(\d+|\?)\] confidence=(\w+)", p, re.M)
        bullets = "\n".join(f"- {claim} [{ref}]" for _, claim, ref, _ in rows[:4]) or "- No findings yet."
        by_task: dict[str, list[str]] = {}
        for tid, claim, ref, conf in rows:
            by_task.setdefault(tid, []).append(f"- {claim} [{ref}] *(confidence: {conf})*")
        body = "\n\n".join(f"### {tid}\n" + "\n".join(lines) for tid, lines in by_task.items())
        revised = "\n\n> Revision: added the research the critic asked for.\n" if "Previous draft:" in p else ""
        return (f"# {goal}\n\n*Demo mode: scripted model and sources.*{revised}\n\n## Executive summary\n{bullets}\n\n"
                f"## Evidence by research task\n{body}\n\n## Open questions\n- Timelines depend on manufacturing yield.")

    def _critic(self, p: str, n: int) -> dict:
        if n == 1:
            return {"score": 6, "verdict": "research_more", "unsupported_claims": [],
                    "gaps": [{"question": "What independent data exists on real-world performance?", "rationale": "the draft relies on announcements"}]}
        return {"score": 8, "verdict": "publish", "gaps": [], "unsupported_claims": []}


class DemoToolBox:
    def __init__(self, delay_s: float = 0.6):
        self.delay_s = delay_s

    def search(self, source: str, query: str, k: int = 4) -> list[Source]:
        time.sleep(self.delay_s)
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")[:60]
        return [Source(f"{query[:70]} ({source}, demo source {i})", f"https://example.com/{source}/{slug}/{i}",
                       f"Demo snippet {i} about {query}.", source, f"Demo article {i} about {query}.") for i in (1, 2)]
