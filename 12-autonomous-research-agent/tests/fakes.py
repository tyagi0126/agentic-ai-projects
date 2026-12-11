"""Test doubles: an LLM that answers by role and a toolbox with canned sources. No network or API keys."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_agent.tools import Source, ToolError

Reply = str | dict | Callable[[str], Any] | Exception


class RoleFakeLLM(BaseChatModel):
    """Answers each call from a per-role script (the role comes from the system prompt's ``ROLE:`` line).
    A role whose script runs out repeats its last reply. Every prompt is recorded per role for assertions."""

    script: dict[str, list[Any]]
    seen: dict[str, list[str]] = {}

    def __init__(self, script: dict[str, list[Reply]], **kw: Any):
        super().__init__(script={k: list(v) for k, v in script.items()}, **kw)
        object.__setattr__(self, "seen", defaultdict(list))
        object.__setattr__(self, "_last", {})

    @property
    def _llm_type(self) -> str:
        return "role-fake"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw: Any) -> ChatResult:
        role = re.search(r"ROLE: (\w+)", str(messages[0].content)).group(1)
        prompt = "\n".join(str(m.content) for m in messages[1:])
        self.seen[role].append(prompt)
        queue = self.script.get(role, [])
        reply = queue.pop(0) if queue else self._last.get(role, "{}")
        self._last[role] = reply
        if isinstance(reply, Exception):
            self._last[role] = "{}"
            raise reply
        if callable(reply):
            reply = reply(prompt)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class FakeToolBox:
    """Returns sources whose URL encodes the query, so findings can cite them deterministically."""

    def __init__(self, fail_sources: set[str] | None = None):
        self.calls: list[tuple[str, str]] = []
        self.fail_sources = fail_sources or set()

    def search(self, source: str, query: str, k: int = 4) -> list[Source]:
        self.calls.append((source, query))
        if source in self.fail_sources:
            raise ToolError(f"{source} is down")
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
        return [Source(f"{query} — overview", f"https://example.org/{source}/{slug}", f"About {query}.", source,
                       f"Detailed text about {query}.")]


def url(source: str, query: str) -> str:
    return f"https://example.org/{source}/{re.sub(r'[^a-z0-9]+', '-', query.lower()).strip('-')}"
