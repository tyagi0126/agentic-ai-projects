"""Scripted models for tests: the demo brain by default, with per-role overrides and failure injection."""

from __future__ import annotations

import re
from typing import Callable, Optional

from pydantic_ai.messages import ModelMessage, ModelResponse, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from analyst.demo import demo_brain

Override = Callable[[list[ModelMessage], AgentInfo, Callable], Optional[ModelResponse]]


def prompt_of(messages: list[ModelMessage]) -> str:
    return next((p.content for m in messages for p in getattr(m, "parts", [])
                 if isinstance(p, UserPromptPart) and isinstance(p.content, str)), "")


class Scripted:
    """Records every prompt per role. An override returns a response, or None to fall back to the demo brain."""

    def __init__(self, overrides: Optional[dict[str, Override]] = None):
        self.overrides = overrides or {}
        self.prompts: dict[str, list[str]] = {}
        self.base = demo_brain(0)

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        role = re.search(r"ROLE: (\w+)", str(info.instructions)).group(1)
        if len(messages) == 1:  # the first model call of an agent run carries the agent's prompt
            self.prompts.setdefault(role, []).append(prompt_of(messages))
        override = self.overrides.get(role)
        reply = override(messages, info, self.base) if override else None
        return reply or self.base(messages, info)

    def model(self) -> FunctionModel:
        return FunctionModel(self, model_name="scripted")
