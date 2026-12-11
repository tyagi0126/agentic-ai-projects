"""Model factory for Pydantic AI.

``LLM_PROVIDER``: ``groq`` (default) | ``openai`` | ``ollama`` | ``demo`` (offline, scripted, no key).
"""

from __future__ import annotations

import os

DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "openai": "gpt-4.1-mini", "ollama": "qwen2.5-coder:14b"}


def get_model():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    name = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(provider)
    if provider == "demo":
        from analyst.demo import demo_model

        return demo_model()
    if provider == "groq":
        from pydantic_ai.models.groq import GroqModel

        return GroqModel(name)
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIChatModel

        return OpenAIChatModel(name)
    if provider == "ollama":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.ollama import OllamaProvider

        return OpenAIChatModel(name, provider=OllamaProvider(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")))
    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Use groq | openai | ollama | demo.")
