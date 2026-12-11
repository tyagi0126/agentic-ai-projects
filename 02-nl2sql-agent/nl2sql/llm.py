"""Provider-agnostic chat model factory.

Every node in the graph talks to a ``BaseChatModel``. That keeps the graph
independent of the vendor, and lets the tests inject a fake model.

Supported providers (set ``LLM_PROVIDER``):
  * ``groq``   - default, fast inference on open models (needs GROQ_API_KEY)
  * ``openai`` - OpenAI models (needs OPENAI_API_KEY)
  * ``ollama`` - fully local models via Ollama's OpenAI-compatible endpoint
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "openai": "gpt-4.1-mini",
    "ollama": "llama3.1",
}


def get_chat_model(temperature: float = 0.0) -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(provider)

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature)
    if provider == "ollama":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
        )
    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Use groq | openai | ollama.")
