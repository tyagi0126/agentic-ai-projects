"""CrewAI LLM factory using CrewAI's native providers (no LiteLLM needed).

Groq is OpenAI-compatible, so it runs through the native OpenAI provider with Groq's base URL.
`provider="openai"` stops CrewAI from stripping the "openai/" prefix of Groq model IDs such as
"openai/gpt-oss-120b".
"""

from __future__ import annotations

import os

from crewai import LLM


def make_llm(temperature: float = 0.3) -> LLM:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL")
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add it.")
        return LLM(model=model or "openai/gpt-oss-120b", provider="openai", base_url="https://api.groq.com/openai/v1",
                   api_key=key, temperature=temperature)
    if provider == "openai":
        return LLM(model=model or "gpt-4.1-mini", provider="openai", temperature=temperature)
    if provider == "ollama":
        return LLM(model=f"ollama/{model or 'llama3.1'}", base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), temperature=temperature)
    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Use groq | openai | ollama.")
