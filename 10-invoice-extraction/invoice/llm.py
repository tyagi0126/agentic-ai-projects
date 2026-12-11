"""Chat-model factories: a text model for PDFs with a text layer, and a vision model for images and scans.

Groq retired its Llama 4 vision models in 2026. Its current multimodal model is ``qwen/qwen3.8-27b``
(JSON mode, ≤3 images per request). OpenAI ``gpt-4.1-mini`` and a local Ollama vision model also work.
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

TEXT_DEFAULTS = {"groq": "openai/gpt-oss-120b", "openai": "gpt-4.1-mini", "ollama": "llama3.1"}
VISION_DEFAULTS = {"groq": "qwen/qwen3.8-27b", "openai": "gpt-4.1-mini", "ollama": "qwen2.5vl"}


def _make(provider: str, model: str) -> BaseChatModel:
    json_mode = {"response_format": {"type": "json_object"}}
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=0, model_kwargs=json_mode)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0, model_kwargs=json_mode)
    if provider == "ollama":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=0, api_key="ollama",
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), model_kwargs=json_mode)
    raise ValueError(f"Unknown provider {provider!r}; use groq, openai or ollama")


def get_text_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    return _make(provider, os.getenv("LLM_MODEL") or TEXT_DEFAULTS[provider])


def get_vision_llm() -> BaseChatModel:
    provider = os.getenv("VISION_PROVIDER", os.getenv("LLM_PROVIDER", "groq")).lower()
    return _make(provider, os.getenv("VISION_MODEL") or VISION_DEFAULTS[provider])
