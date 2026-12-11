"""Model client factory. AutoGen's OpenAI client works with any OpenAI-compatible
endpoint, so Groq and Ollama are configured through ``base_url`` + ``model_info``."""

from __future__ import annotations

import os

from autogen_core.models import ChatCompletionClient, ModelFamily
from autogen_ext.models.openai import OpenAIChatCompletionClient

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4.1-mini"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "model": "llama3.1"},
}


def make_model_client() -> ChatCompletionClient:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Use one of {list(PROVIDERS)}.")
    cfg = PROVIDERS[provider]
    model = os.getenv("LLM_MODEL") or cfg["model"]
    api_key = os.getenv(cfg["key_env"]) if cfg["key_env"] else "ollama"
    if not api_key:
        raise RuntimeError(f"{cfg['key_env']} is not set. Copy .env.example to .env and add it.")

    kwargs: dict = {"model": model, "api_key": api_key, "temperature": 0.2}
    if provider == "ollama":
        kwargs["base_url"] = os.getenv("OLLAMA_BASE_URL", cfg["base_url"])
    elif cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    if provider != "openai":
        # Non-OpenAI model names are unknown to AutoGen, so declare their capabilities.
        kwargs["model_info"] = {
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": False,
            "family": ModelFamily.UNKNOWN,
        }
    return OpenAIChatCompletionClient(**kwargs)
