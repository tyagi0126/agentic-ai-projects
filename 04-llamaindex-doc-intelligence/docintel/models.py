"""LLM + embedding model factories for LlamaIndex."""

from __future__ import annotations

import os
from typing import Any

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM
from pydantic import PrivateAttr


class FastEmbedEmbedding(BaseEmbedding):
    """Local ONNX embeddings through `fastembed`: CPU-only, free, no API key.

    A small custom BaseEmbedding. The official LlamaIndex fastembed package
    pins an old fastembed release that no longer installs on current Python.
    """

    model_name: str = "BAAI/bge-small-en-v1.5"
    _model: Any = PrivateAttr()

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", **kwargs: Any):
        super().__init__(model_name=model_name, **kwargs)
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    @classmethod
    def class_name(cls) -> str:
        return "FastEmbedEmbedding"

    def _get_query_embedding(self, query: str) -> list[float]:
        return next(iter(self._model.query_embed(query))).tolist()

    def _get_text_embedding(self, text: str) -> list[float]:
        return next(iter(self._model.embed([text]))).tolist()

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def make_llm() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL")
    if provider == "groq":
        from llama_index.llms.groq import Groq

        # context_window tells LlamaIndex how much retrieved text it can pack into one prompt.
        return Groq(model=model or "openai/gpt-oss-120b", temperature=0.1, context_window=128_000)
    if provider == "openai":
        from llama_index.llms.openai import OpenAI

        return OpenAI(model=model or "gpt-4.1-mini", temperature=0.1)
    if provider == "ollama":
        from llama_index.llms.openai_like import OpenAILike

        return OpenAILike(
            model=model or "llama3.1",
            api_base=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
            is_chat_model=True,
            context_window=8192,
            temperature=0.1,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Use groq | openai | ollama.")
