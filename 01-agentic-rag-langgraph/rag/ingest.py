"""Load, chunk and index documents (.md, .txt, .pdf)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.retriever import HybridRetriever

SUPPORTED = {".md", ".txt", ".pdf"}


class FastEmbedEmbeddings(Embeddings):
    """Local ONNX embeddings (no API key, runs on CPU) via `fastembed`."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def load_file(path: Path, display_name: str | None = None) -> list[Document]:
    name = display_name or path.name
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [
            Document(page_content=page.extract_text() or "", metadata={"source": name, "page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": name})]


def load_directory(directory: str | Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(directory).glob("**/*")):
        if path.suffix.lower() in SUPPORTED:
            docs.extend(load_file(path))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents([d for d in docs if d.page_content.strip()])
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def build_retriever(docs: list[Document], embeddings: Embeddings | None = None, k: int = 4) -> HybridRetriever:
    retriever = HybridRetriever(embeddings=embeddings or FastEmbedEmbeddings(), k=k)
    retriever.add_documents(split_documents(docs))
    return retriever
