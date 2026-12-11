"""Document intelligence engine on LlamaIndex.

Query modes
-----------
* ``qa``      - CitationQueryEngine: top-k retrieval, then an answer with inline [n] citations.
* ``summary`` - SummaryIndex + tree_summarize over *every* chunk of the selected documents.
* ``auto``    - RouterQueryEngine: an LLM selector picks ``qa`` or ``summary`` per question.
* ``compare`` - SubQuestionQueryEngine: breaks a cross-document question into per-document
                sub-questions, answers each with that document's tool, then synthesises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, SummaryIndex, VectorStoreIndex, load_index_from_storage
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import CitationQueryEngine, RouterQueryEngine, SubQuestionQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.schema import BaseNode
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

Mode = Literal["auto", "qa", "summary", "compare"]
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


@dataclass
class Source:
    file_name: str
    page: str | None
    score: float | None
    text: str


@dataclass
class QueryResult:
    answer: str
    mode: str
    sources: list[Source] = field(default_factory=list)
    sub_questions: list[str] = field(default_factory=list)


def _tool_name(file_name: str) -> str:
    return re.sub(r"\W+", "_", Path(file_name).stem.lower()).strip("_")[:60] or "document"


class DocumentIntelligence:
    def __init__(self, storage_dir: str | Path, llm: LLM, embed_model: BaseEmbedding, chunk_size: int = 256, chunk_overlap: int = 32):
        self.storage_dir = Path(storage_dir)
        self.llm, self.embed_model = llm, embed_model
        # Set globals too, so no component silently falls back to a default OpenAI model.
        Settings.llm, Settings.embed_model = llm, embed_model
        self.splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if (self.storage_dir / "docstore.json").exists():
            ctx = StorageContext.from_defaults(persist_dir=str(self.storage_dir))
            self.index = load_index_from_storage(ctx, embed_model=embed_model)
        else:
            self.index = VectorStoreIndex([], embed_model=embed_model)

    # ------------------------------------------------------------------ ingestion
    def ingest(self, paths: list[str | Path]) -> list[str]:
        paths = [Path(p) for p in paths if Path(p).suffix.lower() in SUPPORTED_SUFFIXES]
        if not paths:
            return []
        for p in paths:  # re-uploading a file replaces it instead of duplicating chunks
            self.delete(p.name)
        docs = SimpleDirectoryReader(input_files=[str(p) for p in paths]).load_data()
        for doc in docs:
            # Keep the LLM prompt and embeddings focused on content, not file-system noise.
            doc.excluded_embed_metadata_keys = ["file_path", "file_type", "file_size", "creation_date", "last_modified_date"]
            doc.excluded_llm_metadata_keys = ["file_path", "file_type", "file_size", "creation_date", "last_modified_date"]
        self.index.insert_nodes(self.splitter.get_nodes_from_documents(docs))
        self.persist()
        return [p.name for p in paths]

    def documents(self) -> dict[str, int]:
        """file_name → number of chunks."""
        counts: dict[str, int] = {}
        for info in self.index.ref_doc_info.values():
            name = info.metadata.get("file_name", "unknown")
            counts[name] = counts.get(name, 0) + len(info.node_ids)
        return dict(sorted(counts.items()))

    def delete(self, file_name: str) -> bool:
        refs = [ref for ref, info in self.index.ref_doc_info.items() if info.metadata.get("file_name") == file_name]
        for ref in refs:
            self.index.delete_ref_doc(ref, delete_from_docstore=True)
        if refs:
            self.persist()
        return bool(refs)

    def persist(self) -> None:
        self.index.storage_context.persist(persist_dir=str(self.storage_dir))

    # ------------------------------------------------------------------ engines
    def _filters(self, file_names: list[str] | None) -> MetadataFilters | None:
        if not file_names:
            return None
        return MetadataFilters(filters=[MetadataFilter(key="file_name", value=file_names, operator=FilterOperator.IN)])

    def _nodes(self, file_names: list[str] | None) -> list[BaseNode]:
        wanted = set(file_names or self.documents())
        return [n for n in self.index.docstore.docs.values() if n.metadata.get("file_name") in wanted]

    def qa_engine(self, top_k: int = 5, file_names: list[str] | None = None) -> CitationQueryEngine:
        retriever = self.index.as_retriever(similarity_top_k=top_k, filters=self._filters(file_names))
        return CitationQueryEngine.from_args(self.index, retriever=retriever, llm=self.llm, citation_chunk_size=512)

    def summary_engine(self, file_names: list[str] | None = None):
        return SummaryIndex(self._nodes(file_names)).as_query_engine(response_mode="tree_summarize", llm=self.llm)

    def router_engine(self, top_k: int = 5, file_names: list[str] | None = None) -> RouterQueryEngine:
        tools = [
            QueryEngineTool.from_defaults(
                self.qa_engine(top_k, file_names),
                name="qa",
                description="Answers specific, factual questions (numbers, dates, definitions, clauses) by looking up the most relevant passages.",
            ),
            QueryEngineTool.from_defaults(
                self.summary_engine(file_names),
                name="summary",
                description="Summarises whole documents: overviews, key points, main themes, TL;DR requests.",
            ),
        ]
        return RouterQueryEngine(selector=LLMSingleSelector.from_defaults(llm=self.llm), query_engine_tools=tools, llm=self.llm)

    def compare_engine(self, top_k: int = 3, file_names: list[str] | None = None) -> SubQuestionQueryEngine:
        names = file_names or list(self.documents())
        tools = [
            QueryEngineTool.from_defaults(
                self.index.as_query_engine(similarity_top_k=top_k, filters=self._filters([name]), llm=self.llm),
                name=_tool_name(name),
                description=f"Answers questions about the document '{name}'.",
            )
            for name in names
        ]
        # Prompt-based question generator: works with any LLM, not just OpenAI function calling.
        return SubQuestionQueryEngine.from_defaults(
            query_engine_tools=tools,
            llm=self.llm,
            question_gen=LLMQuestionGenerator.from_defaults(llm=self.llm),
            use_async=False,
            verbose=False,
        )

    # ------------------------------------------------------------------ query
    def query(self, question: str, mode: Mode = "auto", top_k: int = 5, file_names: list[str] | None = None) -> QueryResult:
        if not self.documents():
            return QueryResult(answer="No documents indexed yet. Upload a document first.", mode=mode)
        if mode == "qa":
            engine = self.qa_engine(top_k, file_names)
        elif mode == "summary":
            engine = self.summary_engine(file_names)
        elif mode == "compare":
            engine = self.compare_engine(min(top_k, 3), file_names)
        else:
            engine = self.router_engine(top_k, file_names)

        response = engine.query(question)
        used = mode
        if mode == "auto":
            selection = (response.metadata or {}).get("selector_result")
            used = f"auto → {['qa', 'summary'][selection.ind]}" if selection is not None else "auto"

        sources, sub_questions = [], []
        for sn in response.source_nodes:
            meta = sn.node.metadata
            if "file_name" not in meta and mode == "compare":
                # SubQuestion engine adds one synthetic node per sub-question answer.
                sub_questions.append(sn.node.get_content().split("\n", 1)[0].removeprefix("Sub question: "))
                continue
            sources.append(Source(
                file_name=meta.get("file_name", "unknown"),
                page=meta.get("page_label"),
                score=round(sn.score, 4) if sn.score is not None else None,
                text=sn.node.get_content()[:700],
            ))
        return QueryResult(answer=str(response).strip(), mode=used, sources=sources, sub_questions=sub_questions)
