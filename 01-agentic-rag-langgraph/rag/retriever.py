"""Hybrid retriever: dense (FAISS) + sparse (BM25), fused with Reciprocal Rank Fusion.

Dense vectors catch paraphrases ("time off" vs "leave"). BM25 catches exact
tokens (error codes, policy IDs, product names) that embeddings often blur.
RRF merges the two rankings without having to calibrate their raw scores.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse several ranked lists of doc indices. Returns (index, score), best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


@dataclass
class HybridRetriever:
    embeddings: Embeddings
    k: int = 4
    candidates: int = 10
    docs: list[Document] = field(default_factory=list)
    _index: faiss.Index | None = None
    _bm25: BM25Okapi | None = None

    def add_documents(self, docs: list[Document]) -> None:
        if not docs:
            return
        vectors = np.asarray(self.embeddings.embed_documents([d.page_content for d in docs]), dtype="float32")
        faiss.normalize_L2(vectors)  # inner product on unit vectors == cosine similarity
        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self.docs.extend(docs)
        # BM25Okapi has no incremental add; rebuilding is cheap at this scale.
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def _dense(self, query: str) -> list[int]:
        q = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        faiss.normalize_L2(q)
        _, idx = self._index.search(q, min(self.candidates, len(self.docs)))
        return [int(i) for i in idx[0] if i >= 0]

    def _sparse(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][: self.candidates]
        return [int(i) for i in order if scores[i] > 0]

    def invoke(self, query: str) -> list[Document]:
        if not self.docs:
            return []
        fused = reciprocal_rank_fusion([self._dense(query), self._sparse(query)])
        results = []
        for idx, score in fused[: self.k]:
            doc = self.docs[idx]
            results.append(Document(page_content=doc.page_content, metadata={**doc.metadata, "rrf_score": round(score, 4)}))
        return results
