"""CLI: build the knowledge graph from a folder of .md/.txt files.

    python -m graphrag.ingest data/ [--clear]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from graphrag.embeddings import FastEmbedEmbeddings
from graphrag.extract import ingest_documents
from graphrag.llm import get_chat_model
from graphrag.store import GraphStore


def get_store() -> GraphStore:
    return GraphStore(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        os.getenv("NEO4J_USER", "neo4j"),
        os.getenv("NEO4J_PASSWORD", "password123"),
        embedding_dim=FastEmbedEmbeddings.dimension,
    )


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--clear", action="store_true", help="delete the existing graph first")
    args = parser.parse_args()

    store = get_store()
    store.verify()
    if args.clear:
        store.clear()
    paths = sorted(p for p in args.folder.glob("*") if p.suffix.lower() in {".md", ".txt"})
    totals = ingest_documents(paths, store, get_chat_model(), FastEmbedEmbeddings())
    print(f"Done: {totals} → graph now has {store.stats()}")
    store.close()


if __name__ == "__main__":
    main()
