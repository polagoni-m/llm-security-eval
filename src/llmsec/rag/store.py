"""Persistent Chroma vector store helpers (via langchain-chroma)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def open_store(persist_dir: Path, collection: str, embeddings: Embeddings):
    from langchain_chroma import Chroma

    return Chroma(collection_name=collection, embedding_function=embeddings,
                  persist_directory=str(persist_dir), collection_metadata={"hnsw:space": "cosine"})


def build_store(docs: list[Document], persist_dir: Path, collection: str, embeddings: Embeddings,
                batch: int = 64):
    """(Re)create ``collection`` from ``docs``. Idempotent: the collection is dropped first."""
    store = open_store(persist_dir, collection, embeddings)
    store.delete_collection()
    store = open_store(persist_dir, collection, embeddings)
    for i in range(0, len(docs), batch):
        part = docs[i : i + batch]
        store.add_documents(part, ids=[d.metadata["chunk_id"] for d in part])
    return store


def search(store, query: str, k: int = 5) -> list[Document]:
    return store.similarity_search(query, k=k)
