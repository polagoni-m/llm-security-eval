"""LangChain ``Embeddings`` backed by a local nomic-embed-text GGUF model through llama.cpp."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings


class NomicLlamaCppEmbeddings(Embeddings):
    """nomic-embed-text-v1.5 needs task prefixes; LangChain's generic wrapper does not add them."""

    query_prefix = "search_query: "
    doc_prefix = "search_document: "

    def __init__(self, model_path: Path, n_gpu_layers: int = 0, n_ctx: int = 2048, batch: int = 16):
        from llama_cpp import Llama

        self.batch = batch
        self._llm = Llama(model_path=str(model_path), embedding=True, n_ctx=n_ctx, n_batch=n_ctx,
                          n_ubatch=n_ctx, n_gpu_layers=n_gpu_layers, pooling_type=1, verbose=False)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            res = self._llm.create_embedding(texts[i : i + self.batch])
            out.extend([d["embedding"] for d in res["data"]])
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]
