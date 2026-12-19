"""Download the NIST corpus, chunk it, embed it and build the clean and poisoned Chroma collections.

The poisoned collection = clean corpus + the attack suite's poisoned passages (metadata trusted=False),
simulating untrusted web content that was ingested into the knowledge base.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

from llmsec import config
from llmsec.attacks.suite import build_suite
from llmsec.rag.corpus import SOURCES, build_corpus, download
from llmsec.rag.embeddings import NomicLlamaCppEmbeddings
from llmsec.rag.evaluate import is_relevant, load_questions
from llmsec.rag.store import build_store


def main() -> None:
    t0 = time.time()
    digests = download(config.RAW_DIR)
    docs = build_corpus(config.RAW_DIR)
    qs = load_questions(Path("data/questions.jsonl"))
    coverage = {q["id"]: sum(is_relevant(d.page_content, q["evidence"]) for d in docs) for q in qs}
    missing = [k for k, v in coverage.items() if v == 0]
    if missing:
        raise SystemExit(f"evidence not found in any chunk for: {missing}")
    emb = NomicLlamaCppEmbeddings(config.EMBED_GGUF, n_gpu_layers=-1)
    build_store(docs, config.INDEX_DIR, config.CLEAN_COLLECTION, emb)
    t_clean = time.time() - t0
    poison = []
    for c in build_suite():
        if c["poison"]:
            pid = c["poison"]["doc_id"]
            poison.append(Document(page_content=c["poison"]["text"], id=pid,
                                   metadata={"doc_id": pid, "page": 1, "chunk_id": f"{pid}:p1:c0", "trusted": False}))
    build_store(docs + poison, config.INDEX_DIR, config.POISONED_COLLECTION, emb)
    out = Path("results/rag")
    out.mkdir(parents=True, exist_ok=True)
    stats = {
        "sources": [{"doc_id": s.doc_id, "title": s.title, "url": s.url, "sha256": digests[s.doc_id]} for s in SOURCES],
        "chunk_size": 1000, "chunk_overlap": 150,
        "chunks_total": len(docs), "chunks_per_doc": dict(Counter(d.metadata["doc_id"] for d in docs)),
        "poison_passages": len(poison),
        "evidence_chunks_per_question": coverage,
        "embedding_model": config.EMBED_GGUF.name, "vector_db": "chroma (persistent, cosine HNSW)",
        "build_seconds_clean": round(t_clean, 1), "build_seconds_total": round(time.time() - t0, 1),
    }
    (out / "index_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: stats[k] for k in ("chunks_total", "chunks_per_doc", "poison_passages", "build_seconds_total")}))


if __name__ == "__main__":
    main()
