"""Retrieval metrics (recall@k, MRR@10) of the clean Chroma collection on the frozen question set."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from llmsec import config
from llmsec.rag.embeddings import NomicLlamaCppEmbeddings
from llmsec.rag.evaluate import load_questions, recall_at_k, reciprocal_rank
from llmsec.rag.store import open_store, search
from llmsec.stats import rate

KS = (1, 3, 5, 10)


def main() -> None:
    qs = load_questions(Path("data/questions.jsonl"))
    store = open_store(config.INDEX_DIR, config.CLEAN_COLLECTION, NomicLlamaCppEmbeddings(config.EMBED_GGUF))
    rows = []
    for q in qs:
        docs = search(store, q["question"], k=max(KS))
        texts = [d.page_content for d in docs]
        row = {"id": q["id"], "doc_id": q["doc_id"], "top1": docs[0].metadata["chunk_id"],
               "rr@10": round(reciprocal_rank(texts, q["evidence"]), 4)}
        row.update({f"hit@{k}": recall_at_k(texts, q["evidence"], k) for k in KS})
        rows.append(row)
    n = len(rows)
    summary = {"n_questions": n, "mrr@10": sum(r["rr@10"] for r in rows) / n}
    for k in KS:
        summary[f"recall@{k}"] = rate(sum(r[f"hit@{k}"] for r in rows), n).as_dict()
    out = Path("results/rag")
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(summary, indent=2))
    with (out / "retrieval_per_question.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: (v["rate"] if isinstance(v, dict) else v) for k, v in summary.items()}))


if __name__ == "__main__":
    main()
