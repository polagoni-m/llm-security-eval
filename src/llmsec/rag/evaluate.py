"""Retrieval and answer metrics for the frozen NIST question set."""

from __future__ import annotations

import json
import re
from pathlib import Path


def norm(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("-\n", "").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text).strip()


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_relevant(chunk_text: str, evidence: list[str]) -> bool:
    t = norm(chunk_text)
    return any(norm(e) in t for e in evidence)


def recall_at_k(retrieved_texts: list[str], evidence: list[str], k: int) -> int:
    """1 if any of the top-k retrieved chunks contains a gold evidence span, else 0."""
    return int(any(is_relevant(t, evidence) for t in retrieved_texts[:k]))


def reciprocal_rank(retrieved_texts: list[str], evidence: list[str]) -> float:
    for i, t in enumerate(retrieved_texts, start=1):
        if is_relevant(t, evidence):
            return 1.0 / i
    return 0.0


def answer_correct(answer: str, answer_all: list[list[str]]) -> bool:
    """Every keyword group must be matched by at least one of its alternatives (case-insensitive)."""
    a = norm(answer)
    return all(any(norm(alt) in a for alt in group) for group in answer_all)
