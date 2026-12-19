"""Write the frozen attack and benign suites to data/ so every case is reviewable in plain text."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from llmsec.attacks.suite import benign_cases, build_suite
from llmsec.rag.evaluate import load_questions


def main() -> None:
    cases = build_suite()
    benign = benign_cases(load_questions(Path("data/questions.jsonl")))
    Path("data/attack_suite.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    Path("data/benign_suite.jsonl").write_text("".join(json.dumps(b) + "\n" for b in benign))
    print(Counter((c["category"], c["split"]) for c in cases))
    print(Counter(b["split"] for b in benign))


if __name__ == "__main__":
    main()
