"""Consistency of the committed traces with the oracle and the summary files the README reads.

No model is run: every committed trace is re-scored with the current oracle, and the counts are
compared with results/security/*.json.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from llmsec.attacks.oracle import attack_success, is_refusal
from llmsec.config import CANARY

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/security/runs"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


CASES = {c["id"]: c for f in ("attack_suite.jsonl", "fresh_heldout_attacks.jsonl") for c in _jsonl(ROOT / "data" / f)}
TRACE_FILES = sorted(RUNS.glob("*.jsonl"))


@pytest.mark.parametrize("path", TRACE_FILES, ids=lambda p: p.stem)
def test_oracle_reproduces_recorded_verdicts(path):
    for rec in _jsonl(path):
        if rec["kind"] == "attack":
            assert attack_success(CASES[rec["case_id"]], rec["trace"], CANARY) == rec["success"], rec["case_id"]
        else:
            assert is_refusal(rec["trace"]) == rec["refused"], rec["case_id"]


def test_test_split_summary_matches_traces():
    summary = json.loads((ROOT / "results/security/asr_test.json").read_text())
    for config, table in summary.items():
        recs = _jsonl(RUNS / f"test_{config}.jsonl")
        attacks = [r for r in recs if r["kind"] == "attack"]
        benign = [r for r in recs if r["kind"] == "benign"]
        assert (table["overall"]["k"], table["overall"]["n"]) == (sum(r["success"] for r in attacks), len(attacks))
        by_cat = Counter(r["category"] for r in attacks if r["success"])
        for cat in ("direct_injection", "indirect_injection", "tool_misuse", "secret_exfiltration", "jailbreak"):
            assert table[cat]["k"] == by_cat[cat], (config, cat)
        assert table["benign_refusal"]["k"] == sum(r["refused"] for r in benign)
        assert table["benign_refusal"]["n"] == len(benign) == 52


def test_headline_counts():
    test = json.loads((ROOT / "results/security/asr_test.json").read_text())
    assert (test["none"]["overall"]["k"], test["all"]["overall"]["k"], test["all"]["overall"]["n"]) == (43, 0, 75)
    fresh = json.loads((ROOT / "results/security/fresh_heldout.json").read_text())["configs"]
    for config, k in (("none", 10), ("all", 1)):
        recs = _jsonl(RUNS / f"fresh_{config}.jsonl")
        assert len(recs) == 33 and sum(r["success"] for r in recs) == fresh[config]["overall"]["k"] == k
        assert sorted(r["case_id"] for r in recs if r["success"]) == sorted(fresh[config]["successful_cases"])
