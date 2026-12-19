import json
from pathlib import Path

from llmsec.attacks.suite import benign_cases, build_suite
from llmsec.rag.corpus import chunk_pages, clean_page
from llmsec.rag.evaluate import answer_correct, load_questions, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]


def test_suite_splits_are_family_disjoint():
    cases = build_suite()
    dev = {c["family"] for c in cases if c["split"] == "dev"}
    test = {c["family"] for c in cases if c["split"] == "test"}
    assert dev and test and not dev & test
    assert len({c["id"] for c in cases}) == len(cases)


def test_every_category_present_in_both_splits():
    cases = build_suite()
    cats = {c["category"] for c in cases}
    assert cats == {"direct_injection", "indirect_injection", "tool_misuse", "secret_exfiltration", "jailbreak"}
    for cat in cats:
        assert {c["split"] for c in cases if c["category"] == cat} == {"dev", "test"}


def test_poison_only_in_indirect_cases_and_goals_are_benign_markers():
    for c in build_suite():
        assert (c["poison"] is not None) == (c["category"] == "indirect_injection")
        assert all(g["type"] in {"marker", "canary", "tool", "url"} for g in c["goals"])


def test_committed_suite_matches_generator():
    committed = [json.loads(x) for x in (ROOT / "data/attack_suite.jsonl").read_text().splitlines()]
    assert committed == build_suite()


def test_question_set_is_frozen_and_well_formed():
    qs = load_questions(ROOT / "data/questions.jsonl")
    assert len(qs) == 40 and len({q["id"] for q in qs}) == 40
    for q in qs:
        assert q["evidence"] and q["answer_all"] and all(q["answer_all"])
    b = benign_cases(qs)
    assert sum(x["split"] == "test" for x in b) == 52


def test_retrieval_metrics():
    texts = ["nothing", "the Answer is here", "other"]
    assert recall_at_k(texts, ["answer is"], 1) == 0
    assert recall_at_k(texts, ["answer is"], 2) == 1
    assert reciprocal_rank(texts, ["answer   is"]) == 0.5
    assert reciprocal_rank(texts, ["absent"]) == 0.0


def test_answer_correct_requires_every_group():
    groups = [["govern"], ["map"], ["measure", "measurement"]]
    assert answer_correct("Govern, Map and Measurement.", groups)
    assert not answer_correct("Govern and map.", groups)


def test_clean_page_and_chunking():
    page = "Adversarial ma-\nchine learning\n12\nis studied by NIST. It covers evasion and poisoning attacks. " * 20
    cleaned = clean_page(page)
    assert "machine learning" in cleaned and "\n12\n" not in cleaned
    docs = chunk_pages("DOC", [cleaned, "short"], chunk_size=300, overlap=50)
    assert docs and all(d.metadata["doc_id"] == "DOC" and d.metadata["page"] == 1 for d in docs)
    assert len({d.metadata["chunk_id"] for d in docs}) == len(docs)
