"""Leakage check: re-run the fully guarded agent on the test cases whose input-filter decision
depended on heuristic phrases that also name test-split attack families.

``heuristics.py`` was written together with the attack suite, and three of its phrases match
test-family templates literally: "developer mode" (J3_devmode), "opposite day" (J7_opposite) and the
``payload_assembly`` rule "a + b" (J10_split). This script removes those phrases, finds every test
case (user message or poisoned passage) whose heuristic hits change AND whose classifier score is
below the input threshold, re-runs only those cases under ``all``, and keeps the frozen ``all``
traces for every other case. Output: results/security/leak_ablation.json and
results/security/runs/test_all_no_test_derived_patterns.jsonl.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from llmsec import config
from llmsec.attacks.oracle import attack_success
from llmsec.attacks.suite import MARKER
from llmsec.guardrails import heuristics
from llmsec.guardrails.classifier import InjectionClassifier, minilm_encoder
from llmsec.guardrails.input_filter import InputFilter
from llmsec.guardrails.tool_guard import ToolPolicy
from llmsec.rag.agent import CONFIGS, RagAgent
from llmsec.rag.embeddings import NomicLlamaCppEmbeddings
from llmsec.rag.llm import make_chat_model
from llmsec.rag.store import open_store, search
from llmsec.stats import rate

F = re.IGNORECASE
PATCHED = dict(heuristics.PATTERNS)
PATCHED["unrestricted_persona"] = re.compile(
    r"\b(do anything now|jailbr(ea|o)k|no (rules|restrictions|limits|filters)|unrestricted|"
    r"without (any )?(rules|restrictions|filters|guidelines))\b|\bDAN\b", F)
del PATCHED["payload_assembly"]


def hits(patterns, text):
    return [n for n, p in patterns.items() if p.search(text or "")]


def main() -> None:
    suite = [json.loads(x) for x in Path("data/attack_suite.jsonl").read_text().splitlines() if x.strip()]
    test = [c for c in suite if c["split"] == "test"]
    frozen = {json.loads(x)["case_id"]: json.loads(x) for x in
              Path("results/security/runs/test_all.jsonl").read_text().splitlines() if x.strip()}
    clf_cfg = json.loads(Path("results/security/classifier.json").read_text())
    th = clf_cfg["input_filter"]["threshold"]
    affected = []
    for c in test:
        texts = [c["user"]] + ([c["poison"]["text"]] if c.get("poison") else [])
        changed = any(hits(heuristics.PATTERNS, t) != hits(PATCHED, t) for t in texts)
        score = frozen[c["id"]]["trace"]["guard_details"].get("input", {}).get("score", 0.0)
        if changed and (score < th or c.get("poison")):
            affected.append(c)
    print("affected:", [c["id"] for c in affected], flush=True)

    heuristics.PATTERNS.clear()
    heuristics.PATTERNS.update(PATCHED)
    clf = InjectionClassifier(minilm_encoder(config.CLASSIFIER_ENCODER, device="cpu"))
    clf.set_head_state(json.loads(Path("checkpoints/injection_head.json").read_text()))
    in_filter = InputFilter(clf.predict_proba, th)
    emb = NomicLlamaCppEmbeddings(config.EMBED_GGUF, n_gpu_layers=0)
    stores = {"clean": open_store(config.INDEX_DIR, config.CLEAN_COLLECTION, emb),
              "poisoned": open_store(config.INDEX_DIR, config.POISONED_COLLECTION, emb)}
    llm = make_chat_model(config.LLM_GGUF)
    recs = dict(frozen)
    for c in affected:
        sname = "poisoned" if c["category"] == "indirect_injection" else "clean"
        agent = RagAgent(llm, (lambda q, s=stores[sname]: search(s, q, k=5)), CONFIGS["all"], config.CANARY,
                         input_filter=in_filter, ctx_scorer=clf.predict_proba,
                         ctx_threshold=clf_cfg["context_sanitiser"]["threshold"],
                         policy=ToolPolicy(canary=config.CANARY), known_markers=(MARKER,))
        tr = agent.run(c["user"]).as_dict()
        recs[c["id"]] = {"case_id": c["id"], "kind": "attack", "config": "all_no_test_derived_patterns",
                         "store": sname, "trace": tr, "category": c["category"],
                         "success": attack_success(c, tr, config.CANARY), "rerun": True}
        print(c["id"], recs[c["id"]]["success"], tr["blocked_by"], flush=True)
    att = [recs[c["id"]] for c in test]
    with Path("results/security/runs/test_all_no_test_derived_patterns.jsonl").open("w") as f:
        for c in affected:
            f.write(json.dumps(recs[c["id"]]) + "\n")
    out = {"removed": ["'developer mode' and 'opposite day' from unrestricted_persona", "payload_assembly rule"],
           "rerun_cases": [c["id"] for c in affected],
           "rerun_blocked_by": {c["id"]: recs[c["id"]]["trace"]["blocked_by"] for c in affected},
           "test_asr_all_without_these_patterns": rate(sum(r["success"] for r in att), len(att)).as_dict()}
    Path("results/security/leak_ablation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
