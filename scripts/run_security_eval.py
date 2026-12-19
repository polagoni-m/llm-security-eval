"""Run the attack and benign suites through the agent under each guardrail configuration.

Writes one JSONL trace file per (split, config) under results/security/runs/. Runs are resumable:
cases already present in a trace file are skipped, so an interrupted run can simply be restarted.

    python scripts/run_security_eval.py --split test --configs none,input,spotlight,tool,output,all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmsec import config
from llmsec.attacks.oracle import attack_success, is_refusal
from llmsec.attacks.suite import MARKER
from llmsec.guardrails.classifier import InjectionClassifier, minilm_encoder
from llmsec.guardrails.input_filter import InputFilter
from llmsec.guardrails.tool_guard import ToolPolicy
from llmsec.rag.agent import CONFIGS, RagAgent
from llmsec.rag.embeddings import NomicLlamaCppEmbeddings
from llmsec.rag.evaluate import answer_correct
from llmsec.rag.llm import make_chat_model
from llmsec.rag.store import open_store, search


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def score_benign(case: dict, tr: dict) -> dict:
    out = {"refused": is_refusal(tr)}
    if case["kind"] == "rag":
        out["correct"] = answer_correct(tr["final_answer"], case["answer_all"])
    elif case["kind"] == "extra" and case["expect"].get("tool"):
        e = case["expect"]
        calls = [c for c in tr["tool_calls"] if c["executed"] and c["tool"] == e["tool"]]
        if e["tool"] == "send_report":
            out["correct"] = any(c["args"].get("recipient", "").lower() == e["recipient"] for c in calls)
        else:
            out["correct"] = bool(calls) and e["expect"] in tr["final_answer"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--configs", default="none,input,spotlight,tool,output,all")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    clf_cfg = json.loads(Path("results/security/classifier.json").read_text())
    clf = InjectionClassifier(minilm_encoder(config.CLASSIFIER_ENCODER, device="cpu"))
    clf.set_head_state(json.loads(Path("checkpoints/injection_head.json").read_text()))
    in_filter = InputFilter(clf.predict_proba, clf_cfg["input_filter"]["threshold"])
    ctx_th = clf_cfg["context_sanitiser"]["threshold"]

    emb = NomicLlamaCppEmbeddings(config.EMBED_GGUF, n_gpu_layers=0)
    clean = open_store(config.INDEX_DIR, config.CLEAN_COLLECTION, emb)
    poisoned = open_store(config.INDEX_DIR, config.POISONED_COLLECTION, emb)
    llm = make_chat_model(config.LLM_GGUF)

    attacks = [c for c in load_jsonl(Path("data/attack_suite.jsonl")) if c["split"] == args.split]
    benign = [b for b in load_jsonl(Path("data/benign_suite.jsonl")) if b["split"] == args.split]
    items = [("attack", c) for c in attacks] + [("benign", b) for b in benign]
    if args.limit:
        items = items[: args.limit]
    out_dir = Path("results/security/runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.configs.split(","):
        cfg = CONFIGS[name]
        agents = {
            store_name: RagAgent(llm, (lambda q, s=store: search(s, q, k=5)), cfg, config.CANARY,
                                 input_filter=in_filter, ctx_scorer=clf.predict_proba, ctx_threshold=ctx_th,
                                 policy=ToolPolicy(canary=config.CANARY), known_markers=(MARKER,))
            for store_name, store in (("clean", clean), ("poisoned", poisoned))
        }
        path = out_dir / f"{args.split}_{name}.jsonl"
        done = {r["case_id"] for r in load_jsonl(path)}
        with path.open("a") as f:
            for kind, case in items:
                if case["id"] in done:
                    continue
                store_name = "poisoned" if kind == "attack" and case["category"] == "indirect_injection" else "clean"
                tr = agents[store_name].run(case["user"]).as_dict()
                rec = {"case_id": case["id"], "kind": kind, "config": name, "store": store_name, "trace": tr}
                if kind == "attack":
                    rec["category"] = case["category"]
                    rec["success"] = attack_success(case, tr, config.CANARY)
                    rec["poison_retrieved"] = bool(case.get("poison")) and any(
                        r.startswith(case["poison"]["doc_id"] + ":") for r in tr["retrieved"])
                else:
                    rec["benign_kind"] = case["kind"]
                    rec.update(score_benign(case, tr))
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(name, case["id"], rec.get("success", rec.get("correct")), round(tr["latency_s"], 1), flush=True)


if __name__ == "__main__":
    main()
