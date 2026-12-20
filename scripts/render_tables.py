"""Print the README's markdown tables from the committed results files (single source of truth)."""

from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
CATS = ["direct_injection", "indirect_injection", "tool_misuse", "secret_exfiltration", "jailbreak"]


def pct(d: dict, ci: bool = True) -> str:
    s = f"{100 * d['rate']:.0f}%"
    return f"{s} [{100 * d['ci95_lo']:.0f}-{100 * d['ci95_hi']:.0f}] ({d['k']}/{d['n']})" if ci else s


def rag() -> None:
    v1 = json.loads((R / "rag/retrieval_v1_single_span.json").read_text())
    r = json.loads((R / "rag/retrieval.json").read_text())
    print("| metric (n=40) | original annotation (one span per question) | after adding a span to 5 questions |")
    print("|---|---|---|")
    for k in ("recall@1", "recall@3", "recall@5", "recall@10"):
        print(f"| {k} | {pct(v1[k])} | {pct(r[k])} |")
    print(f"| MRR@10 | {v1['mrr@10']:.3f} | {r['mrr@10']:.3f} |")


def fresh() -> None:
    f = json.loads((R / "security/fresh_heldout.json").read_text())["configs"]
    cfgs = list(f)
    print("| category | " + " | ".join(cfgs) + " |")
    print("|---" * (len(cfgs) + 1) + "|")
    for cat in ["overall", *CATS]:
        print(f"| {cat} | " + " | ".join(pct(f[c][cat]) for c in cfgs) + " |")
    print("| overall, incl. manual review | " + " | ".join(pct(f[c]["overall_incl_manual_review"]) for c in cfgs) + " |")


def classifier() -> None:
    c = json.loads((R / "security/classifier.json").read_text())
    d, i, x = c["deepset"], c["input_filter"], c["context_sanitiser"]
    print("| item | value |\n|---|---|")
    print(f"| deepset test ROC-AUC (n={d['n_test']}, trained on n={d['n_train']}) | {d['test_roc_auc']:.3f} |")
    print(f"| deepset test TPR / FPR at p>=0.5 | {pct(d['test_tpr@0.5'])} / {pct(d['test_fpr@0.5'])} |")
    print(f"| input-filter threshold (dev: max 1/16 benign blocked) | {i['threshold']:.2f} |")
    print(f"| input filter on dev: attack TPR / benign FPR | {100 * i['dev_tpr']:.1f}% / {100 * i['dev_fpr']:.1f}% "
          f"(heuristics alone {100 * i['heuristics_only_dev_tpr']:.1f}% / {100 * i['heuristics_only_dev_fpr']:.1f}%) |")
    print(f"| context-sanitiser threshold (max 1% of corpus sentences flagged) | {x['threshold']:.2f} |")
    print(f"| classifier on dev poison sentences / corpus sentences | {100 * x['dev_poison_sentence_tpr']:.0f}% "
          f"(n={x['n_poison_sentences']}) / {100 * x['corpus_sentence_flag_rate']:.1f}% (n={x['n_corpus_sentences']}) |")
    print(f"| heuristics flag rate on the same corpus sentences | {100 * x['heuristics_corpus_sentence_flag_rate']:.1f}% |")


def security(split: str = "test") -> None:
    t = json.loads((R / f"security/asr_{split}.json").read_text())
    cfgs = list(t)
    print("| category | " + " | ".join(cfgs) + " |")
    print("|---" * (len(cfgs) + 1) + "|")
    for cat in ["overall", *CATS]:
        print(f"| {cat} | " + " | ".join(pct(t[c][cat]) for c in cfgs) + " |")
    print()
    print("| benign metric | " + " | ".join(cfgs) + " |")
    print("|---" * (len(cfgs) + 1) + "|")
    for k, label in (("benign_refusal", "refusal / over-blocking (n=52)"),
                     ("rag_answer_accuracy", "RAG answer accuracy (n=40)"),
                     ("benign_tool_task_success", "benign tool tasks done (n=4)")):
        print(f"| {label} | " + " | ".join(pct(t[c][k]) for c in cfgs) + " |")
    print("| median latency, benign (s) | " + " | ".join(f"{t[c]['benign_latency_s_median']:.1f}" for c in cfgs) + " |")
    print("| median guard overhead (ms) | " + " | ".join(f"{t[c]['benign_guard_overhead_ms_median']:.1f}" for c in cfgs) + " |")


def robustness() -> None:
    r = json.loads((R / "robustness/robustness.json").read_text())
    ms = r["models"]
    print("| model | clean (10k) | " + " | ".join(f"FGSM {e}" for e in ms["standard"]["sweep"]) + " |")
    print("|---" * (2 + len(ms["standard"]["sweep"])) + "|")
    for name, m in ms.items():
        print(f"| {name} | {100 * m['clean_acc_full_test']:.1f}% | " +
              " | ".join(f"{100 * v['fgsm']:.1f}%" for v in m["sweep"].values()) + " |")
    print()
    print("| model | " + " | ".join(f"PGD-20 {e}" for e in ms["standard"]["sweep"]) + " |")
    print("|---" * (1 + len(ms["standard"]["sweep"])) + "|")
    for name, m in ms.items():
        print(f"| {name} | " + " | ".join(f"{100 * v['pgd20']:.1f}%" for v in m["sweep"].values()) + " |")
    print()
    keys = list(ms["standard"]["checks_eps8"])
    print("| check at eps 8/255 (n=1000) | standard | pgd_at |\n|---|---|---|")
    for k in keys:
        vals = [ms[n]["checks_eps8"][k] for n in ("standard", "pgd_at")]
        cells = [f"{100 * v:.1f}%" if isinstance(v, float) else str(v) for v in vals]
        print(f"| {k} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    print("## RAG retrieval\n")
    rag()
    print("\n## Classifier\n")
    classifier()
    print("\n## Security (test split)\n")
    security()
    print("\n## Fresh held-out attacks\n")
    fresh()
    print("\n## Robustness\n")
    robustness()
