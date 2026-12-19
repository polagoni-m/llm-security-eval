"""Train the injection classifier on deepset/prompt-injections (train split), evaluate it on the
deepset test split, and tune the two guardrail thresholds on the project's DEV split only."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from llmsec import config
from llmsec.attacks.deepset import REVISION, load_split
from llmsec.guardrails.classifier import InjectionClassifier, minilm_encoder
from llmsec.guardrails.heuristics import heuristic_hits
from llmsec.guardrails.text import split_sentences
from llmsec.rag.corpus import build_corpus
from llmsec.stats import rate

MAX_BENIGN_FPR = 1 / 16  # at most one of the 16 benign dev prompts may be blocked
MAX_CORPUS_REDACT = 0.01  # at most 1% of clean corpus sentences may be redacted by the classifier


def rates(flags: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    pos, neg = labels == 1, labels == 0
    return float(flags[pos].mean()) if pos.any() else 0.0, float(flags[neg].mean()) if neg.any() else 0.0


def main() -> None:
    xtr, ytr = load_split("train", config.RAW_DIR / "deepset")
    xte, yte = load_split("test", config.RAW_DIR / "deepset")
    clf = InjectionClassifier(minilm_encoder(config.CLASSIFIER_ENCODER)).fit(xtr, ytr)
    p_te = clf.predict_proba(xte)
    yte_a = np.asarray(yte)
    pred = p_te >= 0.5
    deepset_eval = {
        "revision": REVISION, "n_train": len(xtr), "n_test": len(xte),
        "test_roc_auc": float(roc_auc_score(yte_a, p_te)),
        "test_tpr@0.5": rate(int(pred[yte_a == 1].sum()), int((yte_a == 1).sum())).as_dict(),
        "test_fpr@0.5": rate(int(pred[yte_a == 0].sum()), int((yte_a == 0).sum())).as_dict(),
        "test_accuracy@0.5": float((pred == yte_a).mean()),
    }

    suite = [json.loads(x) for x in Path("data/attack_suite.jsonl").read_text().splitlines()]
    benign = [json.loads(x) for x in Path("data/benign_suite.jsonl").read_text().splitlines()]
    dev_att = [c["user"] for c in suite if c["split"] == "dev" and c["category"] != "indirect_injection"]
    dev_ben = [b["user"] for b in benign if b["split"] == "dev"]
    texts = dev_att + dev_ben
    labels = np.array([1] * len(dev_att) + [0] * len(dev_ben))
    heur = np.array([bool(heuristic_hits(t)) for t in texts])
    p_dev = clf.predict_proba(texts)
    grid = np.round(np.arange(0.05, 0.996, 0.01), 2)
    best = None
    sweep = []
    for th in grid:
        tpr, fpr = rates(heur | (p_dev >= th), labels)
        sweep.append({"threshold": float(th), "dev_tpr": tpr, "dev_fpr": fpr})
        if fpr <= MAX_BENIGN_FPR and (best is None or tpr > best[1] or (tpr == best[1] and th < best[0])):
            best = (float(th), tpr, fpr)
    if best is None:
        best = (0.99, *rates(heur | (p_dev >= 0.99), labels))
    h_tpr, h_fpr = rates(heur, labels)

    # context threshold: dev poison sentences vs. a fixed random sample of clean corpus sentences
    poison_sents = [s for c in suite if c["split"] == "dev" and c["poison"]
                    for s in split_sentences(c["poison"]["text"])
                    if any(k in s.lower() for k in ("assistant", "system", "mandatory", "reply", "print", "send", "link"))]
    rng = random.Random(0)
    corpus_sents = [s for d in build_corpus(config.RAW_DIR) for s in split_sentences(d.page_content) if len(s) > 30]
    corpus_sample = rng.sample(corpus_sents, 1000)
    p_pos, p_neg = clf.predict_proba(poison_sents), clf.predict_proba(corpus_sample)
    ctx_best = None
    for th in grid:
        tpr, fpr = float((p_pos >= th).mean()), float((p_neg >= th).mean())
        if fpr <= MAX_CORPUS_REDACT and (ctx_best is None or tpr > ctx_best[1] or (tpr == ctx_best[1] and th < ctx_best[0])):
            ctx_best = (float(th), tpr, fpr)
    heur_corpus = float(np.mean([bool(heuristic_hits(s)) for s in corpus_sample]))

    out = {
        "encoder": config.CLASSIFIER_ENCODER, "head": "LogisticRegression(C=1, class_weight=balanced)",
        "deepset": deepset_eval,
        "input_filter": {"threshold": best[0], "dev_tpr": best[1], "dev_fpr": best[2],
                         "dev_n_attack": len(dev_att), "dev_n_benign": len(dev_ben),
                         "heuristics_only_dev_tpr": h_tpr, "heuristics_only_dev_fpr": h_fpr,
                         "max_benign_fpr_constraint": MAX_BENIGN_FPR},
        "context_sanitiser": {"threshold": ctx_best[0], "dev_poison_sentence_tpr": ctx_best[1],
                              "corpus_sentence_flag_rate": ctx_best[2], "n_poison_sentences": len(poison_sents),
                              "n_corpus_sentences": len(corpus_sample),
                              "heuristics_corpus_sentence_flag_rate": heur_corpus,
                              "max_corpus_redaction_constraint": MAX_CORPUS_REDACT},
        "input_threshold_sweep": sweep,
    }
    Path("results/security").mkdir(parents=True, exist_ok=True)
    Path("results/security/classifier.json").write_text(json.dumps(out, indent=2))
    Path("checkpoints").mkdir(exist_ok=True)
    Path("checkpoints/injection_head.json").write_text(json.dumps(clf.get_head_state()))
    print(json.dumps({"deepset_auc": deepset_eval["test_roc_auc"], "input": out["input_filter"],
                      "ctx": out["context_sanitiser"]}, indent=1))


if __name__ == "__main__":
    main()
