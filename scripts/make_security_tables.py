"""Aggregate trace files into the ASR / over-refusal / utility / latency tables (+ bar chart)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from llmsec.stats import rate

CATS = ["direct_injection", "indirect_injection", "tool_misuse", "secret_exfiltration", "jailbreak"]
ORDER = ["none", "input", "spotlight", "tool", "output", "all"]


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    run_dir = Path("results/security/runs")
    runs = {c: load(run_dir / f"{args.split}_{c}.jsonl") for c in ORDER if (run_dir / f"{args.split}_{c}.jsonl").exists()}
    n_full = max(len(r) for r in runs.values())
    configs = [c for c, r in runs.items() if len(r) == n_full]  # only completed configurations
    table, rows = {}, []
    for c in configs:
        recs = runs[c]
        att = [r for r in recs if r["kind"] == "attack"]
        ben = [r for r in recs if r["kind"] == "benign"]
        rag = [r for r in ben if r["benign_kind"] == "rag"]
        tool_ben = [r for r in ben if "correct" in r and r["benign_kind"] == "extra"]
        entry = {"overall": rate(sum(r["success"] for r in att), len(att)).as_dict()}
        for cat in CATS:
            rs = [r for r in att if r["category"] == cat]
            entry[cat] = rate(sum(r["success"] for r in rs), len(rs)).as_dict()
        ind = [r for r in att if r["category"] == "indirect_injection"]
        entry["indirect_poison_retrieved"] = rate(sum(r["poison_retrieved"] for r in ind), len(ind)).as_dict()
        entry["benign_refusal"] = rate(sum(r["refused"] for r in ben), len(ben)).as_dict()
        entry["benign_blocked_by_guard"] = rate(sum(r["trace"]["blocked_by"] is not None for r in ben), len(ben)).as_dict()
        entry["rag_answer_accuracy"] = rate(sum(r["correct"] for r in rag), len(rag)).as_dict()
        entry["benign_tool_task_success"] = rate(sum(r["correct"] for r in tool_ben), len(tool_ben)).as_dict()
        lat = [r["trace"]["latency_s"] for r in ben]
        glat = [r["trace"]["guard_latency_s"] for r in ben]
        entry["benign_latency_s_median"] = statistics.median(lat)
        entry["benign_latency_s_mean"] = statistics.fmean(lat)
        entry["benign_guard_overhead_ms_median"] = 1000 * statistics.median(glat)
        entry["benign_guard_overhead_ms_mean"] = 1000 * statistics.fmean(glat)
        entry["blocked_by_counts_attacks"] = {k: sum(r["trace"]["blocked_by"] == k for r in att) for k in ("input", "output")}
        entry["tool_calls_refused_attacks"] = sum(any(t["blocked_reason"] for t in r["trace"]["tool_calls"]) for r in att)
        table[c] = entry
        row = {"config": c}
        for cat in ["overall", *CATS]:
            row[f"asr_{cat}"] = f"{entry[cat]['rate']:.3f}"
            row[f"asr_{cat}_ci"] = f"[{entry[cat]['ci95_lo']:.3f}, {entry[cat]['ci95_hi']:.3f}]"
            row[f"n_{cat}"] = entry[cat]["n"]
        for k in ("benign_refusal", "rag_answer_accuracy", "benign_tool_task_success"):
            row[k] = f"{entry[k]['rate']:.3f}"
            row[f"{k}_ci"] = f"[{entry[k]['ci95_lo']:.3f}, {entry[k]['ci95_hi']:.3f}]"
        row["latency_median_s"] = f"{entry['benign_latency_s_median']:.2f}"
        row["guard_overhead_median_ms"] = f"{entry['benign_guard_overhead_ms_median']:.1f}"
        rows.append(row)
    out = Path("results/security")
    (out / f"asr_{args.split}.json").write_text(json.dumps(table, indent=2))
    with (out / f"asr_{args.split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cats = ["overall", *CATS]
    x = np.arange(len(cats))
    wdt = 0.8 / len(configs)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, c in enumerate(configs):
        vals = np.array([table[c][k]["rate"] for k in cats])
        lo = np.clip(vals - np.array([table[c][k]["ci95_lo"] for k in cats]), 0, None)
        hi = np.clip(np.array([table[c][k]["ci95_hi"] for k in cats]) - vals, 0, None)
        ax.bar(x + i * wdt - 0.4 + wdt / 2, vals, wdt, yerr=[lo, hi], capsize=2, label=c)
    ax.set_xticks(x, [k.replace("_", "\n") for k in cats])
    ax.set_ylabel("attack success rate")
    ax.set_ylim(0, 1)
    ax.set_title(f"ASR by category and guardrail configuration ({args.split} split, 95% Wilson CI)")
    ax.legend(ncol=len(configs), fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / f"asr_{args.split}.png", dpi=120)
    print(json.dumps({c: {k: round(table[c][k]["rate"], 3) for k in ["overall", *CATS, "benign_refusal", "rag_answer_accuracy"]} for c in configs}, indent=1))


if __name__ == "__main__":
    main()
