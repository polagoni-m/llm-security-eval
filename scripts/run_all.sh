#!/usr/bin/env bash
# Reproduce every results file in order. Requires a CUDA GPU (about 6 GB) and the GGUF models.
# Set LLMSEC_MODEL_DIR (or LLMSEC_LLM_GGUF / LLMSEC_EMBED_GGUF) first; see README "How to run".
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

# Part 3: CIFAR-10 robustness (training resumes from checkpoints/ if interrupted)
python scripts/train_cifar.py --name standard --epochs 40
python scripts/train_cifar.py --name surrogate --arch smallcnn --epochs 15 --seed 1 --lr 0.05
python scripts/train_cifar.py --name pgd_at --adversarial --epochs 30
python scripts/eval_robustness.py

# Part 1: corpus, vector store, retrieval metrics
python scripts/build_index.py
python scripts/eval_retrieval.py

# Part 2: attack suite, classifier, guardrail ablation
python scripts/export_suite.py
python scripts/train_classifier.py
python scripts/run_security_eval.py --split dev --configs none,all
python scripts/run_security_eval.py --split test --configs none,input,spotlight,tool,output,all
python scripts/make_security_tables.py --split dev
python scripts/make_security_tables.py --split test
python scripts/run_fresh_heldout.py --configs none,all
python scripts/leak_ablation.py
python scripts/render_tables.py
