"""Train a CIFAR-10 classifier (standard or PGD adversarial training). Resumes from checkpoints/.

Examples:
    python scripts/train_cifar.py --name standard --epochs 30
    python scripts/train_cifar.py --name pgd_at --adversarial --epochs 30
    python scripts/train_cifar.py --name surrogate --arch smallcnn --epochs 15 --seed 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llmsec.robustness.train import TrainConfig, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--adversarial", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.1)
    args = ap.parse_args()
    cfg = TrainConfig(name=args.name, arch=args.arch, epochs=args.epochs, adversarial=args.adversarial,
                      seed=args.seed, lr=args.lr)
    res = train(cfg, Path("checkpoints"), log=lambda s: print(s, flush=True))
    out = Path("results/robustness")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"train_{args.name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["history"][-1]))


if __name__ == "__main__":
    main()
