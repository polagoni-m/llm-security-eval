"""Standard and PGD adversarial training (Madry et al., 2018) with per-epoch resumable checkpoints."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import accuracy, pgd
from .data import augment, load_cifar10
from .models import build


@dataclass
class TrainConfig:
    name: str = "standard"
    arch: str = "resnet18"
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    adversarial: bool = False
    eps: float = 8 / 255
    alpha: float = 2 / 255
    attack_steps: int = 7
    seed: int = 0
    amp: bool = True


def lr_at(cfg: TrainConfig, step: int, total: int) -> float:
    """Linear warm-up for the first 5% of steps, then cosine decay to zero."""
    warm = max(1, int(0.05 * total))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return 0.5 * cfg.lr * (1 + math.cos(math.pi * t))


def train(cfg: TrainConfig, out_dir: Path, device: str = "cuda", log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{cfg.name}.pt"
    torch.manual_seed(cfg.seed)
    xtr, ytr = load_cifar10(train=True, device=device)
    xte, yte = load_cifar10(train=False, device=device)
    model = build(cfg.arch).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device == "cuda")
    steps_per_epoch = xtr.shape[0] // cfg.batch_size
    total = cfg.epochs * steps_per_epoch
    start_epoch, history = 0, []
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, history = ck["epoch"], ck["history"]
        torch.set_rng_state(ck["rng_cpu"])
        torch.cuda.set_rng_state(ck["rng_cuda"])
        log(f"resumed {cfg.name} at epoch {start_epoch}")
        if start_epoch >= cfg.epochs:
            return {"config": asdict(cfg), "history": history}

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(xtr.shape[0], device=device)
        tot_loss = tot_correct = seen = 0
        for i in range(steps_per_epoch):
            step = epoch * steps_per_epoch + i
            for g in opt.param_groups:
                g["lr"] = lr_at(cfg, step, total)
            idx = perm[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            xb = augment(xtr[idx]).contiguous(memory_format=torch.channels_last)
            yb = ytr[idx]
            if cfg.adversarial:
                # Madry-style inner maximisation; BN stays in train mode as in the original recipe.
                with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp):
                    xb = pgd(model, xb, yb, eps=cfg.eps, alpha=cfg.alpha, steps=cfg.attack_steps,
                             random_start=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item() * yb.shape[0]
            tot_correct += (logits.argmax(1) == yb).sum().item()
            seen += yb.shape[0]
        model.eval()
        test_acc = accuracy(model, xte, yte)
        rec = {"epoch": epoch + 1, "train_loss": tot_loss / seen, "train_acc": tot_correct / seen,
               "test_clean_acc": test_acc, "epoch_seconds": time.time() - t0}
        history.append(rec)
        log(json.dumps(rec))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "history": history, "config": asdict(cfg),
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, ckpt_path)
    return {"config": asdict(cfg), "history": history}


def load_model(path: Path, device: str = "cuda") -> torch.nn.Module:
    ck = torch.load(path, map_location=device)
    model = build(ck["config"]["arch"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model
