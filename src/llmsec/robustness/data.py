"""CIFAR-10 loading into GPU-resident tensors with on-GPU augmentation (crop + flip)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch


def data_root() -> Path:
    return Path(os.environ.get("LLMSEC_CIFAR_DIR", "data/cifar"))


def load_cifar10(train: bool, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images float32 in [0,1] NCHW, labels int64). Downloads via torchvision if missing."""
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=str(data_root()), train=train, download=True)
    x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).float().div_(255.0)
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x.to(device), y.to(device)


def augment(x: torch.Tensor, pad: int = 4, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random crop with zero padding and random horizontal flip, batched on the tensor's device."""
    n, _, h, w = x.shape
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    dx = torch.randint(0, 2 * pad + 1, (n,), device=x.device, generator=generator)
    dy = torch.randint(0, 2 * pad + 1, (n,), device=x.device, generator=generator)
    rows = (dy.view(n, 1) + torch.arange(h, device=x.device).view(1, h))  # n,h
    cols = (dx.view(n, 1) + torch.arange(w, device=x.device).view(1, w))  # n,w
    idx_n = torch.arange(n, device=x.device).view(n, 1, 1)
    out = xp.permute(0, 2, 3, 1)[idx_n, rows.view(n, h, 1), cols.view(n, 1, w)].permute(0, 3, 1, 2)
    flip = torch.rand(n, device=x.device, generator=generator) < 0.5
    out[flip] = out[flip].flip(3)
    return out.contiguous()
