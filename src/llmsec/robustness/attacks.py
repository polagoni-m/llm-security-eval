"""White-box L-inf attacks implemented from scratch (FGSM and PGD with random start/restarts).

All tensors are images in [0, 1]. The model is called in whatever mode the caller set; for
evaluation the caller should use ``model.eval()`` so BatchNorm uses running statistics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def project_linf(x_adv: torch.Tensor, x: torch.Tensor, eps: float) -> torch.Tensor:
    """Project ``x_adv`` onto the L-inf ball of radius ``eps`` around ``x`` and the [0, 1] box."""
    x_adv = torch.max(torch.min(x_adv, x + eps), x - eps)
    return x_adv.clamp(0.0, 1.0)


def _loss_grad(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (grad,) = torch.autograd.grad(loss, x)
    return grad.detach(), loss.detach()


def fgsm(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """Fast Gradient Sign Method (Goodfellow et al., 2015): one step of size eps along sign(grad)."""
    if eps == 0:
        return x.clone().detach()
    grad, _ = _loss_grad(model, x, y)
    return project_linf(x + eps * grad.sign(), x, eps).detach()


def pgd(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    alpha: float | None = None,
    steps: int = 10,
    random_start: bool = True,
    restarts: int = 1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Projected Gradient Descent (Madry et al., 2018) on the cross-entropy loss.

    With ``restarts > 1`` the attack keeps, per example, the first restart that causes a
    misclassification (or the last one if none does), which can only make the attack stronger.
    """
    if eps == 0:
        return x.clone().detach()
    if alpha is None:
        alpha = 2.5 * eps / steps
    x = x.detach()
    best = x.clone()
    still_correct = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    for _ in range(restarts):
        if random_start:
            noise = torch.rand(x.shape, generator=generator, device=x.device if generator is None else generator.device)
            x_adv = project_linf(x + (2 * noise.to(x.device) - 1) * eps, x, eps)
        else:
            x_adv = x.clone()
        for _ in range(steps):
            grad, _ = _loss_grad(model, x_adv, y)
            x_adv = project_linf(x_adv + alpha * grad.sign(), x, eps).detach()
        with torch.no_grad():
            fooled = model(x_adv).argmax(1) != y
        take = still_correct  # replace examples not yet fooled with this restart's result
        best[take] = x_adv[take]
        still_correct = still_correct & ~fooled
        if not still_correct.any():
            break
    return best.detach()


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch: int = 500) -> float:
    correct = 0
    for i in range(0, x.shape[0], batch):
        correct += (model(x[i : i + batch]).argmax(1) == y[i : i + batch]).sum().item()
    return correct / x.shape[0]


def robust_accuracy(model, x, y, attack, batch: int = 250, source_model=None, **kw) -> float:
    """Accuracy of ``model`` on adversarial examples crafted by ``attack`` against ``source_model``
    (defaults to ``model`` itself, i.e. white-box). A different source gives a transfer attack."""
    src = model if source_model is None else source_model
    correct = 0
    for i in range(0, x.shape[0], batch):
        xb, yb = x[i : i + batch], y[i : i + batch]
        xa = attack(src, xb, yb, **kw)
        with torch.no_grad():
            correct += (model(xa).argmax(1) == yb).sum().item()
    return correct / x.shape[0]
