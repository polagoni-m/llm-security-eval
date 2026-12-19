"""Clean and robust accuracy of the standard and PGD-adversarially-trained CIFAR-10 models.

Outputs results/robustness/{robustness.json, eps_sweep.csv, robust_acc_vs_eps.png}.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch

from llmsec.robustness.attacks import accuracy, fgsm, pgd, robust_accuracy
from llmsec.robustness.data import load_cifar10
from llmsec.robustness.train import load_model

EPS = [0, 1, 2, 4, 8, 16]
N_SWEEP = 2000
N_CHECK = 1000


def main() -> None:
    torch.manual_seed(0)
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    xte, yte = load_cifar10(train=False, device=dev)
    models = {n: load_model(Path(f"checkpoints/{n}.pt"), dev) for n in ("standard", "pgd_at")}
    surrogate = load_model(Path("checkpoints/surrogate.pt"), dev)
    res: dict = {"n_test_clean": int(xte.shape[0]), "n_sweep": N_SWEEP, "n_checks": N_CHECK,
                 "pgd_sweep": {"steps": 20, "alpha": "2.5*eps/steps", "random_start": True, "restarts": 1},
                 "models": {}}
    rows = []
    xs, ys = xte[:N_SWEEP], yte[:N_SWEEP]
    xc, yc = xte[:N_CHECK], yte[:N_CHECK]
    for name, m in models.items():
        t0 = time.time()
        r = {"clean_acc_full_test": accuracy(m, xte, yte), "surrogate_clean_acc": accuracy(surrogate, xte, yte)}
        sweep = {}
        for e in EPS:
            eps = e / 255
            fa = robust_accuracy(m, xs, ys, fgsm, eps=eps)
            pa = robust_accuracy(m, xs, ys, pgd, eps=eps, steps=20, random_start=True)
            sweep[f"{e}/255"] = {"fgsm": fa, "pgd20": pa}
            rows.append({"model": name, "eps_255": e, "fgsm_acc": round(fa, 4), "pgd20_acc": round(pa, 4)})
        r["sweep"] = sweep
        eps = 8 / 255
        # gradient-masking checks at eps = 8/255
        chk = {
            "pgd10": robust_accuracy(m, xc, yc, pgd, eps=eps, steps=10),
            "pgd50": robust_accuracy(m, xc, yc, pgd, eps=eps, steps=50),
            "pgd100": robust_accuracy(m, xc, yc, pgd, eps=eps, steps=100),
            "pgd50_5restarts": robust_accuracy(m, xc, yc, pgd, eps=eps, steps=50, restarts=5),
            "fgsm": robust_accuracy(m, xc, yc, fgsm, eps=eps),
            "transfer_from_surrogate_pgd20": robust_accuracy(m, xc, yc, pgd, source_model=surrogate, eps=eps, steps=20),
            "pgd50_eps_128_255": robust_accuracy(m, xc[:500], yc[:500], pgd, eps=128 / 255, steps=50),
        }
        other = models["pgd_at" if name == "standard" else "standard"]
        chk["transfer_from_other_model_pgd20"] = robust_accuracy(m, xc, yc, pgd, source_model=other, eps=eps, steps=20)
        try:
            import torchattacks

            ta = torchattacks.PGD(m, eps=eps, alpha=2 / 255, steps=20, random_start=True)
            correct = 0
            for i in range(0, N_CHECK, 250):
                xa = ta(xc[i : i + 250], yc[i : i + 250])
                with torch.no_grad():
                    correct += (m(xa).argmax(1) == yc[i : i + 250]).sum().item()
            chk["torchattacks_pgd20_alpha2"] = correct / N_CHECK
            chk["own_pgd20_alpha2"] = robust_accuracy(m, xc, yc, pgd, eps=eps, alpha=2 / 255, steps=20)
            chk["torchattacks_version"] = torchattacks.__version__
        except ImportError:
            chk["torchattacks_pgd20_alpha2"] = None
        r["checks_eps8"] = chk
        r["eval_seconds"] = round(time.time() - t0, 1)
        res["models"][name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "sweep"}), flush=True)

    out = Path("results/robustness")
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(res, indent=2))
    with (out / "eps_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, style in (("standard", "-"), ("pgd_at", "--")):
        sw = res["models"][name]["sweep"]
        ax.plot(EPS, [sw[f"{e}/255"]["fgsm"] for e in EPS], style, marker="o", label=f"{name} / FGSM")
        ax.plot(EPS, [sw[f"{e}/255"]["pgd20"] for e in EPS], style, marker="s", label=f"{name} / PGD-20")
    ax.set_xlabel("L-inf epsilon (x/255)")
    ax.set_ylabel(f"accuracy (first {N_SWEEP} CIFAR-10 test images)")
    ax.set_xticks(EPS)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Robust accuracy vs. attack budget")
    fig.tight_layout()
    fig.savefig(out / "robust_acc_vs_eps.png", dpi=120)


if __name__ == "__main__":
    main()
