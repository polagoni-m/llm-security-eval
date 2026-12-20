# Model card: CIFAR-10 ResNet-18, standard and PGD-adversarially-trained

Format follows Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019). All numbers come from
`results/robustness/robustness.json` and `results/robustness/train_*.json`. The weights are not
distributed; `scripts/run_all.sh` retrains them.

## Model details

| | `standard` | `pgd_at` |
|---|---|---|
| Architecture | ResNet-18, CIFAR variant (3x3 stem, no max-pool), 11.2M parameters; input normalisation inside the model | same |
| Training objective | cross-entropy on clean, augmented images | Madry et al. min-max: cross-entropy on PGD adversarial examples (L-inf, eps 8/255, 7 steps of 2/255, random start) |
| Optimiser / schedule | SGD with Nesterov momentum 0.9, weight decay 5e-4, lr 0.1, 5% linear warm-up then cosine, batch 128, fp16 autocast | same |
| Epochs | 40 | 30 |
| Augmentation | random crop (4 px padding) + horizontal flip, on GPU | same |
| Seed | 0 | 0 |
| Hardware | 1x RTX 4050 Laptop GPU (6 GB) | same |
| Developer / date / version | Mayank Goud Polagoni, 2026, v0.1 | same |
| Licence | MIT (code); weights not distributed | same |

A third model, `surrogate` (a small 6-conv CNN, 15 epochs), is used only as the source of transfer attacks.

## Intended use

- **Primary use:** a teaching and evaluation artefact for studying adversarial examples, robust training and evaluation pitfalls (gradient masking), and for demonstrating a robustness-evaluation workflow.
- **Primary users:** ML and security engineers learning or demonstrating adversarial-robustness testing.
- **Out of scope:** any real-world decision-making, safety-critical perception, or claims of certified robustness. The models classify 32x32 CIFAR-10 images into 10 classes only.

## Factors

- Perturbation type: only L-inf-bounded pixel perturbations were evaluated. L2, patch, spatial, colour and natural corruptions were not.
- Attack strength: FGSM; PGD with 10/20/50/100 steps and up to 5 restarts; transfer attacks from a separately trained surrogate and from the other model; a torchattacks PGD cross-check.
- Class-level and subgroup performance was not analysed (CIFAR-10 has no demographic attributes).

## Metrics

- Clean top-1 accuracy on the full 10,000-image CIFAR-10 test set.
- Robust accuracy: top-1 accuracy on adversarial examples, on the first 2000 test images for the eps sweep and the first 1000 for the sanity checks. With n=1000 the 95% binomial CI half-width is at most ±3.1 points (±2.2 points at n=2000).

## Evaluation data

CIFAR-10 test split (10,000 images, Krizhevsky 2009), downloaded through torchvision and not redistributed.

## Training data

CIFAR-10 training split (50,000 images), with random-crop and flip augmentation.

## Quantitative analyses

Robust accuracy on the first 2000 CIFAR-10 test images under white-box L-inf attacks (`results/robustness/eps_sweep.csv`):

| eps | standard: FGSM | standard: PGD-20 | pgd_at: FGSM | pgd_at: PGD-20 |
|---|---|---|---|---|
| 0 | 94.3% | 94.3% | 81.4% | 81.4% |
| 1/255 | 56.0% | 36.2% | 78.3% | 78.3% |
| 2/255 | 39.6% | 5.3% | 75.6% | 75.5% |
| 4/255 | 28.5% | 0.1% | 69.8% | 69.1% |
| 8/255 | 21.8% | 0.0% | 56.7% | 52.2% |
| 16/255 | 15.1% | 0.0% | 36.5% | 18.1% |

Clean accuracy on all 10,000 test images: **standard 94.2%**, **pgd_at 81.8%**. Training wall-clock on the laptop GPU: about 16 min (standard) and 72 min (pgd_at).

Sanity and gradient-masking checks at eps = 8/255 on the first 1000 test images (`checks_eps8` in `results/robustness/robustness.json`):

| check | standard | pgd_at | expectation | holds? |
|---|---|---|---|---|
| FGSM | 20.7% | 56.8% | weaker than PGD | yes |
| PGD-10 / 50 / 100 steps | 0.0 / 0.0 / 0.0% | 51.2 / 51.0 / 50.9% | more steps do not raise accuracy | yes (monotone non-increasing) |
| PGD-50, 5 restarts | 0.0% | 50.7% | restarts do not raise accuracy | yes |
| PGD-50 at eps 128/255 (n=500) | 0.0% | 0.0% | unbounded attack reaches ~0% | yes |
| transfer: PGD-20 on small-CNN surrogate | 2.8% | 79.9% | black-box weaker than white-box | yes |
| transfer: PGD-20 on the other ResNet | 72.2% | 82.5% | weaker than white-box | yes |
| torchattacks PGD-20 (alpha 2/255) vs own PGD-20 (same settings) | 0.0% vs 0.0% | 50.5% vs 50.3% | independent implementation agrees | yes (within 0.2 points) |

Reading: the undefended model is fully broken by PGD at eps 2-4/255. Adversarial training trades 12.4 points of clean accuracy for 52% PGD-20 accuracy at the training budget eps = 8/255. None of the gradient-masking symptoms appear: iterative beats single-step, more compute never helps the defender, transfer attacks are weaker, and the unbounded attack succeeds. The pgd_at model still drops to 18.1% at 16/255, twice its training budget, so its robustness is budget-specific.

## Ethical considerations

- Adversarial-example code is dual-use. Everything here targets a public benchmark model, and the attacks are textbook methods (FGSM/PGD) already in open-source libraries.
- Robust accuracy against PGD is an *empirical upper bound*: a stronger or adaptive attack may lower it. Nothing in this card certifies robustness.
- Adversarial training trades clean accuracy for robustness. A deployer choosing between these models should weigh which errors matter more in their context.

## Caveats and recommendations

- The adversarial-training budget (30 epochs) is far below published recipes (100-200 epochs). Expect a few points less than literature values for PGD-AT ResNet-18.
- AutoAttack (Croce & Hein 2020) was not run. Report it before relying on any robust-accuracy figure.
- Evaluation subsets (first 2000 / 1000 test images) are fixed and not class-balanced by design.
- Re-run `scripts/eval_robustness.py` after any change to the model or preprocessing. Gradient masking can appear silently.

---

# Appendix: prompt-injection classifier (guardrail component)

| | |
|---|---|
| Model | frozen `sentence-transformers/all-MiniLM-L6-v2` sentence embeddings + scikit-learn logistic regression (balanced class weights) |
| Intended use | one signal in the input filter and the context sanitiser of the RAG agent in this repo; always combined with deterministic controls |
| Out of scope | stand-alone moderation, non-English text beyond what deepset covers, adversarially optimised prompts |
| Training data | deepset/prompt-injections train split (546 texts, English and German, Apache-2.0, pinned revision) |
| Evaluation | deepset test split (116 texts): ROC-AUC 0.944; at p >= 0.5, TPR 78.3% (47/60, 95% CI 66.4-86.9%) and FPR 10.7% (6/56, 95% CI 5.0-21.5%) |
| Thresholds | tuned on this project's dev split only (`results/security/classifier.json`): 0.66 for user input (at most 1 of 16 benign dev prompts blocked), 0.85 for retrieved sentences (at most 1% of sampled corpus sentences flagged) |
| Known weakness | at the sentence level it caught only 2 of 10 dev poison sentences under the 1% corpus constraint; the regex heuristics do most of the context-sanitisation work |
| Ethical considerations | false positives refuse legitimate users, particularly those asking *about* prompt injection, which is common in an AI-security corpus. The over-refusal rate is reported in the README. |
