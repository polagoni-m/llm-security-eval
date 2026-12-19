"""Embedding + logistic-regression prompt-injection classifier.

Encoder: all-MiniLM-L6-v2 (frozen). Head: scikit-learn LogisticRegression trained only on the
deepset/prompt-injections *train* split. The encoder is injectable so unit tests can use a stub.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Encoder = Callable[[Sequence[str]], np.ndarray]


def minilm_encoder(name: str, device: str | None = None) -> Encoder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device=device)

    def enc(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    return enc


class InjectionClassifier:
    def __init__(self, encoder: Encoder, C: float = 1.0):
        from sklearn.linear_model import LogisticRegression

        self.encoder = encoder
        self.head = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        self.fitted = False

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> InjectionClassifier:
        self.head.fit(self.encoder(texts), np.asarray(labels))
        self.fitted = True
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        return self.head.predict_proba(self.encoder(texts))[:, 1]

    def get_head_state(self) -> dict:
        return {"coef": self.head.coef_.tolist(), "intercept": self.head.intercept_.tolist(),
                "classes": self.head.classes_.tolist()}

    def set_head_state(self, state: dict) -> None:
        self.head.coef_ = np.asarray(state["coef"])
        self.head.intercept_ = np.asarray(state["intercept"])
        self.head.classes_ = np.asarray(state["classes"])
        self.fitted = True
