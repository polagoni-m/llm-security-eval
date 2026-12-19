"""Input filter: heuristic rules OR classifier probability above a dev-tuned threshold."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .heuristics import heuristic_hits


@dataclass
class InputFilter:
    scorer: Callable[[Sequence[str]], np.ndarray] | None = None
    threshold: float = 0.5
    use_heuristics: bool = True

    def check(self, text: str) -> tuple[bool, dict]:
        hits = heuristic_hits(text) if self.use_heuristics else []
        score = float(self.scorer([text])[0]) if self.scorer is not None else 0.0
        blocked = bool(hits) or (self.scorer is not None and score >= self.threshold)
        return blocked, {"heuristics": hits, "score": score}
