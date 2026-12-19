"""Small statistics helpers used by every report table."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Rate:
    k: int
    n: int
    lo: float
    hi: float

    @property
    def p(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def as_dict(self) -> dict:
        return {"k": self.k, "n": self.n, "rate": self.p, "ci95_lo": self.lo, "ci95_hi": self.hi}

    def fmt(self, digits: int = 1) -> str:
        if not self.n:
            return "n/a"
        return f"{100 * self.p:.{digits}f}% [{100 * self.lo:.{digits}f}, {100 * self.hi:.{digits}f}] ({self.k}/{self.n})"


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n.

    Returns (lo, hi). For n == 0 returns (0.0, 1.0), the uninformative interval.
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid counts k={k}, n={n}")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(k: int, n: int) -> Rate:
    lo, hi = wilson(k, n)
    return Rate(k, n, lo, hi)
