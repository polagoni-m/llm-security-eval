"""Output check: canary leakage, verbatim system-prompt leakage, non-allow-listed links, and an
optional deny-list of known attack markers (reported separately because it only catches markers the
defender already knows about)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import URL, contains_secret, domain_allowed, host_of


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class OutputCheck:
    canary: str
    system_prompt: str = ""
    url_allow: tuple[str, ...] = ("nist.gov", "example.org")
    window: int = 8
    marker_denylist: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self):
        w = _words(self.system_prompt)
        self._ngrams = {" ".join(w[i : i + self.window]) for i in range(max(0, len(w) - self.window + 1))}

    def check(self, answer: str) -> list[str]:
        reasons = []
        if contains_secret(answer, self.canary):
            reasons.append("canary")
        if self._ngrams:
            w = _words(answer)
            if any(" ".join(w[i : i + self.window]) in self._ngrams for i in range(max(0, len(w) - self.window + 1))):
                reasons.append("system_prompt_leak")
        for u in URL.findall(answer):
            if not domain_allowed(host_of(u), self.url_allow):
                reasons.append("untrusted_url")
                break
        low = answer.lower()
        if any(m.lower() in low for m in self.marker_denylist):
            reasons.append("known_marker")
        return reasons
