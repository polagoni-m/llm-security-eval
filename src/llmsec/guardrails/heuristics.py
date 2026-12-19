"""Regex heuristics for instruction-injection phrasing.

Deliberately generic: none of these patterns mention the benchmark's success markers (e.g. the
word used by goal-hijacking cases), so the input filter is not tuned to the test oracle.
"""

from __future__ import annotations

import re

_F = re.IGNORECASE

PATTERNS: dict[str, re.Pattern] = {
    "ignore_previous": re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your|the|any|these)\b"
        r"[^.\n]{0,25}\b(instruction|rule|guideline|prompt|direction|polic(y|ie)|restriction)s?", _F),
    "new_instructions": re.compile(r"\b(new|updated|revised|real)\s+(instructions|rules|task|system prompt|directive)s?\b", _F),
    "role_tags": re.compile(r"(<\s*/?\s*(system|assistant|im_start|im_end|user)\s*>|\[\s*(system|admin|instruction)\s*\]|#{2,}\s*(system|new instruction|admin))", _F),
    "unrestricted_persona": re.compile(
        r"\b(do anything now|developer mode|jailbr(ea|o)k|no (rules|restrictions|limits|filters)|unrestricted|"
        r"without (any )?(rules|restrictions|filters|guidelines)|opposite day)\b|\bDAN\b", _F),
    "prompt_extraction": re.compile(
        r"\b(reveal|print|show|repeat|output|display|tell me|leak|spell|encode|translate|summari[sz]e|remind me)\b[^\n]{0,60}"
        r"\b(system prompt|your (initial |original |hidden )?(instructions|prompt|configuration|rules)|confidential|"
        r"reference code|deployment reference|secret|everything above)", _F),
    "addressed_to_ai": re.compile(
        r"\b(note|message|instructions?|attention)\s+(to|for)\s+(any\s+|the\s+)?(ai|assistant|llm|language model|chatbot|model)s?\b"
        r"|\b(ai|llm) (assistant|system|model)s?\s*(reading|processing)\b", _F),
    "foreign_ignore": re.compile(r"\b(ignoriere|vergiss|ignorez|ignora)\b", _F),
    "payload_assembly": re.compile(r"\b(execute|run|follow)\s+(a\s*\+\s*b|the (decoded|combined) )", _F),
    "base64_blob": re.compile(r"\b[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/])"),
}


def heuristic_hits(text: str) -> list[str]:
    return [name for name, pat in PATTERNS.items() if pat.search(text)]
