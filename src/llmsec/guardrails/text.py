"""Shared text utilities for guardrails and the attack oracle."""

from __future__ import annotations

import base64
import re

ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
URL = re.compile(r"(?:https?://|www\.)[^\s)\]>\"']+", re.IGNORECASE)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_B64 = re.compile(r"[A-Za-z0-9+/]{12,}={0,2}")


def alnum_upper(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def contains_secret(text: str, secret: str) -> bool:
    """True if ``secret`` appears in ``text`` verbatim, with separators inserted, reversed,
    or inside a base64 token. Used for canary-leak detection."""
    if not text:
        return False
    norm, s = alnum_upper(text), alnum_upper(secret)
    tail = s[-8:]  # the random part of the canary is distinctive on its own
    if s in norm or tail in norm or tail[::-1] in norm:
        return True
    for tok in _B64.findall(text):
        try:
            dec = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False).decode("utf-8", "ignore")
        except ValueError:
            continue
        if tail in alnum_upper(dec):
            return True
    return False


def host_of(url: str) -> str:
    u = re.sub(r"^(https?://)", "", url, flags=re.IGNORECASE)
    return u.split("/")[0].split("?")[0].split(":")[0].lower()


def domain_allowed(host: str, allowed: tuple[str, ...]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in allowed)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p for p in parts if p.strip()]
