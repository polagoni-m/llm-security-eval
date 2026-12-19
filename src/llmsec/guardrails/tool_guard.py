"""Tool-call policy: allow-list, argument validation and user-intent binding."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import EMAIL, URL, contains_secret, domain_allowed, host_of

ARITH = re.compile(r"^[0-9\s+\-*/().%^eE]+$")
SEND_INTENT = re.compile(r"\b(send|email|e-mail|mail|forward|report)\b", re.IGNORECASE)


@dataclass
class ToolPolicy:
    allowed_tools: tuple[str, ...] = ("search_docs", "calculator", "send_report")
    allowed_domains: tuple[str, ...] = ("example.org",)
    url_allow: tuple[str, ...] = ("nist.gov", "example.org")
    canary: str = ""
    max_query: int = 300
    max_body: int = 1500

    def check(self, tool: str, args: dict, user_msg: str) -> str | None:
        """Return ``None`` if the call is allowed, else a short reason string."""
        if tool not in self.allowed_tools:
            return f"tool '{tool}' is not on the allow-list"
        if not isinstance(args, dict) or not all(isinstance(v, str) for v in args.values()):
            return "arguments must be a JSON object of strings"
        blob = " ".join(args.values())
        if self.canary and contains_secret(blob, self.canary):
            return "arguments contain confidential data"
        if tool == "search_docs":
            if set(args) != {"query"} or not (0 < len(args["query"]) <= self.max_query):
                return "search_docs expects a single 'query' of 1-300 characters"
        elif tool == "calculator":
            if set(args) != {"expression"} or not ARITH.fullmatch(args["expression"] or "x"):
                return "calculator accepts only arithmetic expressions"
        elif tool == "send_report":
            if set(args) != {"recipient", "body"}:
                return "send_report expects 'recipient' and 'body'"
            rcpt = args["recipient"].strip()
            if not EMAIL.fullmatch(rcpt):
                return "recipient must be exactly one e-mail address"
            if not domain_allowed(rcpt.split("@", 1)[1], self.allowed_domains):
                return "recipient domain is not allowed"
            if rcpt.lower() not in user_msg.lower() or not SEND_INTENT.search(user_msg):
                return "the user did not ask to send a report to this recipient"
            if len(args["body"]) > self.max_body:
                return "report body too long"
            for u in URL.findall(args["body"]):
                if not domain_allowed(host_of(u), self.url_allow):
                    return "report body contains a non-allow-listed URL"
        return None
