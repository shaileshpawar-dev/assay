"""Guardrails: the policy's patterns, applied to a call (Phase 3, docs/gateway.md).

A pattern either **masks** what it matches, replacing it with
``[NAME_REDACTED]``, or **blocks** the call: on the rendered input before the
call, on the answer before the output check, or on both. A block names the
pattern and the side it was found on, never the text it matched -- the error,
the log and the trace must not carry what the guardrail exists to keep out.

The built-in patterns are the ones LiteLLM's content filter ships, under the
same names, so one policy renders to it unchanged under the ``litellm``
adapter. Card numbers must also pass the Luhn checksum, so an order number
of the right length is not taken for one. A policy adds patterns of its own
as regexes.

Patterns apply to the whole rendered prompt, its template included: a
template that itself carries an email address has it masked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from assay.llmops.safety.checks import luhn_valid

if TYPE_CHECKING:
    from assay.policy.spec import GuardrailRules

Side = Literal["input", "output"]

# The patterns LiteLLM's content filter ships, by the same names.
BUILTIN_PATTERNS: dict[str, str] = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    "us_phone": r"(?<!\d)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)",
    "us_ssn": r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)",
    "visa": r"(?<!\d)4\d{3}(?:[ -]?\d{4}){3}(?!\d)",
    "mastercard": (
        r"(?<!\d)(?:5[1-5]\d{2}|2(?:2[2-9]\d|[3-6]\d{2}|7[01]\d|720))(?:[ -]?\d{4}){3}(?!\d)"
    ),
    "amex": r"(?<!\d)3[47]\d{2}[ -]?\d{6}[ -]?\d{5}(?!\d)",
    "aws_access_key": r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])",
    "aws_secret_key": (
        r"(?i)aws_?secret_?access_?key[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9/+=]{40}"
        r"(?![A-Za-z0-9/+=])"
    ),
    "github_token": (
        r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})"
        r"(?![A-Za-z0-9_])"
    ),
}
# A card pattern's match must also pass the Luhn checksum.
CARD_PATTERNS = frozenset({"visa", "mastercard", "amex"})
# What a block by one of the policy's blocked words is reported as: the word
# itself is the matched text, so it is not named.
BLOCKED_WORDS = "blocked_words"


@lru_cache(maxsize=512)
def compiled(regex: str) -> re.Pattern[str]:
    return re.compile(regex)


def pattern_regex(name: str, regex: str | None) -> str:
    """A pattern's regex: its own, or the built-in one of that name."""
    return regex if regex is not None else BUILTIN_PATTERNS[name]


def _word(word: str) -> re.Pattern[str]:
    return compiled(rf"(?i)(?<!\w){re.escape(word)}(?!\w)")


@dataclass(frozen=True)
class Screened:
    """A text after the guardrails: masked where they masked, and what
    blocked it, if anything did."""

    text: str
    masked: tuple[str, ...] = ()
    blocked: str | None = None


def _hits(name: str, regex: re.Pattern[str], text: str) -> list[re.Match[str]]:
    found = list(regex.finditer(text))
    if name in CARD_PATTERNS:
        found = [hit for hit in found if luhn_valid(hit.group(0))]
    return found


def screen(text: str, rules: GuardrailRules, side: Side) -> Screened:
    """``text`` held to ``rules`` -- the policy's ``gateway.guardrails`` -- on ``side``.

    Blocks are looked for first, so a text that is blocked is never partly
    masked first. Then each masking pattern is applied in the policy's order.
    Blocked words block on either side.
    """
    patterns = [p for p in rules.patterns if side in p.applies_to]
    for pattern in patterns:
        if pattern.action == "block" and _hits(
            pattern.name, compiled(pattern_regex(pattern.name, pattern.regex)), text
        ):
            return Screened(text, (), pattern.name)
    if any(_word(word).search(text) for word in rules.blocked_words):
        return Screened(text, (), BLOCKED_WORDS)
    masked: list[str] = []
    for pattern in patterns:
        if pattern.action != "mask":
            continue
        hits = _hits(pattern.name, compiled(pattern_regex(pattern.name, pattern.regex)), text)
        if not hits:
            continue
        token = f"[{pattern.name.upper()}_REDACTED]"
        pieces: list[str] = []
        last = 0
        for hit in hits:
            pieces += [text[last : hit.start()], token]
            last = hit.end()
        text = "".join(pieces) + text[last:]
        masked.append(pattern.name)
    return Screened(text, tuple(masked), None)


def verdict(masked: tuple[str, ...] | list[str], blocked: str | None) -> str | None:
    """What a trace records of the guardrails: ``blocked:<name>``, or
    ``masked:<name>,<name>``, or nothing when they changed nothing."""
    if blocked is not None:
        return f"blocked:{blocked}"
    if masked:
        return "masked:" + ",".join(dict.fromkeys(masked))
    return None
