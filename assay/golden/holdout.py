"""Leakage checks and holdout rotation for golden sets (Phase 4)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def fingerprint(text: str) -> str:
    """Case, spacing and punctuation do not hide a copy."""
    normal = " ".join(re.findall(r"\w+", text.casefold()))
    return hashlib.sha256(normal.encode("utf-8")).hexdigest()


def leaked(
    items: Sequence[Mapping[str, Any]], seen: Iterable[str], *, field: str = "input"
) -> list[str]:
    """Ids of golden items whose ``field`` appears in ``seen`` text (training
    data, a prompt's few-shot examples): evidence on them proves nothing."""
    known = {fingerprint(t) for t in seen}
    return [str(i["id"]) for i in items if fingerprint(str(i.get(field, ""))) in known]


def holdout(
    items: Sequence[Mapping[str, Any]], *, epoch: int, fraction: float = 0.2
) -> list[Mapping[str, Any]]:
    """The items held out in ``epoch``: deterministic, and a different slice
    each epoch, so no one tunes against a fixed holdout."""
    if not 0 < fraction < 1:
        raise ValueError("fraction is between 0 and 1")
    cut = int(fraction * 2**32)
    return [
        i
        for i in items
        if int(hashlib.sha256(f"{epoch}:{i['id']}".encode()).hexdigest()[:8], 16) < cut
    ]
