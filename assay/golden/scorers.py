"""Deterministic scorers (Phase 4): the same inputs always score the same."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

_WORD = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def exact_match(output: Any, reference: Any) -> float:
    return float(" ".join(_tokens(str(output))) == " ".join(_tokens(str(reference))))


def token_f1(output: Any, reference: Any) -> float:
    out, ref = _tokens(str(output)), _tokens(str(reference))
    if not out or not ref:
        return float(out == ref)
    common = sum((Counter(out) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(out), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def fields_match(output: Any, reference: Any) -> float:
    """The share of ``reference``'s fields that the JSON object ``output`` has
    with the same value. Fields the reference does not name are not judged."""
    if not isinstance(reference, dict) or not reference:
        raise ValueError("fields_match needs a reference object with at least one field")
    if not isinstance(output, dict):
        try:
            output = json.loads(str(output))
        except ValueError:
            return 0.0
    if not isinstance(output, dict):
        return 0.0
    return sum(k in output and output[k] == v for k, v in reference.items()) / len(reference)


def json_valid(output: Any, reference: Any = None) -> float:
    if isinstance(output, dict | list):
        return 1.0
    try:
        json.loads(str(output))
    except ValueError:
        return 0.0
    return 1.0


def ndcg_at(k: int) -> Callable[[Sequence[str], dict[str, float]], float]:
    """nDCG@k of a ranked list of ids against graded relevance by id."""

    def score(ranked: Sequence[str], relevance: dict[str, float]) -> float:
        def dcg(gains: Sequence[float]) -> float:
            return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))

        ideal = dcg(sorted(relevance.values(), reverse=True))
        return dcg([relevance.get(doc, 0.0) for doc in ranked]) / ideal if ideal else 0.0

    return score


SCORERS: dict[str, Callable[..., float]] = {
    "fields_match": fields_match,
    "exact_match": exact_match,
    "token_f1": token_f1,
    "json_valid": json_valid,
    "ndcg@10": ndcg_at(10),
}
