"""Paired evaluation whose statistics refuse to over-claim (Phase 4).

Candidate and incumbent are scored on the same items; the evidence is the
per-item difference. A seeded paired bootstrap gives a one-sided lower bound
on the mean difference, and every run reports its minimum detectable effect
(MDE). Alpha is one-sided 2.5% (the lower end of a two-sided 95%
interval), so the type-I rate stays under 5%. The rules:

- **superiority**: promote when the lower bound clears ``min_effect``;
- **non_inferiority**: promote when the lower bound clears ``-margin``;
- a run whose MDE exceeds the effect it is asked about is **underpowered**
  and is never called either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any, Literal

import numpy as np

Rule = Literal["superiority", "non_inferiority"]
Outcome = Literal["promote", "refuse", "underpowered"]


@dataclass(frozen=True)
class PairedResult:
    rule: Rule
    n: int
    mean_diff: float
    lower: float  # one-sided (1 - alpha) lower bound of the mean difference
    upper: float  # the matching upper bound, for drawing the interval
    mde: float
    asked: float  # the effect the rule asks about: min_effect, or the margin
    outcome: Outcome
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def mde(diffs: np.ndarray, alpha: float = 0.025, power: float = 0.8) -> float:
    """The smallest true mean difference this run detects with ``power``."""
    n = len(diffs)
    if n < 2:
        return float("inf")
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    return float(z * np.std(diffs, ddof=1) / np.sqrt(n))


def paired_bootstrap(
    candidate: Sequence[float],
    incumbent: Sequence[float],
    *,
    rule: Rule = "superiority",
    min_effect: float = 0.0,
    margin: float = 0.01,
    alpha: float = 0.025,
    power: float = 0.8,
    resamples: int = 2000,
    seed: int = 0,
) -> PairedResult:
    cand, inc = np.asarray(candidate, float), np.asarray(incumbent, float)
    if cand.shape != inc.shape or cand.ndim != 1 or len(cand) == 0:
        raise ValueError("candidate and incumbent need one score each for the same items")
    diffs = cand - inc
    n = len(diffs)
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
    lower, upper = (float(q) for q in np.quantile(means, [alpha, 1 - alpha]))
    detectable = mde(diffs, alpha, power)
    asked = min_effect if rule == "superiority" else margin
    bar = min_effect if rule == "superiority" else -margin
    if asked > 0 and detectable > asked:
        outcome: Outcome = "underpowered"
        reason = (
            f"MDE {detectable:.4f} exceeds the effect asked about ({asked:.4f}): not called"
        )
    elif lower > bar:
        outcome, reason = "promote", f"lower bound {lower:.4f} clears {bar:.4f}"
    else:
        outcome, reason = "refuse", f"lower bound {lower:.4f} does not clear {bar:.4f}"
    return PairedResult(
        rule, n, float(diffs.mean()), lower, upper, detectable, asked, outcome, reason
    )
