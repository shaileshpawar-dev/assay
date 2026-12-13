"""Online evaluation and LLM drift (Phase 6).

- **Sampling.** A fixed share of invoke traffic is scored with the offline
  judge; whether a request is sampled is a hash of its id, so it is stable.
- **Canary decision on online deltas.** Canary and current scores come from
  different requests, so the interval is an unpaired bootstrap of the
  difference of means. Nothing is decided under ``min_sample`` calls a side;
  past it, a canary whose upper bound is below ``-tolerance`` is rolled back.
- **Drift.** Judge score and output length by PSI; refusal rate by a
  two-proportion z test; inputs by the cosine shift of mean hashed character
  trigram embeddings, judged against the shifts that chance alone gives,
  so a stable stream raises nothing.
- **Replay and the hidden-label experiment.** A replay of labelled queries
  with the labels hidden, the locale mix shifted on demand; many simulated
  releases decided by a noisy judge and by the hidden labels, and the
  agreement published with its interval.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any, Literal

import numpy as np

Decision = Literal["wait", "hold", "rollback"]


def sampled(request_id: str, rate: float) -> bool:
    bucket = int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) / 2**32
    return bucket < rate


@dataclass(frozen=True)
class OnlineDelta:
    decision: Decision
    n_canary: int
    n_current: int
    delta: float
    lower: float
    upper: float
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def online_delta(
    canary: Sequence[float],
    current: Sequence[float],
    *,
    min_sample: int = 100,
    tolerance: float = 0.0,
    resamples: int = 2000,
    seed: int = 0,
) -> OnlineDelta:
    c, b = np.asarray(canary, float), np.asarray(current, float)
    if min(len(c), len(b)) < min_sample:
        return OnlineDelta(
            "wait",
            len(c),
            len(b),
            float("nan"),
            float("nan"),
            float("nan"),
            f"under the minimum sample of {min_sample} scored calls a side",
        )
    rng = np.random.default_rng(seed)
    diffs = c[rng.integers(0, len(c), (resamples, len(c)))].mean(axis=1) - b[
        rng.integers(0, len(b), (resamples, len(b)))
    ].mean(axis=1)
    lower, upper = (float(q) for q in np.quantile(diffs, [0.025, 0.975]))
    delta = float(c.mean() - b.mean())
    if upper < -tolerance:
        return OnlineDelta(
            "rollback",
            len(c),
            len(b),
            delta,
            lower,
            upper,
            f"online quality is worse: upper bound {upper:.4f}",
        )
    return OnlineDelta("hold", len(c), len(b), delta, lower, upper, "no regression shown")


# --------------------------------------------------------------------------- #
# Drift
# --------------------------------------------------------------------------- #
def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    q = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(((q - p) * np.log(q / p)).sum())


def rate_shift_p(ref_hits: int, ref_n: int, cur_hits: int, cur_n: int) -> float:
    """Two-sided p of a two-proportion z test (refusal rate)."""
    pooled = (ref_hits + cur_hits) / (ref_n + cur_n)
    se = (pooled * (1 - pooled) * (1 / ref_n + 1 / cur_n)) ** 0.5
    if se == 0:
        return 1.0
    z = (cur_hits / cur_n - ref_hits / ref_n) / se
    return 2 * (1 - NormalDist().cdf(abs(z)))


_JAPANESE = re.compile(r"[぀-ヿ㐀-鿿]")


def locale_of(text: str) -> str:
    """``ja`` for text with Japanese script in it, else ``en``: the two locales
    Assay calibrates judges in."""
    return "ja" if _JAPANESE.search(text) else "en"


def embed(text: str, dims: int = 256) -> np.ndarray:
    vector = np.zeros(dims)
    padded = f"  {text.casefold()}  "
    for i in range(len(padded) - 2):
        vector[
            int(hashlib.blake2b(padded[i : i + 3].encode(), digest_size=8).hexdigest()[:6], 16)
            % dims
        ] += 1
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _shift(a: np.ndarray, b: np.ndarray) -> Any:
    """1 - cosine of two mean embeddings (or of rows of them, pair by pair)."""
    dot = (a * b).sum(axis=-1)
    return 1 - dot / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def input_drift(
    reference: Sequence[str],
    current: Sequence[str],
    *,
    permutations: int = 500,
    seed: int = 0,
) -> tuple[float, float]:
    """(shift, threshold): the current stream's shift from the reference, and
    the largest shift seen when the two are shuffled together and dealt into
    windows of the same sizes: what chance alone gives, about once in 500."""
    pooled = np.stack([embed(t) for t in (*reference, *current)])
    n, total = len(reference), len(pooled)
    whole = pooled.sum(axis=0)
    rng = np.random.default_rng(seed)
    largest = 0.0
    for start in range(0, permutations, 50):  # in blocks, to bound the memory
        dealt = np.zeros((min(50, permutations - start), total))
        for row in dealt:
            row[rng.permutation(total)[:n]] = 1
        first = dealt @ pooled
        largest = max(largest, float(_shift(first, whole - first).max()))
    return float(_shift(pooled[:n].sum(axis=0), pooled[n:].sum(axis=0))), largest


@dataclass(frozen=True)
class DriftReport:
    alerts: list[str]
    score_psi: float
    length_psi: float
    refusal_p: float
    input_shift: float
    input_threshold: float
    language_p: float


def drift(
    reference: dict[str, Any], current: dict[str, Any], *, psi_alert: float = 0.25
) -> DriftReport:
    """Each side: ``scores``, ``lengths``, ``refusals`` (bools), ``inputs``."""
    score_psi = psi(reference["scores"], current["scores"])
    length_psi = psi(reference["lengths"], current["lengths"])
    refusal_p = rate_shift_p(
        sum(reference["refusals"]),
        len(reference["refusals"]),
        sum(current["refusals"]),
        len(current["refusals"]),
    )
    shift, threshold = input_drift(reference["inputs"], current["inputs"])
    ours, theirs = (
        sum(locale_of(t) == "ja" for t in side["inputs"]) for side in (reference, current)
    )
    language_p = rate_shift_p(ours, len(reference["inputs"]), theirs, len(current["inputs"]))
    alerts = [
        name
        for name, fired in (
            ("judge_score", score_psi > psi_alert),
            ("output_length", length_psi > psi_alert),
            ("refusal_rate", refusal_p < 0.001),
            ("input", shift > threshold),
            ("language", language_p < 0.001),
        )
        if fired
    ]
    return DriftReport(alerts, score_psi, length_psi, refusal_p, shift, threshold, language_p)


# --------------------------------------------------------------------------- #
# Replay and the hidden-label experiment
# --------------------------------------------------------------------------- #
EN = [
    "red running shoes",
    "wireless earbuds",
    "usb c charger",
    "coffee grinder",
    "yoga mat thick",
    "laptop stand",
    "kids rain boots",
    "led desk lamp",
]
JA = [
    "赤い ランニングシューズ",
    "ワイヤレス イヤホン",
    "USB 充電器",
    "コーヒーミル",
    "ヨガマット 厚手",
    "ノートパソコン スタンド",
    "子供 長靴",
    "LED デスクライト",
]


def replay(n: int, *, ja_share: float = 0.3, seed: int = 0) -> list[dict[str, Any]]:
    """Labelled queries with the labels hidden from the system under test."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        pool = JA if rng.random() < ja_share else EN
        out.append(
            {
                "id": f"q{seed}-{i}",
                "query": str(rng.choice(pool)) + f" {i % 7}",
                "hidden_label": int(rng.integers(0, 4)),
            }
        )
    return out


def hidden_label_experiment(
    releases: int = 200, *, n: int = 300, judge_noise: float = 0.8, seed: int = 0
) -> dict[str, float]:
    """Simulated releases with true effects; each decided on the hidden labels
    and on a noisy judge. The agreement rate with a Wilson 95% interval."""
    rng = np.random.default_rng(seed)
    agree = 0
    for _ in range(releases):
        effect = rng.choice([-0.3, 0.0, 0.3])
        truth_c = np.clip(rng.normal(1.5 + effect, 1.0, n), 0, 3)
        truth_b = np.clip(rng.normal(1.5, 1.0, n), 0, 3)
        judge_c = np.clip(truth_c + rng.normal(0, judge_noise, n), 0, 3)
        judge_b = np.clip(truth_b + rng.normal(0, judge_noise, n), 0, 3)
        by_label = online_delta(truth_c.tolist(), truth_b.tolist(), resamples=300).decision
        by_judge = online_delta(judge_c.tolist(), judge_b.tolist(), resamples=300).decision
        agree += by_label == by_judge
    p, z = agree / releases, 1.96
    centre = (p + z * z / (2 * releases)) / (1 + z * z / releases)
    half = (
        z
        * (p * (1 - p) / releases + z * z / (4 * releases**2)) ** 0.5
        / (1 + z * z / releases)
    )
    return {
        "releases": releases,
        "agreement": p,
        "lower": centre - half,
        "upper": centre + half,
    }
