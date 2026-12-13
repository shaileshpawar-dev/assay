"""Calibrated judges (Phase 5): measured instruments that may gate only when
their agreement with people clears the policy (I3).

- **Judging.** A judge is a model, a prompt and a scale. Pointwise it scores
  one output; pairwise it is asked in both orders, and an answer that flips
  with the order is recorded as position-inconsistent. Every answer is JSON
  with a rationale; anything else is a failure, never a score.
- **Calibration.** Against human labels: quadratic-weighted kappa with a
  bootstrap interval, per-class precision and recall, the confusion matrix,
  and the human ceiling (kappa between two people) when relabels exist. Bias
  probes: position inconsistency, length bias (rank correlation of score and
  length), and a self-preference flag when the judge's model family is the
  candidate's.
- **Gating.** A judge's identity is its name, model, and prompt and scale digest. It may
  gate in a locale only under an unexpired, unsuspended calibration of that
  identity whose kappa's lower bound clears the policy's minimum: swapping
  the model or the prompt needs a new calibration (B05). Re-scoring the
  anchors and finding drift suspends it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from string import Formatter
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from assay.core.db import Database, get_database
from assay.core.exceptions import JudgeNotCalibratedError
from assay.core.utils import utcnow

Complete = Callable[[str], str]


class JudgeSpec(BaseModel):
    """A registered judge: a pointwise prompt and scale, asked of a configured
    endpoint. The model is the endpoint's, so it is part of the identity a
    calibration binds and not of this content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint: str = Field(min_length=1, max_length=200)
    # A str.format template: literal braces are doubled.
    prompt: str = Field(min_length=1, max_length=20_000)
    scale: tuple[int, ...] = Field(default=(0, 1, 2, 3), min_length=2, max_length=20)

    @model_validator(mode="after")
    def _usable(self) -> JudgeSpec:
        if list(self.scale) != sorted(set(self.scale)):
            raise ValueError("the scale rises, worst grade first, each grade once")
        try:
            fields = {f for _, f, _, _ in Formatter().parse(self.prompt) if f is not None}
        except ValueError as exc:
            raise ValueError(f"the prompt is not a template: {exc}") from None
        if fields != {"input", "output"}:
            raise ValueError(
                "the prompt names {input} and {output} and nothing else; write a literal "
                "brace twice"
            )
        return self


@dataclass(frozen=True)
class Judge:
    name: str
    model: str
    prompt: str  # with {input} and {output}, or {output_a} and {output_b}
    scale: tuple[int, ...] = (0, 1, 2, 3)  # the ESCI grades, worst to best

    @property
    def identity(self) -> str:
        asked = json.dumps([self.prompt, list(self.scale)], ensure_ascii=False)
        digest = hashlib.sha256(asked.encode("utf-8")).hexdigest()[:16]
        return f"{self.name}|{self.model}|{digest}"


def _answer(raw: str, key: str, allowed: Sequence[Any]) -> tuple[Any, str]:
    try:
        body = json.loads(raw)
        value, rationale = body[key], str(body["rationale"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"the judge did not answer JSON with {key} and rationale") from exc
    if value not in allowed:
        raise ValueError(f"the judge answered {key}={value!r}, outside {list(allowed)}")
    return value, rationale


def score(judge: Judge, complete: Complete, input_text: str, output: str) -> tuple[int, str]:
    """Pointwise: a grade on the judge's scale, and why."""
    raw = complete(judge.prompt.format(input=input_text, output=output))
    return _answer(raw, "score", judge.scale)


def prefer(
    judge: Judge, complete: Complete, input_text: str, a: str, b: str
) -> tuple[str | None, bool]:
    """Pairwise in both orders: the preferred side ("a", "b", or None for a
    tie or a flip), and whether the order changed the answer."""
    first, _ = _answer(
        complete(judge.prompt.format(input=input_text, output_a=a, output_b=b)),
        "winner",
        ("A", "B", "tie"),
    )
    second, _ = _answer(
        complete(judge.prompt.format(input=input_text, output_a=b, output_b=a)),
        "winner",
        ("A", "B", "tie"),
    )
    unswapped = {"A": "a", "B": "b", "tie": None}[first]
    swapped = {"A": "b", "B": "a", "tie": None}[second]
    consistent = unswapped == swapped
    return (unswapped if consistent else None), not consistent


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def weighted_kappa(a: Sequence[int], b: Sequence[int], scale: Sequence[int]) -> float:
    """Quadratic-weighted Cohen's kappa."""
    k = len(scale)
    index = {v: i for i, v in enumerate(scale)}
    observed = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        observed[index[x], index[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    i, j = np.indices((k, k))
    weights = (i - j) ** 2 / max((k - 1) ** 2, 1)
    denominator = (weights * expected).sum()
    return 1.0 if denominator == 0 else float(1 - (weights * observed).sum() / denominator)


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


@dataclass(frozen=True)
class Calibration:
    judge: str
    identity: str
    locale: str
    n: int
    kappa: float
    kappa_lower: float
    kappa_upper: float
    precision: dict[str, float]
    recall: dict[str, float]
    confusion: list[list[int]]
    human_ceiling: float | None
    length_bias: float
    position_inconsistency: float | None = None
    self_preference: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate(
    judge: Judge,
    judged: Sequence[int],
    human: Sequence[int],
    *,
    locale: str,
    lengths: Sequence[int] | None = None,
    relabelled: tuple[Sequence[int], Sequence[int]] | None = None,
    flips: Sequence[bool] | None = None,
    candidate_family: str | None = None,
    resamples: int = 1000,
    seed: int = 0,
) -> Calibration:
    if len(judged) != len(human) or not judged:
        raise ValueError("a calibration needs the judge's and a person's grade per item")
    scale = judge.scale
    j, h = np.asarray(judged), np.asarray(human)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(j), size=(resamples, len(j)))
    kappas = [weighted_kappa(j[d].tolist(), h[d].tolist(), scale) for d in draws]
    lower, upper = (float(q) for q in np.quantile(kappas, [0.025, 0.975]))
    k = len(scale)
    confusion = [[int(((h == a) & (j == b)).sum()) for b in scale] for a in scale]
    precision, recall = {}, {}
    for c, grade in enumerate(scale):
        predicted, actual = sum(confusion[r][c] for r in range(k)), sum(confusion[c])
        precision[str(grade)] = confusion[c][c] / predicted if predicted else 0.0
        recall[str(grade)] = confusion[c][c] / actual if actual else 0.0
    ceiling = weighted_kappa(*relabelled, scale) if relabelled else None
    family = judge.model.split("/")[-1].split("-")[0].split(":")[0].lower()
    return Calibration(
        judge=judge.name,
        identity=judge.identity,
        locale=locale,
        n=len(j),
        kappa=weighted_kappa(j.tolist(), h.tolist(), scale),
        kappa_lower=lower,
        kappa_upper=upper,
        precision=precision,
        recall=recall,
        confusion=confusion,
        human_ceiling=ceiling,
        length_bias=_spearman(lengths, judged) if lengths else 0.0,
        position_inconsistency=(sum(flips) / len(flips)) if flips else None,
        self_preference=candidate_family is not None and candidate_family.lower() == family,
    )


# --------------------------------------------------------------------------- #
# The store, and the gate's question
# --------------------------------------------------------------------------- #
class JudgeCalibrations:
    def __init__(self, db: Database | None = None, *, valid_days: int = 90) -> None:
        self.db = db or get_database()
        self.valid_days = valid_days

    def record(self, calibration: Calibration) -> None:
        now = utcnow()
        with self.db.transaction() as tx:
            tx.execute(
                "INSERT INTO judge_calibrations "
                "(judge, identity, locale, report, status, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, 'active', ?, ?)",
                (
                    calibration.judge,
                    calibration.identity,
                    calibration.locale,
                    json.dumps(calibration.as_dict()),
                    now.isoformat(),
                    (now + timedelta(days=self.valid_days)).isoformat(),
                ),
            )

    def latest(self, judge: Judge, locale: str) -> dict[str, Any] | None:
        rows = self.db.query(
            "SELECT * FROM judge_calibrations WHERE judge = ? AND locale = ? "
            "ORDER BY id DESC LIMIT 1",
            (judge.name, locale),
        )
        return dict(rows[0]) if rows else None

    def may_gate(self, judge: Judge, locale: str, *, min_kappa: float) -> Calibration:
        """The calibration a judge gates under, or JudgeNotCalibratedError."""
        row = self.latest(judge, locale)
        why = None
        if row is None:
            why = "it has no calibration in this locale"
        elif row["identity"] != judge.identity:
            why = "its model or prompt changed since it was calibrated"
        elif row["status"] != "active":
            why = f"its calibration is {row['status']}"
        elif row["expires_at"] <= utcnow().isoformat():
            why = "its calibration expired"
        else:
            report = json.loads(row["report"])
            if report["kappa_lower"] < min_kappa:
                why = (
                    f"its kappa's lower bound {report['kappa_lower']:.3f} is under the "
                    f"policy's {min_kappa:.3f}"
                )
            else:
                return Calibration(**report)
        raise JudgeNotCalibratedError(
            f"judge {judge.name!r} cannot produce gating evidence in {locale}: {why}",
            judge=judge.name,
            locale=locale,
        )

    def check_anchors(
        self,
        judge: Judge,
        locale: str,
        stored: Sequence[int],
        rescored: Sequence[int],
        *,
        min_kappa: float = 0.8,
    ) -> bool:
        """Re-scored anchors that drift from their stored grades suspend the
        judge; True when they still agree."""
        agreement = weighted_kappa(stored, rescored, judge.scale)
        if agreement >= min_kappa:
            return True
        with self.db.transaction() as tx:
            tx.execute(
                "UPDATE judge_calibrations SET status = 'suspended' "
                "WHERE judge = ? AND locale = ? AND status = 'active'",
                (judge.name, locale),
            )
        return False
