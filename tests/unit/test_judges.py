"""Calibrated judges (Phase 5). The judge model is a scripted function here:
evidence about the calibration and the gate, not about any model."""

from __future__ import annotations

import json

import numpy as np
import pytest

from assay.core.exceptions import JudgeNotCalibratedError
from assay.golden.judges import (
    Judge,
    JudgeCalibrations,
    calibrate,
    prefer,
    score,
    weighted_kappa,
)

POINTWISE = Judge("relevance", "ollama/qwen2.5:7b", "Rate {output} for {input}.")
PAIRWISE = Judge("pairwise", "ollama/qwen2.5:7b", "{input}: A={output_a} B={output_b}")


def _labels(seed: int, noise: float, n: int = 400):
    rng = np.random.default_rng(seed)
    human = rng.integers(0, 4, n)
    judged = np.clip(human + np.round(rng.normal(0, noise, n)).astype(int), 0, 3)
    return judged.tolist(), human.tolist()


def test_pointwise_answers_are_json_with_a_rationale_or_a_failure():
    assert score(POINTWISE, lambda p: '{"score": 2, "rationale": "ok"}', "q", "o") == (2, "ok")
    with pytest.raises(ValueError):
        score(POINTWISE, lambda p: "three", "q", "o")
    with pytest.raises(ValueError):
        score(POINTWISE, lambda p: '{"score": 9, "rationale": "x"}', "q", "o")


def test_pairwise_asks_both_orders_and_flags_a_flip():
    always_a = lambda p: json.dumps({"winner": "A", "rationale": "first"})  # noqa: E731
    assert prefer(PAIRWISE, always_a, "q", "x", "y") == (None, True)  # position bias
    by_content = lambda p: json.dumps(  # noqa: E731
        {"winner": "A" if p.index("good") < p.index("bad") else "B", "rationale": "r"}
    )
    assert prefer(PAIRWISE, by_content, "q", "good", "bad") == ("a", False)


def test_kappa_is_one_for_agreement_and_lower_for_noise():
    assert weighted_kappa([0, 1, 2, 3], [0, 1, 2, 3], (0, 1, 2, 3)) == 1.0
    good, noisy = _labels(1, 0.4), _labels(1, 1.5)
    assert weighted_kappa(*good, (0, 1, 2, 3)) > weighted_kappa(*noisy, (0, 1, 2, 3))


def test_a_calibration_reports_intervals_classes_ceiling_and_bias():
    judged, human = _labels(2, 0.5)
    report = calibrate(
        POINTWISE,
        judged,
        human,
        locale="ja",
        lengths=[len(str(i)) * 10 + i for i in range(len(judged))],
        relabelled=(human, _labels(3, 0.3)[1][: len(human)]),
        flips=[False] * 90 + [True] * 10,
        candidate_family="qwen2.5",
    )
    assert report.kappa_lower <= report.kappa <= report.kappa_upper
    assert set(report.precision) == {"0", "1", "2", "3"}
    assert sum(map(sum, report.confusion)) == len(judged)
    assert report.human_ceiling is not None
    assert report.position_inconsistency == pytest.approx(0.1)
    assert report.self_preference is True


def test_only_a_calibrated_unexpired_judge_may_gate(db):
    store = JudgeCalibrations(db)
    with pytest.raises(JudgeNotCalibratedError, match="no calibration"):
        store.may_gate(POINTWISE, "en", min_kappa=0.6)

    store.record(calibrate(POINTWISE, *_labels(4, 1.6), locale="en"))
    with pytest.raises(JudgeNotCalibratedError, match="lower bound"):
        store.may_gate(POINTWISE, "en", min_kappa=0.6)

    store.record(calibrate(POINTWISE, *_labels(4, 0.3), locale="en"))
    assert store.may_gate(POINTWISE, "en", min_kappa=0.6).kappa > 0.6
    with pytest.raises(JudgeNotCalibratedError, match="no calibration"):
        store.may_gate(POINTWISE, "ja", min_kappa=0.6)  # per locale

    expired = JudgeCalibrations(db, valid_days=-1)
    expired.record(calibrate(POINTWISE, *_labels(4, 0.3), locale="de"))
    with pytest.raises(JudgeNotCalibratedError, match="expired"):
        store.may_gate(POINTWISE, "de", min_kappa=0.6)


def test_b05_swapping_the_judges_model_needs_a_new_calibration(db):
    store = JudgeCalibrations(db)
    store.record(calibrate(POINTWISE, *_labels(5, 0.3), locale="en"))
    swapped = Judge(POINTWISE.name, "openai/gpt-4o-mini", POINTWISE.prompt)
    with pytest.raises(JudgeNotCalibratedError, match="model or prompt changed"):
        store.may_gate(swapped, "en", min_kappa=0.6)


def test_anchor_drift_suspends_the_judge(db):
    store = JudgeCalibrations(db)
    store.record(calibrate(POINTWISE, *_labels(6, 0.3), locale="en"))
    anchors = [0, 1, 2, 3] * 10
    assert store.check_anchors(POINTWISE, "en", anchors, anchors) is True
    assert store.check_anchors(POINTWISE, "en", anchors, [3, 2, 1, 0] * 10) is False
    with pytest.raises(JudgeNotCalibratedError, match="suspended"):
        store.may_gate(POINTWISE, "en", min_kappa=0.6)
