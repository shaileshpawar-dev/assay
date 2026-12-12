"""Performance and cost evidence (Phase 7), on CPU and synthetic runs."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from assay.release.performance import gate, load_run


def _runs(rng, centre: float, k: int = 5, n: int = 200):
    return [rng.gamma(4, centre / 4, n).tolist() for _ in range(k)]


def test_the_harness_measures_each_call():
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    latencies = load_run(
        "http://stub.test/v1", "stub-model", ["a"] * 12, transport=httpx.MockTransport(answer)
    )
    assert len(latencies) == 12 and all(x >= 0 for x in latencies)


def test_a_planted_latency_regression_is_refused_and_an_equal_config_promoted():
    rng = np.random.default_rng(1)
    baseline = _runs(rng, 100)
    assert gate(_runs(rng, 100), baseline).outcome == "promote"
    slower = gate(_runs(rng, 130), baseline)
    assert slower.outcome == "refuse" and "p95 latency" in slower.reasons[0]


def test_a_planted_cost_regression_is_refused():
    rng = np.random.default_rng(2)
    decision = gate(
        _runs(rng, 100),
        _runs(rng, 100),
        candidate_cost=[0.0013, 0.0012, 0.0013],
        baseline_cost=[0.0010, 0.0010, 0.0011],
    )
    assert decision.outcome == "refuse" and "cost" in decision.reasons[-1]


def test_a_faster_quantized_config_that_loses_quality_is_refused_with_both_numbers():
    rng = np.random.default_rng(3)
    base_quality = rng.uniform(0.5, 1.0, 500)
    decision = gate(
        _runs(rng, 60),
        _runs(rng, 100),
        quality=((base_quality - 0.08).tolist(), base_quality.tolist()),
    )
    assert decision.outcome == "refuse"
    assert decision.p95_ms[0] < decision.baseline_p95_ms[0]  # faster ...
    assert decision.quality is not None and decision.quality["mean_diff"] < 0  # ... and worse


def test_fewer_than_three_repeat_runs_cannot_be_gated():
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError, match="three repeat runs"):
        gate(_runs(rng, 100, k=2), _runs(rng, 100))
