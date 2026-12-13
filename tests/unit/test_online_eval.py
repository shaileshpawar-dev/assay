"""Online evaluation and LLM drift (Phase 6), on the replay simulator."""

from __future__ import annotations

import numpy as np

from assay.llmops.online_eval import (
    drift,
    hidden_label_experiment,
    input_drift,
    online_delta,
    replay,
    sampled,
)


def _stream(seed: int, *, ja_share: float = 0.3, quality: float = 2.0, n: int = 600):
    rng = np.random.default_rng(seed)
    queries = replay(n, ja_share=ja_share, seed=seed)
    return {
        "inputs": [q["query"] for q in queries],
        "scores": np.clip(rng.normal(quality, 0.6, n), 0, 3).tolist(),
        "lengths": rng.normal(120, 20, n).tolist(),
        "refusals": (rng.random(n) < 0.02).tolist(),
    }


def test_sampling_is_stable_and_near_its_rate():
    ids = [f"r{i}" for i in range(5000)]
    picked = [i for i in ids if sampled(i, 0.1)]
    assert picked == [i for i in ids if sampled(i, 0.1)]
    assert 400 < len(picked) < 600


def test_a_planted_regression_in_a_canary_is_rolled_back_before_100_percent():
    rng = np.random.default_rng(1)
    current = np.clip(rng.normal(2.0, 0.6, 2000), 0, 3)
    canary = np.clip(rng.normal(1.7, 0.6, 2000), 0, 3)
    steps = [(10, 50), (50, 250), (100, 500)]  # (share, scored canary calls)
    decisions = [online_delta(canary[:k], current, min_sample=100).decision for _, k in steps]
    assert decisions[0] == "wait"  # under the minimum sample: nothing decided
    assert decisions[1] == "rollback"  # caught at 50%, before 100%


def test_a_good_canary_is_held():
    rng = np.random.default_rng(2)
    same = online_delta(rng.normal(2, 0.6, 500), rng.normal(2, 0.6, 500))
    assert same.decision == "hold"


def test_a_locale_shift_raises_input_drift_and_a_stable_replay_raises_nothing():
    reference = _stream(3)
    stable = drift(reference, _stream(4))
    shifted = drift(reference, _stream(5, ja_share=0.9))
    assert stable.alerts == []
    assert "input" in shifted.alerts


def test_a_moderate_locale_shift_is_noticed_and_chance_is_not():
    """ESCI's searches (scripts/esci_replay.py) showed the old threshold miss a
    move from 30% to 70% Japanese, which this replay's 16 queries had hidden."""
    for seed in range(5):
        reference = _stream(20 + seed)
        assert drift(reference, _stream(40 + seed)).alerts == []
        assert "language" in drift(reference, _stream(60 + seed, ja_share=0.5)).alerts


def test_the_input_threshold_is_what_chance_gives():
    """Windows dealt from one stream stay under it; a different stream does not."""
    queries = [q["query"] for q in replay(1200, seed=11)]
    other = [f"{q} refurbished" for q in queries[600:]]
    shift, threshold = input_drift(queries[:600], queries[600:])
    assert 0 < shift <= threshold
    shift, threshold = input_drift(queries[:600], other)
    assert shift > threshold


def test_a_quality_drop_raises_judge_score_drift():
    assert "judge_score" in drift(_stream(6), _stream(7, quality=1.2)).alerts


def test_judge_and_label_decisions_agree_and_the_rate_has_an_interval():
    result = hidden_label_experiment(releases=60, n=200, seed=8)
    assert result["lower"] <= result["agreement"] <= result["upper"]
    assert result["agreement"] > 0.7
