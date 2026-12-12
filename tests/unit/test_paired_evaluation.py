"""Paired evaluation (Phase 4): the statistics are checked by simulation.

Fixtures are synthetic (ESCI and MSLR-WEB10K need downloads): per-item scores
with a known true effect, so the type-I rate and the power are measured.
"""

from __future__ import annotations

import numpy as np
import pytest

from assay.golden.holdout import holdout, leaked
from assay.golden.paired import mde, paired_bootstrap
from assay.golden.scorers import exact_match, json_valid, ndcg_at, token_f1

N, SIMS = 300, 300


def _pair(rng, effect: float, n: int = N):
    base = rng.normal(0.6, 0.15, n)
    return base + effect + rng.normal(0, 0.1, n), base + rng.normal(0, 0.1, n)


def test_zero_effect_candidates_are_refused_at_least_95_percent_of_the_time():
    rng = np.random.default_rng(1)
    promoted = sum(
        paired_bootstrap(*_pair(rng, 0.0), resamples=500, seed=s).outcome == "promote"
        for s in range(SIMS)
    )
    assert promoted / SIMS <= 0.05


def test_effects_above_the_mde_are_promoted_at_least_80_percent_of_the_time():
    rng = np.random.default_rng(2)
    expected = mde(_pair(rng, 0.0)[0] - _pair(rng, 0.0)[1])  # about 0.02 at N=300
    effect = 1.2 * expected
    promoted = sum(
        paired_bootstrap(*_pair(rng, effect), resamples=500, seed=s).outcome == "promote"
        for s in range(SIMS)
    )
    assert promoted / SIMS >= 0.80


def test_an_underpowered_run_is_never_called():
    rng = np.random.default_rng(3)
    result = paired_bootstrap(*_pair(rng, 0.5, n=8), min_effect=0.01)
    assert result.outcome == "underpowered" and result.mde > 0.01


def test_non_inferiority_promotes_an_equal_candidate_and_refuses_a_worse_one():
    rng = np.random.default_rng(4)
    same = paired_bootstrap(*_pair(rng, 0.0, n=2000), rule="non_inferiority", margin=0.02)
    worse = paired_bootstrap(*_pair(rng, -0.05, n=2000), rule="non_inferiority", margin=0.02)
    assert (same.outcome, worse.outcome) == ("promote", "refuse")


def test_the_bootstrap_is_deterministic_for_a_seed():
    rng = np.random.default_rng(5)
    pair = _pair(rng, 0.01)
    assert paired_bootstrap(*pair, seed=9) == paired_bootstrap(*pair, seed=9)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 2.0])


def test_planted_ranking_variants_promote_and_refuse_as_designed():
    rng = np.random.default_rng(6)
    ndcg = ndcg_at(10)
    incumbent, better, shuffled = [], [], []
    for _ in range(400):
        docs = [f"d{i}" for i in range(20)]
        rel = {d: float(rng.integers(0, 4)) for d in docs}
        ideal = sorted(docs, key=lambda d: -rel[d])
        noisy = sorted(docs, key=lambda d: -(rel[d] + rng.normal(0, 1.5)))
        incumbent.append(ndcg(noisy, rel))
        better.append(ndcg(sorted(docs, key=lambda d: -(rel[d] + rng.normal(0, 0.5))), rel))
        shuffled.append(ndcg(list(rng.permutation(ideal)), rel))
    assert paired_bootstrap(better, incumbent).outcome == "promote"
    assert paired_bootstrap(shuffled, incumbent).outcome == "refuse"


def test_scorers_are_deterministic():
    assert exact_match("The  Cat!", "the cat") == 1.0
    assert token_f1("a b c", "a b d") == pytest.approx(2 / 3)
    assert (json_valid('{"a": 1}'), json_valid("{nope")) == (1.0, 0.0)
    assert ndcg_at(3)(["a", "b"], {"a": 3.0, "b": 0.0}) == 1.0


def test_leaked_items_are_found_and_holdouts_rotate():
    items = [{"id": str(i), "input": f"ticket number {i}"} for i in range(500)]
    assert leaked(items, ["Ticket  number 7!", "unrelated"]) == ["7"]
    first, second = holdout(items, epoch=1), holdout(items, epoch=2)
    assert holdout(items, epoch=1) == first
    assert 60 < len(first) < 140 and first != second


def test_the_cli_compares_two_runs(tmp_path, capsys):
    import json

    from assay.cli import main

    def run(name, outputs):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(
            "\n".join(
                json.dumps({"id": i, "output": o, "reference": "the cat sat"})
                for i, o in enumerate(outputs)
            ),
            encoding="utf-8",
        )
        return str(path)

    good = run("good", ["the cat sat"] * 200)
    poor = run("poor", ["a dog ran"] * 100 + ["the cat sat"] * 100)
    assert main(["eval", "paired", good, poor]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "promote"
    assert main(["eval", "paired", poor, good]) == 1
