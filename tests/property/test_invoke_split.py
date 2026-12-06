"""The split of a prompt route's traffic, checked over generated weights (Hypothesis).

Whatever the weights: one key always lands on the same hallmark, the order the
weights were written in never matters, a hallmark with no share never answers,
each hallmark's share of many keys is close to its weight, and a growing canary
keeps every caller it already had.
"""

from __future__ import annotations

import itertools

from hypothesis import given, settings
from hypothesis import strategies as st

from assay.release.invoke import pick, split_point

# Derandomised: the examples are the same on every run, so a statistical
# tolerance cannot flake. No example database, so a run leaves no files.
STABLE = settings(max_examples=40, deadline=None, database=None, derandomize=True)
KEYS = 4000
# Five standard deviations of a share measured over KEYS keys, at worst (p = 0.5).
TOLERANCE = 5 * (0.25 / KEYS) ** 0.5

routes = st.from_regex(r"[a-z]{1,8}(/[a-z]{1,8}){0,2}", fullmatch=True)
keys = st.text(min_size=1, max_size=200)


@st.composite
def traffics(draw, min_size: int = 1, max_size: int = 5) -> dict[str, float]:
    """Weights summing to 100 over 1..5 hallmarks, some possibly with no share."""
    count = draw(st.integers(min_size, max_size))
    ids = draw(
        st.lists(
            st.from_regex(r"hm_[0-9a-f]{32}", fullmatch=True),
            min_size=count,
            max_size=count,
            unique=True,
        )
    )
    cuts = sorted(draw(st.lists(st.integers(0, 100), min_size=count - 1, max_size=count - 1)))
    bounds = [0, *cuts, 100]
    weights = [float(b - a) for a, b in itertools.pairwise(bounds)]
    return dict(zip(ids, weights, strict=True))


@STABLE
@given(traffic=traffics(), route=routes, key=keys)
def test_a_key_lands_on_one_hallmark_with_a_share_whatever_the_order(traffic, route, key):
    chosen = pick(traffic, route, key)
    assert traffic[chosen] > 0
    assert pick(traffic, route, key) == chosen
    assert pick(dict(reversed(list(traffic.items()))), route, key) == chosen
    assert 0.0 <= split_point(route, key) < 100.0


@STABLE
@given(traffic=traffics(min_size=2), route=routes)
def test_each_share_of_many_keys_is_close_to_its_weight(traffic, route):
    landed: dict[str, int] = dict.fromkeys(traffic, 0)
    for i in range(KEYS):
        landed[pick(traffic, route, f"request-{i}")] += 1
    for hallmark_id, weight in traffic.items():
        assert abs(landed[hallmark_id] / KEYS - weight / 100.0) <= TOLERANCE, (
            hallmark_id,
            weight,
            landed[hallmark_id],
        )


@STABLE
@given(
    ids=st.lists(
        st.from_regex(r"hm_[0-9a-f]{32}", fullmatch=True), min_size=2, max_size=2, unique=True
    ),
    shares=st.lists(st.integers(1, 99), min_size=2, max_size=2, unique=True).map(sorted),
    route=routes,
)
def test_a_growing_canary_keeps_every_caller_it_had(ids, shares, route):
    serving, canary = ids
    smaller, larger = shares
    before = {serving: 100.0 - smaller, canary: float(smaller)}
    after = {serving: 100.0 - larger, canary: float(larger)}
    for i in range(500):
        key = f"user-{i}"
        if pick(before, route, key) == canary:
            assert pick(after, route, key) == canary
