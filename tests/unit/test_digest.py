"""Canonical JSON and digest rules (see docs/artifacts.md).

The known-answer tests pin the exact bytes: a release decision recorded today
must verify against the same digest next year, so the canonical form may only
change by introducing a new version, never by drifting.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from assay.core.digest import (
    CanonicalFormError,
    canonical_json,
    canonical_jsonl,
    digest_bytes,
    digest_json,
    file_sha256,
    is_digest,
    model_digest,
    short,
)

POLICY = {
    "name": "classic-default",
    "thresholds": {"min_roc_auc": 0.7, "min_f1": 0.60},
    "note": "été 合格",  # "été 合格", the first é decomposed
    "count": 3.0,
}
POLICY_CANONICAL = (
    '{"count":3,"name":"classic-default","note":"été 合格",'
    '"thresholds":{"min_f1":0.6,"min_roc_auc":0.7}}'
).encode()
POLICY_DIGEST = "sha256:8c79d6dc09cdc653da74aaefb3f4c572077875d822a879bcd5c5a117a04428ab"


def test_known_answer_canonical_bytes():
    assert canonical_json(POLICY) == POLICY_CANONICAL


def test_known_answer_digest_is_sha256_of_the_header_and_the_canonical_bytes():
    expected = hashlib.sha256(b"assay/policy/v1\n" + POLICY_CANONICAL).hexdigest()
    assert digest_json("policy", POLICY) == "sha256:" + expected == POLICY_DIGEST


def test_known_answer_model_digest():
    assert model_digest("0" * 64, None) == (
        "sha256:07139b5500e9898285dc873af31b2f2c456f13ee72dba2f95e928dd71d18c44b"
    )


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        (1.0, b"1"),
        (-0.0, b"0"),
        (1.5, b"1.5"),
        (2.0**53, b"9007199254740992.0"),  # past exact integers, keep the float
        (True, b"true"),
        (None, b"null"),
        ((1, "a"), b'[1,"a"]'),
        ({"b": [], "a": {}}, b'{"a":{},"b":[]}'),
    ],
)
def test_canonical_encoding_of_json_values(value, encoded):
    assert canonical_json(value) == encoded


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_values_without_a_canonical_form_are_refused(value):
    with pytest.raises(CanonicalFormError):
        canonical_json({"x": value})


@pytest.mark.parametrize(
    "value",
    [{1: "a"}, {"when": datetime(2026, 1, 1, tzinfo=UTC)}, {"raw": b"\x00"}, {"tags": {"a"}}],
)
def test_types_that_could_encode_several_ways_are_refused(value):
    with pytest.raises(CanonicalFormError):
        canonical_json(value)


def test_keys_that_collapse_under_unicode_normalisation_are_refused():
    # Two spellings of the same key would silently overwrite one another.
    with pytest.raises(CanonicalFormError, match="normalisation"):
        canonical_json({"é": 1, "é": 2})


def test_keys_are_normalised_too():
    assert canonical_json({"é": 1}) == canonical_json({"é": 1})


def test_domains_separate_identical_content():
    assert digest_json("prompt", {"a": 1}) != digest_json("policy", {"a": 1})


def test_an_unknown_domain_is_refused():
    with pytest.raises(ValueError, match="unknown digest domain"):
        digest_bytes("hallmark", b"{}")


def test_a_model_digest_needs_a_real_sha256():
    with pytest.raises(ValueError):
        model_digest("ABC", None)
    with pytest.raises(ValueError):
        model_digest("A" * 64, None)  # uppercase hex is a different string


def test_jsonl_lines_must_be_objects():
    with pytest.raises(CanonicalFormError, match="item 1"):
        canonical_jsonl([{"a": 1}, [1, 2]])


def test_jsonl_is_sorted_and_keeps_duplicates():
    assert canonical_jsonl([{"b": 2}, {"a": 1}, {"b": 2}]) == b'{"a":1}\n{"b":2}\n{"b":2}\n'
    assert canonical_jsonl([]) == b""


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"weights" * 1000)
    assert file_sha256(path, chunk_size=7) == hashlib.sha256(b"weights" * 1000).hexdigest()


def test_digest_shape_helpers():
    assert is_digest(POLICY_DIGEST)
    assert not is_digest("sha256:" + "G" * 64)
    assert not is_digest(POLICY_DIGEST[:-1])
    assert not is_digest("md5:" + "0" * 64)
    assert short(POLICY_DIGEST) == "sha256:8c79d6dc09cd"
