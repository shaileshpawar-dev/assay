"""Digest properties, checked over generated content (Hypothesis).

The Phase 1 gate: identical content always gives the same digest, and one
changed byte always gives a different one. "Identical" is meant the way a
release decision means it -- key order, Unicode normal form and the order of a
golden set's items are presentation, not content.
"""

from __future__ import annotations

import hashlib
import json
import string
import unicodedata

from hypothesis import given, settings
from hypothesis import strategies as st

from assay.core.digest import (
    DOMAINS,
    canonical_json,
    canonical_jsonl,
    digest_bytes,
    digest_json,
    file_sha256,
    model_digest,
)

# Exact properties: no statistics, nothing to flake. No example database, so a
# run leaves no files behind.
EXACT = settings(max_examples=200, deadline=None, database=None)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# Keys are NFC so that two distinct keys can never collapse into one.
keys = st.text(max_size=12).map(_nfc)
scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**70), max_value=2**70)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=24)
)
values = st.recursive(
    scalars,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(keys, inner, max_size=4),
    max_leaves=24,
)
documents = st.dictionaries(keys, values, max_size=8)
items = st.dictionaries(keys, scalars, min_size=1, max_size=5)
domains = st.sampled_from(sorted(DOMAINS))


def _reorder(value):
    """The same document with every object's keys in reverse order."""
    if isinstance(value, dict):
        return {k: _reorder(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [_reorder(v) for v in value]
    return value


def _decompose(value):
    """The same document with every string in NFD instead of NFC."""
    if isinstance(value, str):
        return unicodedata.normalize("NFD", value)
    if isinstance(value, dict):
        return {unicodedata.normalize("NFD", k): _decompose(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decompose(v) for v in value]
    return value


# --------------------------------------------------------------------------- #
# Identical content, identical digest
# --------------------------------------------------------------------------- #
@EXACT
@given(domains, documents)
def test_key_order_never_changes_a_digest(domain, document):
    assert digest_json(domain, _reorder(document)) == digest_json(domain, document)


@EXACT
@given(domains, documents)
def test_unicode_normal_form_never_changes_a_digest(domain, document):
    # Japanese and accented text arrive in either form depending on the editor.
    assert digest_json(domain, _decompose(document)) == digest_json(domain, document)


@EXACT
@given(documents)
def test_the_canonical_form_is_stable_under_a_round_trip(document):
    encoded = canonical_json(document)
    assert canonical_json(json.loads(encoded)) == encoded


@EXACT
@given(st.lists(items, max_size=12), st.randoms(use_true_random=False))
def test_golden_item_order_never_changes_a_split_digest(split, rng):
    shuffled = list(split)
    rng.shuffle(shuffled)
    assert digest_bytes("golden_split", canonical_jsonl(shuffled)) == digest_bytes(
        "golden_split", canonical_jsonl(split)
    )


@EXACT
@given(st.binary(max_size=4096), st.integers(min_value=1, max_value=64))
def test_a_file_hashes_the_same_whatever_the_read_size(tmp_path_factory, data, chunk):
    path = tmp_path_factory.mktemp("blob") / "model.joblib"
    path.write_bytes(data)
    assert file_sha256(path, chunk_size=chunk) == hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# One changed byte, a different digest
# --------------------------------------------------------------------------- #
@EXACT
@given(st.binary(min_size=1, max_size=4096), st.data())
def test_one_changed_byte_in_a_model_file_changes_its_digest(data, draw):
    index = draw.draw(st.integers(min_value=0, max_value=len(data) - 1))
    replacement = draw.draw(
        st.integers(min_value=0, max_value=255).filter(lambda b: b != data[index])
    )
    changed = data[:index] + bytes([replacement]) + data[index + 1 :]
    signature = {"features": [{"name": "x1", "dtype": "float"}]}

    before = model_digest(hashlib.sha256(data).hexdigest(), signature)
    after = model_digest(hashlib.sha256(changed).hexdigest(), signature)
    assert before != after


@EXACT
@given(domains, documents, st.data())
def test_one_changed_byte_in_canonical_content_changes_its_digest(domain, document, draw):
    payload = canonical_json(document)
    index = draw.draw(st.integers(min_value=0, max_value=len(payload) - 1))
    replacement = draw.draw(
        st.integers(min_value=0, max_value=255).filter(lambda b: b != payload[index])
    )
    changed = payload[:index] + bytes([replacement]) + payload[index + 1 :]
    assert digest_bytes(domain, changed) != digest_bytes(domain, payload)


printable = st.text(
    alphabet=string.ascii_letters + string.digits + " {}._-", min_size=1, max_size=200
)


@EXACT
@given(printable, st.data())
def test_one_changed_character_in_a_prompt_template_changes_its_digest(template, draw):
    index = draw.draw(st.integers(min_value=0, max_value=len(template) - 1))
    other = draw.draw(
        st.sampled_from(string.ascii_letters).filter(lambda c: c != template[index])
    )
    edited = template[:index] + other + template[index + 1 :]
    body = {
        "template": template,
        "parameters": {"temperature": 0},
        "target_route": "llm/scorer",
    }
    assert digest_json("prompt", {**body, "template": edited}) != digest_json("prompt", body)


@EXACT
@given(st.floats(min_value=0, max_value=1), st.floats(min_value=0, max_value=1))
def test_any_changed_threshold_changes_a_policy_digest(threshold, other):
    # Only the value matters: 0.5 and 0.50 are the same threshold.
    same_value = threshold == other
    before = digest_json("policy", {"thresholds": {"min_roc_auc": threshold}})
    after = digest_json("policy", {"thresholds": {"min_roc_auc": other}})
    assert (before == after) == same_value


@EXACT
@given(st.lists(items, min_size=1, max_size=12), st.data())
def test_one_changed_golden_item_changes_its_split_digest(split, draw):
    index = draw.draw(st.integers(min_value=0, max_value=len(split) - 1))
    edited = [dict(item) for item in split]
    # Longer than any generated key, so it is always a new field.
    edited[index]["__assay_edited__"] = draw.draw(st.integers())
    assert digest_bytes("golden_split", canonical_jsonl(edited)) != digest_bytes(
        "golden_split", canonical_jsonl(split)
    )


@EXACT
@given(st.lists(items, min_size=1, max_size=12))
def test_a_duplicated_golden_item_changes_its_split_digest(split):
    # A golden set is a multiset: twice the same item weighs twice in an estimate.
    assert digest_bytes("golden_split", canonical_jsonl([*split, split[0]])) != digest_bytes(
        "golden_split", canonical_jsonl(split)
    )


@EXACT
@given(documents, st.lists(domains, min_size=2, max_size=2, unique=True))
def test_the_same_content_in_two_domains_never_shares_a_digest(document, pair):
    first, second = pair
    assert digest_json(first, document) != digest_json(second, document)
