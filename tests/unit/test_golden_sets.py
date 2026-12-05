"""Golden sets: items content-addressed by split (docs/artifacts.md).

Covers what a golden set must declare (item schema, provenance, licence,
splits), how its digests behave (item order is irrelevant, every item change
counts), where its items are stored, and the check made on every read.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from assay.core.digest import canonical_json, canonical_jsonl, digest_bytes
from assay.core.exceptions import (
    ArtifactConflictError,
    ArtifactError,
    ArtifactNotFoundError,
    GoldenSetError,
)
from assay.core.storage import LocalArtifactStore
from assay.golden.sets import (
    load_manifest,
    parse_golden_set,
    read_jsonl,
    read_split,
    register_golden_set,
    spdx_expression,
    split_key,
)
from assay.registry.artifacts import ArtifactKind, ArtifactRepository
from assay.registry.kinds import canonical_content, register_artifact

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/golden_sets/support-triage/manifest.yaml"
)

ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "input": {"type": "string", "minLength": 1},
        "label": {"type": "string", "enum": ["yes", "no"]},
    },
    "required": ["input", "label"],
    "additionalProperties": False,
}


def _items(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"input": text, "label": label} for text, label in pairs]


SET = {
    "item_schema": ITEM_SCHEMA,
    "provenance": {"source": "written for these tests", "method": "labelled by hand"},
    "licence": "MIT",
    "languages": ["en"],
    "splits": {
        "eval": _items(("is the sky blue", "yes"), ("is fire cold", "no")),
        "anchor": _items(("is water wet", "yes")),
    },
}


@pytest.fixture
def repo(db):
    return ArtifactRepository(db)


@pytest.fixture
def store(tmp_path):
    return LocalArtifactStore(tmp_path / "store")


def _with(**changes):
    content = copy.deepcopy(SET)
    content.update(changes)
    return content


# --------------------------------------------------------------------------- #
# Licences
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "expression",
    [
        "MIT",
        "Apache-2.0",
        "CC-BY-4.0",
        "GPL-2.0+",
        "MIT OR Apache-2.0",
        "(MIT AND BSD-3-Clause) OR CC0-1.0",
        "GPL-2.0-only WITH Classpath-exception-2.0",
        "LicenseRef-internal-tickets",
        "DocumentRef-spdx-tool:LicenseRef-MIT-style",
    ],
)
def test_spdx_expressions_are_accepted(expression):
    assert spdx_expression(expression) == expression


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "MIT OR",
        "AND MIT",
        "(MIT",
        "MIT)",
        "MIT Apache-2.0",
        "()",
        "MIT OR (",
        "MIT/BSD",
        "MIT AND AND",
        "MIT OR WITH",
        "mit or apache-2.0",
    ],
)
def test_malformed_licence_expressions_are_refused(expression):
    with pytest.raises(ValueError, match="not an SPDX licence expression"):
        spdx_expression(expression)


@pytest.mark.parametrize("expression", ["NOASSERTION", "NONE", "MIT OR NOASSERTION", "none"])
def test_an_unknown_licence_is_refused(expression):
    with pytest.raises(ValueError, match="licence must be known"):
        spdx_expression(expression)


# --------------------------------------------------------------------------- #
# What a golden set must declare
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"provenance": {}}, "provenance.source: Field required"),
        ({"provenance": {"source": ""}}, "provenance.source"),
        ({"provenance": {"source": "x", "by": "y"}}, "provenance.by: Extra inputs"),
        ({"licence": "NOASSERTION"}, "licence must be known"),
        ({"splits": {}}, "at least one split"),
        ({"splits": {"eval": []}}, "the eval split is empty"),
        ({"splits": {"train": _items(("a", "yes"))}}, "splits.train"),
        ({"languages": []}, "languages"),
        ({"languages": ["English"]}, "languages.0"),
        ({"item_schema": {"type": "array"}}, 'must describe an object ("type": "object")'),
        ({"item_schema": {"type": "object", "minProperties": -1}}, "not a valid JSON Schema"),
        (
            {"item_schema": {"type": "object", "$ref": "https://example.com/item.json"}},
            "points outside the schema",
        ),
        ({"owner": "someone"}, "owner: Extra inputs"),
    ],
)
def test_a_golden_set_missing_what_it_must_declare_is_refused(changes, reason):
    content = _with(**changes)
    with pytest.raises(GoldenSetError, match="not valid") as caught:
        parse_golden_set(content)
    assert reason in caught.value.message


def test_the_item_schema_is_required():
    content = _with()
    del content["item_schema"]
    with pytest.raises(GoldenSetError, match="item_schema: Field required"):
        parse_golden_set(content)


def test_items_that_do_not_fit_the_item_schema_are_refused_by_position(repo, store):
    # The valid anchor split is not stored either: every split is checked first.
    content = _with(
        splits={
            "anchor": _items(("fine", "yes")),
            "eval": [*_items(("fine", "yes")), {"input": "", "label": "maybe"}],
        }
    )

    with pytest.raises(GoldenSetError, match="item schema") as caught:
        register_golden_set(repo, "qa-set", content, store=store)

    assert caught.value.details["problems"] == [
        "eval[1]/input: '' should be non-empty",
        "eval[1]/label: 'maybe' is not one of ['yes', 'no']",
    ]
    assert repo.versions("golden_set", "qa-set") == []
    assert store.list() == []


def test_an_item_without_a_canonical_form_is_refused(repo, store):
    content = _with(
        item_schema={"type": "object"}, splits={"eval": [{"input": "x", "score": math.nan}]}
    )
    with pytest.raises(GoldenSetError, match=r"eval\[0\]: NaN"):
        register_golden_set(repo, "qa-set", content, store=store)


# --------------------------------------------------------------------------- #
# Registration and digests
# --------------------------------------------------------------------------- #
def test_registering_stores_each_split_under_its_digest(repo, store):
    record, created = register_golden_set(repo, "qa-set", SET, author="alice", store=store)

    assert created
    assert (record.kind, record.name, record.version, record.author) == (
        ArtifactKind.GOLDEN_SET,
        "qa-set",
        1,
        "alice",
    )
    assert sorted(record.content["splits"]) == ["anchor", "eval"]
    for split, items in SET["splits"].items():
        info = record.content["splits"][split]
        payload = canonical_jsonl(items)
        assert info == {"digest": digest_bytes("golden_split", payload), "items": len(items)}
        assert store.get_bytes(split_key("qa-set", info["digest"])) == payload
    assert record.storage_uri == store.uri("golden_sets/qa-set")
    assert record.verify()


def test_the_record_holds_digests_and_declarations_not_items(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)

    assert set(record.content) == {
        "item_schema",
        "provenance",
        "licence",
        "languages",
        "splits",
    }
    assert "is the sky blue" not in json.dumps(record.content)
    assert record.content["provenance"] == {
        "source": "written for these tests",
        "method": "labelled by hand",
    }


def test_item_order_does_not_change_any_digest(repo, store):
    first, _ = register_golden_set(repo, "qa-set", SET, store=store)
    shuffled = _with(splits={k: list(reversed(v)) for k, v in SET["splits"].items()})
    shuffled["languages"] = ["en", "en"]

    again, created = register_golden_set(repo, "qa-set", shuffled, store=store)

    assert not created
    assert (again.version, again.digest) == (1, first.digest)


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c["splits"]["eval"][0].update(label="no"),
        lambda c: c["splits"]["eval"].append({"input": "is ice cold", "label": "yes"}),
        lambda c: c["splits"]["eval"].pop(),
        lambda c: c["splits"]["eval"].append(dict(c["splits"]["eval"][0])),
        lambda c: c["splits"].update(calibration=c["splits"].pop("anchor")),
        lambda c: c.update(licence="Apache-2.0"),
        lambda c: c["provenance"].update(collected="2026-12"),
        lambda c: c.update(languages=["en", "ja"]),
        lambda c: c["item_schema"].update(minProperties=1),
    ],
    ids=[
        "relabel",
        "add",
        "remove",
        "duplicate",
        "move-split",
        "licence",
        "provenance",
        "languages",
        "schema",
    ],
)
def test_every_change_to_items_or_declarations_is_a_new_version(repo, store, change):
    first, _ = register_golden_set(repo, "qa-set", SET, store=store)
    content = copy.deepcopy(SET)
    change(content)

    second, created = register_golden_set(repo, "qa-set", content, store=store)

    assert created
    assert second.version == 2
    assert second.digest != first.digest


def test_description_is_metadata_not_content(repo, store):
    first, _ = register_golden_set(repo, "qa-set", SET, description="v1", store=store)
    again, created = register_golden_set(repo, "qa-set", SET, description="other", store=store)

    assert not created
    assert again.digest == first.digest
    assert again.metadata == {"description": "v1"}


def test_items_repeated_within_or_shared_across_splits_are_noted(repo, store):
    shared = {"input": "is the sky blue", "label": "yes"}
    content = _with(
        splits={
            "eval": [shared, shared, *_items(("is fire cold", "no"))],
            "calibration": [shared, *_items(("is snow hot", "no"))],
        }
    )

    record, _ = register_golden_set(repo, "qa-set", content, store=store)

    assert record.metadata == {
        "repeated_items": {"eval": 1},
        "shared_items": {"calibration/eval": 1},
    }
    assert record.content["splits"]["eval"]["items"] == 3


def test_a_clean_set_notes_nothing(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)
    assert record.metadata == {}


def test_register_artifact_sends_golden_sets_to_the_store(repo, store):
    record, created = register_artifact(
        repo, "golden_set", "qa-set", SET, description="via kinds", author="bob", store=store
    )

    assert created
    assert record.metadata == {"description": "via kinds"}
    assert read_split(record, "anchor", store) == SET["splits"]["anchor"]


def test_golden_set_content_has_no_store_free_canonical_form():
    with pytest.raises(ArtifactError, match="register it with register_artifact"):
        canonical_content(ArtifactKind.GOLDEN_SET, SET)


@pytest.mark.parametrize("name", ["QA", "x", "has space", "../escape"])
def test_golden_set_names_follow_the_artifact_rule(repo, store, name):
    with pytest.raises(ArtifactError, match="artifact names"):
        register_golden_set(repo, name, SET, store=store)
    assert store.list() == []


# --------------------------------------------------------------------------- #
# Reading a split back
# --------------------------------------------------------------------------- #
def test_a_split_reads_back_in_canonical_order(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)

    items = read_split(record, "eval", store)

    assert items == sorted(SET["splits"]["eval"], key=canonical_json)


def test_a_tampered_split_is_refused_on_read(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)
    key = split_key("qa-set", record.content["splits"]["eval"]["digest"])
    path = store.local_path(key)
    path.write_bytes(path.read_bytes().replace(b'"no"', b'"yes"'))

    with pytest.raises(ArtifactConflictError, match="no longer match their digest"):
        read_split(record, "eval", store)
    # The other split is untouched and still reads.
    assert read_split(record, "anchor", store) == SET["splits"]["anchor"]


def test_registering_again_repairs_a_tampered_split(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)
    key = split_key("qa-set", record.content["splits"]["eval"]["digest"])
    store.local_path(key).write_bytes(b"{}\n")

    register_golden_set(repo, "qa-set", SET, store=store)

    assert read_split(record, "eval", store) == sorted(
        SET["splits"]["eval"], key=canonical_json
    )


def test_a_tampered_record_is_refused_before_its_items_are_read(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)
    forged = record.model_copy(update={"content": {**record.content, "licence": "Apache-2.0"}})

    with pytest.raises(ArtifactConflictError, match="record of golden_set/qa-set/1"):
        read_split(forged, "eval", store)


def test_a_missing_split_file_is_not_found(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)
    store.delete(split_key("qa-set", record.content["splits"]["eval"]["digest"]))

    with pytest.raises(ArtifactNotFoundError, match="missing from the artifact store"):
        read_split(record, "eval", store)


def test_a_split_the_set_does_not_have_is_not_found(repo, store):
    record, _ = register_golden_set(repo, "qa-set", SET, store=store)

    with pytest.raises(ArtifactNotFoundError, match="no 'calibration' split") as caught:
        read_split(record, "calibration", store)
    assert caught.value.details["available"] == ["anchor", "eval"]


def test_only_golden_sets_have_splits(repo, store):
    prompt, _ = repo.register("prompt", "qa-set", {"template": "hi"})
    with pytest.raises(GoldenSetError, match="not a golden set"):
        read_split(prompt, "eval", store)


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #
def test_jsonl_skips_blank_lines_and_tolerates_a_byte_order_mark(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_bytes('﻿{"a": 1}\n\n  \n{"b": "日本語"}\r\n'.encode())

    assert read_jsonl(path) == [{"a": 1}, {"b": "日本語"}]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ('{"a": 1}\n{"a":\n', "line 2 is not JSON"),
        ('{"a": 1}\n[1, 2]\n', "line 2 is not a JSON object"),
    ],
)
def test_jsonl_names_the_line_that_is_wrong(tmp_path, text, reason):
    path = tmp_path / "items.jsonl"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(GoldenSetError, match=reason):
        read_jsonl(path)


def _manifest(tmp_path: Path, splits: object) -> Path:
    path = tmp_path / "set" / "manifest.yaml"
    path.parent.mkdir(exist_ok=True)
    body = {**{k: v for k, v in SET.items() if k != "splits"}, "splits": splits}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_a_manifest_reads_each_split_file_relative_to_itself(tmp_path):
    path = _manifest(tmp_path, {"eval": "eval.jsonl"})
    (path.parent / "eval.jsonl").write_text(
        "".join(json.dumps(i) + "\n" for i in SET["splits"]["eval"]), encoding="utf-8"
    )

    content = load_manifest(path)

    assert content["splits"] == {"eval": SET["splits"]["eval"]}
    assert parse_golden_set(content).licence == "MIT"


@pytest.mark.parametrize(
    ("splits", "reason"),
    [
        ({"eval": "../outside.jsonl"}, "lies outside"),
        ({"eval": "missing.jsonl"}, "does not exist"),
        ({"eval": [{"input": "inline", "label": "yes"}]}, "a JSON Lines file for each split"),
        ("eval.jsonl", "a JSON Lines file for each split"),
    ],
)
def test_a_manifest_refuses_splits_it_cannot_read_safely(tmp_path, splits, reason):
    (tmp_path / "outside.jsonl").write_text(
        '{"input": "x", "label": "yes"}\n', encoding="utf-8"
    )
    path = _manifest(tmp_path, splits)
    with pytest.raises(GoldenSetError, match=reason):
        load_manifest(path)


def test_the_example_golden_set_registers_and_reads_back(repo, store):
    content = load_manifest(EXAMPLE)

    record, created = register_golden_set(repo, "support-triage", content, store=store)

    assert created
    assert record.content["licence"] == "MIT"
    assert record.content["languages"] == ["en", "ja"]
    assert {s: i["items"] for s, i in record.content["splits"].items()} == {
        "calibration": 5,
        "anchor": 3,
        "eval": 6,
    }
    assert record.metadata == {}  # no item repeated or shared between splits
    japanese = [i for i in read_split(record, "eval", store) if i["language"] == "ja"]
    assert len(japanese) == 3
