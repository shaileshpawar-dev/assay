"""The Assay Zoo manifest, its status endpoint, and derived de-duplication."""

from __future__ import annotations

import pandas as pd
import pytest

from assay.hub.licences import classify_licence
from assay.hub.zoo import ZooManifest, load_manifest


def test_the_committed_manifest_is_valid_and_varied():
    zoo = load_manifest()
    assert len(zoo.models) >= 20
    assert len({m.domain for m in zoo.models}) >= 6
    for entry in zoo.models:
        assert entry.name.startswith("zoo-")
        if entry.source == "openml":
            assert entry.ref.isdigit()


def test_duplicate_names_are_refused():
    entry = {
        "name": "zoo-a",
        "domain": "health",
        "title": "Some model",
        "description": "Something long enough.",
        "source": "openml",
        "ref": "1",
        "target": "y",
    }
    with pytest.raises(ValueError, match="duplicate"):
        ZooManifest.model_validate({"version": 1, "models": [entry, entry]})


def test_openml_public_licence_is_allowed_by_default(settings):
    # Every zoo dataset is OpenML "Public"; the default policy must take it.
    assert classify_licence("Public") in settings.hub.allowed_licence_classes


def test_zoo_status_reports_every_entry_as_not_built_on_a_fresh_platform(api_client):
    body = api_client.get("/api/v1/hub/zoo").json()
    assert body["counts"] == {"not_built": len(load_manifest().models)}
    assert all("predict_path" not in m for m in body["models"])


def _upload(client, frame: pd.DataFrame, name: str) -> str:
    raw = frame.to_csv(index=False).encode()
    reply = client.post(
        f"/api/v1/datasets/upload?filename={name}.csv&dataset_name={name}&validate=false",
        content=raw,
        headers={"Content-Type": "text/csv"},
    )
    assert reply.status_code == 201, reply.text
    return reply.json()["version"]


def test_deduplicate_derives_a_linked_version_and_leaves_the_original(api_client):
    frame = pd.DataFrame({"a": [1, 1, 1, 2, 3], "y": [0, 0, 0, 1, 0]})
    original = _upload(api_client, frame, "dupes")

    reply = api_client.post(
        f"/api/v1/datasets/{original}/derive", json={"drop_duplicates": True}
    )
    assert reply.status_code == 201
    body = reply.json()
    assert body["derived"] is True
    assert body["dropped"] == 2
    assert body["parent_version"] == original

    derived = api_client.get(f"/api/v1/datasets/{body['version']}").json()
    assert derived["n_rows"] == 3
    assert derived["parent_version"] == original
    assert "dropped 2 duplicate" in derived["description"]
    assert api_client.get(f"/api/v1/datasets/{original}").json()["n_rows"] == 5


def test_deduplicate_without_duplicates_returns_the_same_version(api_client):
    frame = pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]})
    original = _upload(api_client, frame, "clean")
    body = api_client.post(
        f"/api/v1/datasets/{original}/derive", json={"drop_duplicates": True}
    ).json()
    assert body == {"version": original, "derived": False, "rows": 3, "dropped": 0}


def test_build_script_parses_its_own_arguments(capsys):
    from scripts.build_zoo import main

    with pytest.raises(SystemExit):
        main(["--only", "zoo-not-real"])
    assert "not in the zoo" in capsys.readouterr().err


def test_derive_drops_incomplete_rows_and_needs_a_choice(api_client):
    frame = pd.DataFrame({"a": [1, None, 3, 4], "y": [0, 1, None, 1]})
    original = _upload(api_client, frame, "gaps")
    assert api_client.post(f"/api/v1/datasets/{original}/derive", json={}).status_code == 422
    body = api_client.post(
        f"/api/v1/datasets/{original}/derive", json={"drop_missing_rows": True}
    ).json()
    assert body["rows"] == 2 and body["dropped"] == 2
