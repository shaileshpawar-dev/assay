"""Routes over HTTP and the CLI (docs/hallmarks.md, Routes and Enforcement).

A route points at hallmarks, never at artifacts. These drive the real app: a
trained model is hallmarked, promoted through its route, served under its
hallmark, rolled back, refused the moment its hallmark stops being valid, and
-- if it was serving before routes existed -- adopted.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.integration]

# The test profile's bar, so a policy that only adds a rule changes nothing else.
NEEDS_A_PERSON = """\
thresholds: {min_f1: 0.30, min_roc_auc: 0.55, max_inference_latency_ms: 5000}
comparison: {min_improvement: 0.001}
approval: {require_manual_approval: true}
"""


@pytest.fixture
def trained(api_client, registry, settings, valid_frame, tmp_path):
    """A trained model with its artifact record, and no hallmark yet."""
    import assay.data.versioning as versioning
    from assay.data.versioning import DatasetRegistry
    from assay.schemas.model import TrainingRequest
    from assay.training.train import train_model

    path = tmp_path / "train.csv"
    valid_frame.to_csv(path, index=False)
    datasets = DatasetRegistry(settings)
    datasets.manifest_path = tmp_path / "versions.json"
    record = datasets.register(path, use_dvc=False)
    versioning._REGISTRY = datasets
    try:
        result = train_model(
            TrainingRequest(dataset_version=record.version, tune=False), registry=registry
        )
        yield api_client, settings.tracking.registered_model_name, result.registered_version
    finally:
        versioning._REGISTRY = None


def _hallmark(name, version, stage="production", force=False):
    from assay.release.decisions import HallmarkRequest, get_decision_service

    request = HallmarkRequest(kind="model", name=name, version=version, stage=stage)
    if force:
        return get_decision_service().force(
            request, actor="operator", reason="test: the gate cannot tell equal models apart"
        )
    return get_decision_service().request(request, actor="test")


def _twin(registry, name, version):
    """A new version of the same file, with its own artifact record."""
    from assay.core.storage import resolve_uri_to_local
    from assay.registry.artifacts import record_model_version

    live = registry.get(name, version)
    twin = registry.register(name, live.artifact_uri, metrics=live.metrics)
    record_model_version(twin, resolve_uri_to_local(live.artifact_uri))
    return twin.version


def _route(settings, name):
    from assay.registry.context import endpoint_for

    return endpoint_for(name, settings)


def _promote(client, route, hallmark_id, **extra):
    response = client.post(
        f"/api/v1/routes/{route}/promote",
        json={"hallmark_id": hallmark_id, "strategy": "direct", **extra},
    )
    assert response.status_code == 202, response.text
    # Jobs run inline under the test profile, so the deployment has finished.
    assert response.json()["job"]["status"] == "succeeded", response.json()["job"]
    return response.json()


def _predict(client, features):
    return client.post("/api/v1/predict", json={"features": features})


# --------------------------------------------------------------------------- #
# Promote, serve, roll back
# --------------------------------------------------------------------------- #
def test_a_route_is_promoted_to_a_hallmark_and_serves_under_it(
    trained, settings, sample_features
):
    client, name, version = trained
    hallmark = _hallmark(name, version)
    route = _route(settings, name)

    body = _promote(client, route, hallmark.id, reason="first release")
    assert body["hallmark_id"] == hallmark.id

    shown = client.get(f"/api/v1/routes/{route}").json()
    assert (shown["kind"], shown["current"]) == ("model", hallmark.id)
    assert shown["traffic"] == {hallmark.id: 100.0}
    assert shown["hallmarks"][hallmark.id]["serves"] is True
    assert {"traffic", "promote"} <= {change["action"] for change in shown["history"]}
    assert [r["name"] for r in client.get("/api/v1/routes").json()["routes"]] == [route]

    served = _predict(client, sample_features)
    assert served.status_code == 200, served.text
    assert served.json()["hallmark_id"] == hallmark.id
    # The stage reported is the hallmark's, not the one the model was loaded at.
    assert served.json()["model_stage"] == "Production"
    assert client.get("/api/v1/model").json()["model_stage"] == "Production"


def test_revoking_the_hallmark_stops_the_route_serving_at_once(
    trained, settings, sample_features
):
    client, name, version = trained
    hallmark = _hallmark(name, version)
    route = _route(settings, name)
    _promote(client, route, hallmark.id)
    assert _predict(client, sample_features).status_code == 200

    revoked = client.post(
        f"/api/v1/hallmarks/{hallmark.id}/revoke", json={"reason": "trained on leaked rows"}
    )
    assert revoked.status_code == 200, revoked.text

    refused = _predict(client, sample_features)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "no_valid_hallmark"
    assert "revoked" in refused.json()["error"]["message"]
    named = client.get(f"/api/v1/routes/{route}").json()["hallmarks"][hallmark.id]
    assert (named["serves"], named["status"]) == (False, "revoked")


def test_a_route_rolls_back_to_its_previous_hallmark(
    trained, registry, settings, sample_features
):
    client, name, first = trained
    route = _route(settings, name)
    one = _hallmark(name, first)
    _promote(client, route, one.id)

    second = _twin(registry, name, first)
    two = _hallmark(name, second, force=True)
    _promote(client, route, two.id)
    assert _predict(client, sample_features).json()["hallmark_id"] == two.id
    shown = client.get(f"/api/v1/routes/{route}").json()
    assert (shown["current"], shown["previous"]) == (two.id, one.id)
    assert shown["hallmarks"][two.id]["forced"] is True

    rolled = client.post(
        f"/api/v1/routes/{route}/rollback", json={"reason": "the forced model misbehaves"}
    )
    assert rolled.status_code == 200, rolled.text
    assert rolled.json()["rolled_back_to"] == first

    after = client.get(f"/api/v1/routes/{route}").json()
    assert (after["current"], after["previous"]) == (one.id, two.id)
    assert after["traffic"] == {one.id: 100.0}
    assert after["history"][0]["action"] == "rollback"
    assert _predict(client, sample_features).json()["hallmark_id"] == one.id


def test_a_route_refuses_a_hallmark_issued_for_another_route(trained):
    client, name, version = trained
    hallmark = _hallmark(name, version)

    response = client.post(
        "/api/v1/routes/assay-elsewhere/promote", json={"hallmark_id": hallmark.id}
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "hallmark_error"
    assert "covers route" in response.json()["error"]["message"]


def test_an_unknown_route_is_not_found(api_client):
    response = api_client.get("/api/v1/routes/nowhere")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "route_not_found"
    assert api_client.get("/api/v1/routes").json() == {"count": 0, "routes": []}


def test_a_deployment_can_name_its_hallmark(trained, settings):
    client, name, version = trained
    hallmark = _hallmark(name, version)

    response = client.post(
        "/api/v1/deployments",
        json={"model_version": version, "hallmark_id": hallmark.id, "strategy": "direct"},
    )
    assert response.status_code == 202, response.text
    assert response.json()["hallmark_id"] == hallmark.id
    route = client.get(f"/api/v1/routes/{_route(settings, name)}").json()
    assert route["current"] == hallmark.id

    staging = _hallmark(name, version, stage="staging")
    live = client.post(
        "/api/v1/deployments",
        json={"model_version": version, "hallmark_id": staging.id, "strategy": "direct"},
    )
    assert live.status_code == 409
    assert live.json()["error"]["code"] == "deployment_refused"


# --------------------------------------------------------------------------- #
# Approval issues the hallmark; the stage follows it
# --------------------------------------------------------------------------- #
def test_approval_issues_the_hallmark_and_the_stage_follows(trained):
    client, name, version = trained

    response = client.post(
        f"/api/v1/models/{name}/versions/{version}/approve",
        json={"target_stage": "Production", "comment": "ship it"},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["hallmark"]["status"] == "valid"
    assert body["hallmark"]["scope"]["stage"] == "production"
    assert body["model_version"]["stage"] == "Production"
    assert body["hallmark"]["id"] in body["decision"]["reason"]


def test_a_policy_that_needs_a_person_leaves_the_hallmark_pending(trained):
    client, name, version = trained
    registered = client.post(
        "/api/v1/policies", json={"name": "default", "policy": NEEDS_A_PERSON}
    )
    assert registered.status_code == 201, registered.text

    response = client.post(
        f"/api/v1/models/{name}/versions/{version}/approve",
        json={"target_stage": "Production"},
    )

    # Authentication is off, so nobody here can be told apart from the author.
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["hallmark"]["status"] == "pending"
    assert f"/api/v1/hallmarks/{body['hallmark']['id']}/approve" in body["detail"]
    assert body["model_version"]["stage"] == "Development"


# --------------------------------------------------------------------------- #
# Adoption, and the CLI
# --------------------------------------------------------------------------- #
def test_a_version_serving_from_before_routes_is_adopted(
    trained, registry, settings, sample_features, capsys
):
    """A model walked to Production the old way serves nothing until adopted."""
    from assay.cli import main
    from assay.schemas.common import ModelStage

    client, name, version = trained
    for stage in (ModelStage.VALIDATION, ModelStage.STAGING, ModelStage.PRODUCTION):
        registry.transition_stage(name, version, stage)

    refused = _predict(client, sample_features)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "no_valid_hallmark"
    assert "assay release adopt" in refused.json()["error"]["message"]

    assert main(["release", "adopt", "--dry-run"]) == 0
    assert "would_issue" in capsys.readouterr().out
    assert client.get("/api/v1/routes").json()["count"] == 0

    assert main(["release", "adopt"]) == 0
    route = client.get(f"/api/v1/routes/{_route(settings, name)}").json()
    [hallmark_id] = route["traffic"]
    assert route["current"] == hallmark_id
    assert route["history"][0]["action"] == "adopt"

    served = _predict(client, sample_features)
    assert served.status_code == 200, served.text
    assert served.json()["hallmark_id"] == hallmark_id

    capsys.readouterr()
    assert main(["release", "adopt"]) == 0
    assert "already written" in capsys.readouterr().out


def test_the_cli_shows_routes_and_has_no_deploy_override(trained, settings, capsys):
    from assay.cli import main

    client, name, version = trained
    hallmark = _hallmark(name, version)
    route = _route(settings, name)
    _promote(client, route, hallmark.id)
    capsys.readouterr()

    assert main(["routes", "list"]) == 0
    assert hallmark.id in capsys.readouterr().out
    assert main(["routes", "show", route, "--history", "5"]) == 0
    shown = capsys.readouterr().out
    assert hallmark.id in shown and "promote" in shown
    assert main(["routes", "show", "nowhere"]) == 1

    assert main(["deploy", "--version", str(version), "--force"]) == 2
    assert "assay hallmarks force model" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Staleness: the route reacts (docs/hallmarks.md, Staleness)
# --------------------------------------------------------------------------- #
def _two_releases(client, registry, settings, name, first):
    """v1 under a granted hallmark, then a twin under a forced one."""
    route = _route(settings, name)
    one = _hallmark(name, first)
    _promote(client, route, one.id)
    two = _hallmark(name, _twin(registry, name, first), force=True)
    _promote(client, route, two.id)
    return route, one, two


def test_a_revoked_hallmark_falls_back_to_the_previous_release(
    trained, registry, settings, sample_features
):
    client, name, first = trained
    route, one, two = _two_releases(client, registry, settings, name, first)
    assert _predict(client, sample_features).json()["hallmark_id"] == two.id

    revoked = client.post(
        f"/api/v1/hallmarks/{two.id}/revoke", json={"reason": "the forced fix misbehaves"}
    )
    assert revoked.status_code == 200, revoked.text

    served = _predict(client, sample_features)
    assert served.status_code == 200, served.text
    assert (served.json()["hallmark_id"], served.json()["model_version"]) == (one.id, first)
    after = client.get(f"/api/v1/routes/{route}").json()
    assert (after["current"], after["traffic"]) == (one.id, {one.id: 100.0})
    assert after["history"][0]["action"] == "rollback"
    assert after["history"][0]["actor"] == "system"


def test_a_new_policy_re_issues_the_serving_hallmark_without_an_outage(
    trained, settings, sample_features
):
    client, name, version = trained
    route = _route(settings, name)
    hallmark = _hallmark(name, version)
    _promote(client, route, hallmark.id)

    registered = client.post(
        "/api/v1/policies",
        json={
            "name": "default",
            "policy": NEEDS_A_PERSON.replace(
                "approval: {require_manual_approval: true}", "release: {max_age_days: 90}"
            ),
        },
    )
    assert registered.status_code == 201, registered.text

    shown = client.get(f"/api/v1/routes/{route}").json()
    successor = shown["current"]
    assert successor != hallmark.id
    assert shown["history"][0]["action"] == "supersede"
    old = client.get(f"/api/v1/hallmarks/{hallmark.id}").json()
    assert (old["status"], old["superseded_by"]) == ("superseded", successor)
    served = _predict(client, sample_features)
    assert served.status_code == 200, served.text
    assert served.json()["hallmark_id"] == successor


def test_a_tampered_record_is_refused_at_once_and_the_sweep_falls_back(
    trained, registry, settings, sample_features, capsys
):
    from assay.cli import main
    from assay.core.db import get_database

    client, name, first = trained
    _, one, two = _two_releases(client, registry, settings, name, first)

    # Someone edits the forced release's artifact record in the database.
    get_database().execute(
        "UPDATE artifacts SET metadata = '{\"edited\": true}', content = "
        "REPLACE(content, 'artifact_sha256', 'artifact_sha256 ') "
        "WHERE kind = 'model' AND name = ? AND version = ?",
        (name, two.artifact.version),
    )
    refused = _predict(client, sample_features)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "no_valid_hallmark"

    assert main(["release", "sweep", "--dry-run"]) == 0
    assert "1 would change" in capsys.readouterr().out
    assert main(["release", "sweep"]) == 0
    swept = capsys.readouterr().out
    assert two.id in swept and "rolled_back" in swept

    served = _predict(client, sample_features)
    assert served.status_code == 200, served.text
    assert served.json()["hallmark_id"] == one.id
    assert client.get(f"/api/v1/hallmarks/{two.id}").json()["status"] == "stale"
