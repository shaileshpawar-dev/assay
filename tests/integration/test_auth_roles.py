"""Role-based access: who may read, who may write, who may decide.

Three roles -- viewer, engineer, approver -- and one rule each: reads need a
viewer (or nobody, when anonymous reads are on), writes need an engineer, and
the decisions that put a model in front of users need an approver.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from assay.api.security import ApiKeyBackend, required_role, route_path
from assay.core.config import ApiKey, SecurityConfig

KEYS = {
    "viewer": "viewer-key-0001",
    "engineer": "engineer-key-0002",
    "approver": "approver-key-0003",
}


def _client(settings, anonymous_read: bool = True, root_path: str = "") -> TestClient:
    from assay.api.main import create_app

    security = settings.security.model_copy(
        update={
            "auth_backend": "api_key",
            "anonymous_read": anonymous_read,
            "api_keys": [
                ApiKey(key=key, role=role, name=f"{role}-bot") for role, key in KEYS.items()
            ],
        }
    )
    app = create_app(settings.model_copy(update={"security": security}))
    return TestClient(app, root_path=root_path)


def _key(role: str) -> dict[str, str]:
    return {"X-API-Key": KEYS[role]}


APPROVE = "/api/v1/models/no_such_model/versions/1/approve"
WRITE = "/api/v1/alerts/acknowledge-all"


@pytest.fixture
def secured(clean_singletons, settings):
    with _client(settings) as client:
        yield client


@pytest.fixture
def locked(clean_singletons, settings):
    with _client(settings, anonymous_read=False) as client:
        yield client


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #
def test_anonymous_reads_are_allowed_when_configured(secured):
    assert secured.get("/api/v1/models").status_code == 200


def test_anonymous_reads_are_refused_when_locked(locked):
    response = locked.get("/api/v1/models")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "authentication_failed"
    assert locked.get("/api/v1/models", headers=_key("viewer")).status_code == 200


def test_public_paths_stay_open_when_locked(locked):
    for path in ("/health/live", "/dashboard", "/openapi.json"):
        assert locked.get(path).status_code == 200, path


def test_an_invalid_key_is_refused_even_for_reads(secured):
    response = secured.get("/api/v1/models", headers={"X-API-Key": "not-a-key"})
    assert response.status_code == 401


def test_a_non_ascii_key_is_refused_not_crashed(secured):
    response = secured.get("/api/v1/models", headers={"X-API-Key": "clé".encode()})
    assert response.status_code == 401


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #
def test_a_write_without_a_key_is_refused(secured):
    response = secured.post(WRITE)
    assert response.status_code == 401
    assert "X-API-Key" in response.json()["error"]["message"]


def test_a_viewer_cannot_write(secured):
    response = secured.post(WRITE, headers=_key("viewer"))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "authorization_failed"


@pytest.mark.parametrize("role", ["engineer", "approver"])
def test_engineers_and_approvers_can_write(secured, role):
    assert secured.post(WRITE, headers=_key(role)).status_code == 200


# --------------------------------------------------------------------------- #
# Governance decisions
# --------------------------------------------------------------------------- #
def test_an_engineer_cannot_approve(secured):
    response = secured.post(
        APPROVE, json={"target_stage": "Staging"}, headers=_key("engineer")
    )
    assert response.status_code == 403
    assert "approver role" in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/v1/policies", {"name": "default", "policy": "thresholds: {min_f1: 0.1}"}),
        ("/api/v1/artifacts/policy", {"name": "default", "content": {"thresholds": {}}}),
    ],
)
def test_an_engineer_cannot_set_the_policy(secured, path, body):
    response = secured.post(path, json=body, headers=_key("engineer"))

    assert response.status_code == 403
    assert "approver role" in response.json()["error"]["message"]
    assert secured.get("/api/v1/policies").json()["active"]["source"] == "profile"


def test_an_approver_sets_the_policy(secured):
    response = secured.post(
        "/api/v1/policies",
        json={"name": "default", "policy": "thresholds: {min_f1: 0.1}"},
        headers=_key("approver"),
    )

    assert response.status_code == 201, response.text
    assert response.json()["author"] == "approver-bot"


def test_an_approver_reaches_the_decision(secured):
    # Past authorization, the handler answers for the missing model itself.
    response = secured.post(
        APPROVE, json={"target_stage": "Staging"}, headers=_key("approver")
    )
    assert response.status_code not in (401, 403), response.text


@pytest.mark.parametrize(
    ("method", "path", "role"),
    [
        ("GET", "/api/v1/models", "viewer"),
        ("GET", "/api/v1/artifacts", "viewer"),
        ("GET", "/api/v1/artifacts/prompt/p/versions/1", "viewer"),
        ("POST", "/api/v1/artifacts/prompt", "engineer"),
        ("POST", "/api/v1/artifacts/prompt/p/versions/1/render", "engineer"),
        ("GET", "/api/v1/artifacts/golden_set/g/versions/1/splits/eval", "viewer"),
        ("POST", "/api/v1/artifacts/golden_set", "engineer"),
        ("GET", "/api/v1/policies", "viewer"),
        ("GET", "/api/v1/policies/default", "viewer"),
        ("POST", "/api/v1/policies", "approver"),
        ("POST", "/api/v1/policies/", "approver"),
        ("POST", "/api/v1/artifacts/policy", "approver"),
        ("POST", "/api/v1/predict", "engineer"),
        ("POST", "/api/v1/deployments/rollback", "engineer"),
        ("POST", "/api/v1/models/m/versions/3/approve", "approver"),
        ("POST", "/api/v1/models/m/versions/3/reject", "approver"),
        ("POST", "/api/v1/models/m/versions/3/stage", "approver"),
        ("POST", "/api/v1/models/m/versions/3/approve/", "approver"),
        ("GET", "/health/live", None),
        ("GET", "/static/js/core.js", None),
    ],
)
def test_required_role_per_route(method, path, role):
    assert required_role(method, path) == role


# --------------------------------------------------------------------------- #
# Behind a path prefix
# --------------------------------------------------------------------------- #
# `uvicorn --root-path /assay` puts the prefix in the request path as well as in
# root_path, and the router strips it before matching. Authorization has to
# judge the same path the router runs, or a prefixed approval reads as an
# ordinary write that any engineer may make.
PREFIX = "/assay"


def test_a_path_prefix_cannot_turn_an_approval_into_an_ordinary_write(
    clean_singletons, settings
):
    with _client(settings, root_path=PREFIX) as client:
        response = client.post(
            PREFIX + APPROVE, json={"target_stage": "Staging"}, headers=_key("engineer")
        )
    assert response.status_code == 403, response.text


def test_public_paths_stay_open_behind_a_prefix(clean_singletons, settings):
    with _client(settings, anonymous_read=False, root_path=PREFIX) as client:
        assert client.get(PREFIX + "/health/live").status_code == 200
        assert client.get(PREFIX + "/api/v1/models").status_code == 401


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        ({"path": "/api/v1/models", "root_path": ""}, "/api/v1/models"),
        ({"path": "/assay/api/v1/models", "root_path": "/assay"}, "/api/v1/models"),
        ({"path": "/assay", "root_path": "/assay"}, "/"),
        # Only a whole path segment is a prefix.
        ({"path": "/assayer/api", "root_path": "/assay"}, "/assayer/api"),
        # A server that does not prepend root_path to path.
        ({"path": "/api/v1/models", "root_path": "/assay"}, "/api/v1/models"),
    ],
)
def test_route_path_strips_only_a_mount_prefix(scope, expected):
    assert route_path(scope) == expected


# --------------------------------------------------------------------------- #
# Identity and secrecy
# --------------------------------------------------------------------------- #
def test_the_audit_actor_is_the_key_name_never_the_key():
    backend = ApiKeyBackend([ApiKey(key="secret-value-9", role="engineer", name="ci-bot")])
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(b"x-api-key", b"secret-value-9")],
        }
    )
    principal = backend.authenticate(request)
    assert principal.subject == "ci-bot" and principal.role == "engineer"

    unnamed = ApiKeyBackend([ApiKey(key="secret-value-9")]).authenticate(request)
    assert unnamed.subject.startswith("key:") and "secret-value-9" not in unnamed.subject


def test_plain_string_keys_keep_full_permissions():
    security = SecurityConfig(auth_backend="api_key", api_keys=["older-key"])
    assert security.api_keys[0].role == "approver"


def test_the_config_endpoint_never_returns_a_key(secured):
    body = secured.get("/api/v1/config").json()
    assert body["security"]["auth_backend"] in ("api_key", "none")
    for value in KEYS.values():
        assert value not in secured.get("/api/v1/config").text


def test_settings_redaction_hides_every_key(settings):
    security = settings.security.model_copy(
        update={"api_keys": [ApiKey(key="top-secret-1", role="approver", name="ops")]}
    )
    redacted = settings.model_copy(update={"security": security}).redacted()
    assert redacted["security"]["api_keys"] == [
        {"name": "ops", "role": "approver", "key": "***redacted***"}
    ]
