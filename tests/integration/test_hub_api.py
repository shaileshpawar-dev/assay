"""The hub end to end, against the real source adapters over a fake network.

Each source is the production class with an ``httpx.MockTransport`` in place of
the internet, so the parsing of each site's replies is exercised too.
"""

from __future__ import annotations

import io
import json
import zipfile

import httpx
import pytest

from assay.api.security import required_role
from assay.hub.sources import set_source
from assay.hub.sources.huggingface import HuggingFaceSource
from assay.hub.sources.kaggle import KaggleSource

SHA = "a" * 40
WEIGHTS = b"\x00" * 2048


def _hf_routes(repos: dict[str, dict]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/models":
            items = [{"id": r, **meta["info"]} for r, meta in repos.items()]
            return httpx.Response(200, json=items)
        for ref, meta in repos.items():
            if path == f"/api/models/{ref}":
                return httpx.Response(200, json={"id": ref, "sha": SHA, **meta["info"]})
            if path == f"/api/models/{ref}/tree/{SHA}":
                tree = [
                    {
                        "type": "file",
                        "path": p,
                        "size": meta.get("declared", {}).get(p, len(b)),
                    }
                    for p, b in meta["files"].items()
                ]
                return httpx.Response(200, json=tree)
            prefix = f"/{ref}/resolve/{SHA}/"
            if path.startswith(prefix):
                return httpx.Response(200, content=meta["files"][path[len(prefix) :]])
        return httpx.Response(404)

    return httpx.MockTransport(handle)


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def _kaggle_routes(archive: bytes, licence: str = "CC0: Public Domain") -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Basic dGVzdDp0ZXN0"
        path = request.url.path
        if path == "/api/v1/datasets/list":
            return httpx.Response(
                200, json=[{"ref": "acme/churn", "title": "Churn", "licenseName": licence}]
            )
        if path == "/api/v1/datasets/view/acme/churn":
            return httpx.Response(
                200,
                json={
                    "ref": "acme/churn",
                    "title": "Churn",
                    "licenseName": licence,
                    "currentVersionNumber": 3,
                    "totalBytes": len(archive),
                },
            )
        if path == "/api/v1/datasets/download/acme/churn":
            assert request.url.params["datasetVersionNumber"] == "3"
            return httpx.Response(200, content=archive)
        return httpx.Response(404)

    return httpx.MockTransport(handle)


@pytest.fixture
def hub(api_client):
    yield api_client
    for name in ("huggingface", "kaggle", "openml"):
        set_source(name, None)


def _install_hf(repos):
    set_source("huggingface", HuggingFaceSource(token=None, transport=_hf_routes(repos)))


SAFE_REPO = {
    "acme/sentiment": {
        "info": {"tags": ["license:apache-2.0"], "pipeline_tag": "text-classification"},
        "files": {
            "model.safetensors": WEIGHTS,
            "config.json": b'{"labels": 2}',
            "pytorch_model.bin": b"\x80\x04pickle",
            ".gitattributes": b"*",
        },
    }
}


def test_a_safe_model_imports_with_provenance(hub):
    _install_hf(SAFE_REPO)
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "huggingface", "kind": "model", "ref": "acme/sentiment"},
    )
    assert reply.status_code == 202, reply.text
    import_id = reply.json()["import"]["id"]

    record = hub.get(f"/api/v1/hub/imports/{import_id}").json()
    assert record["status"] == "done", record
    assert record["revision"] == SHA
    assert record["licence_class"] == "permissive"
    assert {f["path"] for f in record["files"]} == {"model.safetensors", "config.json"}
    assert record["refused"] == ["pytorch_model.bin"]
    assert record["digest"].startswith("sha256:")
    assert all(len(f["sha256"]) == 64 for f in record["files"])
    assert record["total_bytes"] == len(WEIGHTS) + len(b'{"labels": 2}')

    # Importing the same revision again reuses the record.
    again = hub.post(
        "/api/v1/hub/imports",
        json={"source": "huggingface", "kind": "model", "ref": "acme/sentiment"},
    )
    assert again.status_code == 200
    assert again.json()["reused"] is True
    assert again.json()["import"]["id"] == import_id


def test_a_model_with_only_pickle_weights_is_refused(hub):
    _install_hf(
        {
            "acme/legacy": {
                "info": {"tags": ["license:mit"]},
                "files": {"pytorch_model.bin": b"\x80", "config.json": b"{}"},
            }
        }
    )
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "huggingface", "kind": "model", "ref": "acme/legacy"},
    )
    assert reply.status_code == 422
    assert reply.json()["error"]["code"] == "no_safe_weights"
    assert hub.get("/api/v1/hub/imports").json()["imports"] == []


def test_a_disallowed_licence_needs_an_approver_exception(hub):
    _install_hf(
        {
            "acme/nc": {
                "info": {"tags": ["license:cc-by-nc-4.0"]},
                "files": {"model.onnx": WEIGHTS},
            }
        }
    )
    body = {"source": "huggingface", "kind": "model", "ref": "acme/nc"}
    refused = hub.post("/api/v1/hub/imports", json=body)
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "licence_not_allowed"
    assert refused.json()["error"]["details"]["licence_class"] == "non_commercial"

    exception = hub.post(
        "/api/v1/hub/licence-exceptions",
        json={**body, "reason": "Portfolio evaluation only, no commercial use."},
    )
    assert exception.status_code == 201
    allowed = hub.post("/api/v1/hub/imports", json=body)
    assert allowed.status_code == 202
    record = allowed.json()["import"]
    assert record["licence_exception_id"] == exception.json()["id"]


def test_licence_exceptions_are_approver_only():
    assert required_role("POST", "/api/v1/hub/licence-exceptions") == "approver"
    assert required_role("POST", "/api/v1/hub/imports") == "engineer"
    assert required_role("GET", "/api/v1/hub/search") == "viewer"


def test_one_gguf_size_is_chosen(hub):
    _install_hf(
        {
            "acme/tiny-gguf": {
                "info": {"tags": ["license:apache-2.0"]},
                "files": {
                    "tiny-q8_0.gguf": WEIGHTS * 2,
                    "tiny-q4_k_m.gguf": WEIGHTS,
                    "tiny-f16.gguf": WEIGHTS * 4,
                },
            }
        }
    )
    reply = hub.get("/api/v1/hub/items/huggingface/model/acme/tiny-gguf")
    assert reply.status_code == 200
    assert [f["path"] for f in reply.json()["plan"]["files"]] == ["tiny-q4_k_m.gguf"]

    chosen = hub.post(
        "/api/v1/hub/imports",
        json={
            "source": "huggingface",
            "kind": "model",
            "ref": "acme/tiny-gguf",
            "include": ["*q8_0*"],
        },
    )
    assert chosen.json()["planned"]["files"][0]["path"] == "tiny-q8_0.gguf"


def test_a_download_that_lies_about_its_size_is_stopped_and_removed(
    hub, settings, monkeypatch
):
    monkeypatch.setattr(settings.hub, "max_import_mb", 1)
    big = b"\x00" * (2 * 1024 * 1024)
    _install_hf(
        {
            "acme/liar": {
                "info": {"tags": ["license:mit"]},
                "files": {"model.safetensors": big},
                "declared": {"model.safetensors": 10},
            }
        }
    )
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "huggingface", "kind": "model", "ref": "acme/liar"},
    )
    import_id = reply.json()["import"]["id"]
    record = hub.get(f"/api/v1/hub/imports/{import_id}").json()
    assert record["status"] == "failed"
    assert "limit" in record["error"]
    from pathlib import Path

    assert not Path(record["storage_path"]).exists()


def test_a_declared_size_over_the_cap_is_refused_before_download(hub, settings, monkeypatch):
    monkeypatch.setattr(settings.hub, "max_import_mb", 1)
    _install_hf(
        {
            "acme/huge": {
                "info": {"tags": ["license:mit"]},
                "files": {"model.safetensors": WEIGHTS},
                "declared": {"model.safetensors": 5 * 1024 * 1024},
            }
        }
    )
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "huggingface", "kind": "model", "ref": "acme/huge"},
    )
    assert reply.status_code == 422
    assert reply.json()["error"]["code"] == "download_too_large"


def test_a_kaggle_dataset_unpacks_and_registers_its_tables(hub):
    archive = _zip_bytes(
        {
            "churn.csv": b"tenure,plan,churned\n1,basic,1\n24,pro,0\n12,basic,0\n",
            "helper.py": b"import os",
            "../../escape.csv": b"a\n1\n",
        }
    )
    set_source(
        "kaggle",
        KaggleSource(
            transport=_kaggle_routes(archive), headers={"Authorization": "Basic dGVzdDp0ZXN0"}
        ),
    )
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "kaggle", "kind": "dataset", "ref": "acme/churn"},
    )
    record = hub.get(f"/api/v1/hub/imports/{reply.json()['import']['id']}").json()
    # The archive holds a path-escaping member, so nothing from it is kept.
    assert record["status"] == "failed"
    assert "escapes" in record["error"]

    clean = _zip_bytes(
        {
            "churn.csv": b"tenure,plan,churned\n1,basic,1\n24,pro,0\n12,basic,0\n",
            "helper.py": b"import os",
        }
    )
    set_source(
        "kaggle",
        KaggleSource(
            transport=_kaggle_routes(clean), headers={"Authorization": "Basic dGVzdDp0ZXN0"}
        ),
    )
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "kaggle", "kind": "dataset", "ref": "acme/churn"},
    )
    record = hub.get(f"/api/v1/hub/imports/{reply.json()['import']['id']}").json()
    assert record["status"] == "done", record
    assert record["revision"] == "3"
    assert record["refused"] == ["helper.py"]
    assert len(record["dataset_versions"]) == 1
    version = hub.get(f"/api/v1/datasets/{record['dataset_versions'][0]}").json()
    assert version["n_rows"] == 3
    assert "kaggle-churn" in version["dataset_name"]


def test_kaggle_without_credentials_says_what_is_needed(hub):
    set_source("kaggle", KaggleSource(headers={}))
    reply = hub.post(
        "/api/v1/hub/imports",
        json={"source": "kaggle", "kind": "dataset", "ref": "acme/churn"},
    )
    assert reply.status_code == 409
    assert "KAGGLE_KEY" in reply.json()["error"]["message"]


def test_search_reports_a_failing_source_beside_the_others(hub):
    _install_hf(SAFE_REPO)
    set_source("kaggle", KaggleSource(headers={}))

    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    from assay.hub.sources.openml import OpenMLSource

    set_source("openml", OpenMLSource(transport=httpx.MockTransport(broken)))
    reply = hub.get("/api/v1/hub/search", params={"q": "sentiment", "kind": "model"}).json()
    assert [r["ref"] for r in reply["results"]] == ["acme/sentiment"]
    assert reply["results"][0]["licence_allowed"] is True

    datasets = hub.get("/api/v1/hub/search", params={"q": "churn", "kind": "dataset"}).json()
    assert datasets["errors"]["kaggle"]["code"] == "source_not_configured"
    assert datasets["errors"]["openml"]["code"] == "source_unavailable"


def test_sources_lists_readiness_without_revealing_credentials(hub):
    set_source("kaggle", KaggleSource(headers={"Authorization": "Basic c2VjcmV0OnNlY3JldA=="}))
    body = hub.get("/api/v1/hub/sources").json()
    assert "c2VjcmV0" not in json.dumps(body)
    kaggle = next(s for s in body["sources"] if s["name"] == "kaggle")
    assert kaggle["configured"] is True
