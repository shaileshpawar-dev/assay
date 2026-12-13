"""Local smoke of a prompt release through the gateway, with no downloads.

The stub upstream and the FAKE LiteLLM proxy run on free local ports; Assay's
API runs in-process on a throwaway data tree. It registers a prompt, grants a
hallmark, promotes the route (writing the gateway deployment), invokes it
through the gateway, then reconciles and checks key scope. Evidence about
Assay's side only, never about LiteLLM itself.

    python -m scripts.gateway_smoke
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTE = "support/summary"


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="assay-gw-smoke-"))
    os.environ.setdefault("ASSAY_ENV", "test")
    os.environ["ASSAY_ENV_FILE"] = ""
    for name, sub in (
        ("DATA_DIR", "data"),
        ("ARTIFACTS_DIR", "artifacts"),
        ("STATE_DIR", "artifacts/state"),
        ("MODELS_DIR", "artifacts/models"),
        ("REPORTS_DIR", "artifacts/reports"),
    ):
        os.environ[f"ASSAY_PATHS__{name}"] = str(work / sub)

    import yaml
    from fastapi.testclient import TestClient
    from pydantic import SecretStr

    from assay.api.main import create_app
    from assay.core.config import GatewayConfig, LiteLLMConfig, reload_settings
    from assay.gateway.deployments import get_gateway_deployments
    from assay.gateway.fake_litellm import FakeLiteLLM, FakeLiteLLMServer
    from assay.golden.sets import load_manifest
    from assay.llmops.stub_upstream import StubUpstream
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    master, service = "sk-" + "smoke-master", "sk-" + "smoke-service"
    settings = reload_settings()
    settings.paths.ensure()
    fake = FakeLiteLLM(master_key=master)
    fake.add_key(service, alias="assay-service", models=["assay-governed"])
    with StubUpstream(port=0) as stub, FakeLiteLLMServer(fake, port=0) as gateway:
        settings.invoke.endpoints["stub"].base_url = stub.base_url
        settings.gateway = GatewayConfig(
            adapter="litellm",
            litellm=LiteLLMConfig(
                base_url=gateway.base_url,
                service_key=SecretStr(service),
                master_key=SecretStr(master),
            ),
        )
        with TestClient(create_app(settings)) as client:
            register_artifact(
                ArtifactRepository(),
                "golden_set",
                "support-triage",
                load_manifest(ROOT / "examples/golden_sets/support-triage/manifest.yaml"),
            )
            prompt = yaml.safe_load(
                (ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8")
            )
            steps = []
            r = client.post(
                "/api/v1/artifacts/prompt", json={"name": "support-summary", "content": prompt}
            )
            steps.append(("register prompt", r.status_code == 201))
            r = client.post(
                "/api/v1/hallmarks",
                json={
                    "kind": "prompt",
                    "name": "support-summary",
                    "version": r.json()["version"],
                    "stage": "production",
                    "golden_set": "support-triage",
                },
            )
            hallmark = r.json().get("id")
            steps.append(("grant hallmark", r.status_code == 201))
            r = client.post(f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": hallmark})
            steps.append(
                (
                    "promote (writes deployment)",
                    r.status_code == 200 and hallmark in fake.deployments,
                )
            )
            r = client.post(
                f"/api/v1/invoke/{ROUTE}",
                json={"variables": {"ticket_text": "VAT rate wrong on March invoices."}},
            )
            steps.append(
                ("invoke through gateway", r.status_code == 200 and len(fake.calls) == 1)
            )
            fake.deployments[hallmark].litellm_params["mock_response"] = "x"
            report = get_gateway_deployments().reconcile(actor="smoke")
            steps.append(
                (
                    "reconcile restores an edit",
                    [a.action for a in report.repairs] == ["restore"],
                )
            )
            from assay.gateway.governance import check_scope

            steps.append(
                ("key scope clean", check_scope(get_gateway_deployments().admin) == [])
            )
    for name, ok in steps:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok in steps) else 1


if __name__ == "__main__":
    sys.exit(main())
