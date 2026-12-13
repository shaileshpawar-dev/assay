"""Assay against a real LiteLLM proxy, in Docker on this machine.

Starts docker-compose.gateway.yml with keys made up for the run, releases and
invokes a prompt through it, and holds the gateway to what the fake only
imitates: key scoping, reconciling an edited deployment, tag budgets. The
upstream behind the gateway is the stub, so nothing here is about a model.

    python -m scripts.gateway_live          # exit 0 when every step holds
    python -m scripts.gateway_live --keep   # leave the gateway running
"""

from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ROUTE = "support/summary"
PORT = 14000


def _compose(*argv: str) -> int:
    command = ["docker", "compose", "-f", str(ROOT / "docker-compose.gateway.yml"), *argv]
    return subprocess.run(command, check=False).returncode  # noqa: S603


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--keep", action="store_true", help="leave the gateway running")
    args = parser.parse_args()
    master = "sk-" + secrets.token_urlsafe(24)
    os.environ["LITELLM_MASTER_KEY"] = master
    os.environ["LITELLM_SALT_KEY"] = "sk-" + secrets.token_urlsafe(24)
    os.environ["GATEWAY_DB_PASSWORD"] = secrets.token_hex(16)
    os.environ["GATEWAY_PORT"] = str(PORT)
    try:
        if _compose("up", "-d", "--pull", "missing"):
            return 2
        return _run(master)
    finally:
        if not args.keep:
            _compose("down")


def _run(master: str) -> int:
    (ROOT / "artifacts").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="gateway-live-", dir=ROOT / "artifacts"))
    os.environ["ASSAY_ENV"] = "test"
    os.environ["ASSAY_ENV_FILE"] = ""
    for name, sub in (
        ("DATA_DIR", "data"),
        ("ARTIFACTS_DIR", "artifacts"),
        ("STATE_DIR", "artifacts/state"),
        ("MODELS_DIR", "artifacts/models"),
        ("REPORTS_DIR", "artifacts/reports"),
    ):
        os.environ[f"ASSAY_PATHS__{name}"] = str(work / sub)

    import httpx
    import yaml
    from fastapi.testclient import TestClient
    from pydantic import SecretStr

    from assay.api.main import create_app
    from assay.core.config import GatewayConfig, LiteLLMConfig, reload_settings
    from assay.gateway.deployments import get_gateway_deployments
    from assay.gateway.governance import check_scope, sync_budgets
    from assay.gateway.litellm import model_group
    from assay.golden.sets import load_manifest
    from assay.llmops.stub_upstream import StubUpstream
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    results: list[bool] = []

    def step(name: str, ok: bool, detail: Any = "") -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'' if ok else f'  {detail}'}", flush=True)

    url = f"http://127.0.0.1:{PORT}"
    headers = {"Authorization": f"Bearer {master}"}
    with httpx.Client(base_url=url, headers=headers, timeout=30) as admin:
        deadline = time.monotonic() + 300
        while True:  # the first start migrates the database
            try:
                if admin.get("/health/readiness").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                print("the gateway was not ready within five minutes")
                return 2
            time.sleep(2)

        service = "sk-" + secrets.token_urlsafe(24)
        team = "sk-" + secrets.token_urlsafe(24)
        for key, alias, models in (
            (service, "assay-service", ["assay-governed"]),
            (team, "a-team", ["some-other-model"]),
        ):
            made = admin.post(
                "/key/generate", json={"key": key, "key_alias": alias, "models": models}
            )
            step(f"issue the {alias} key", made.is_success, made.text[:300])

        settings = reload_settings()
        settings.paths.ensure()
        with StubUpstream(port=0) as stub:
            # The proxy is in a container: this machine has another name there.
            settings.invoke.endpoints["stub"].base_url = stub.base_url.replace(
                "127.0.0.1", "host.docker.internal"
            )
            settings.gateway = GatewayConfig(
                adapter="litellm",
                litellm=LiteLLMConfig(
                    base_url=url, service_key=SecretStr(service), master_key=SecretStr(master)
                ),
            )
            with TestClient(create_app(settings)) as client:
                golden = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
                register_artifact(
                    ArtifactRepository(), "golden_set", "support-triage", load_manifest(golden)
                )
                prompt = yaml.safe_load(
                    (ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8")
                )
                made = client.post(
                    "/api/v1/artifacts/prompt",
                    json={"name": "support-summary", "content": prompt},
                )
                granted = client.post(
                    "/api/v1/hallmarks",
                    json={
                        "kind": "prompt",
                        "name": "support-summary",
                        "version": made.json()["version"],
                        "stage": "production",
                        "golden_set": "support-triage",
                    },
                )
                hallmark = granted.json()["id"]
                moved = client.post(
                    f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": hallmark}
                )
                group = model_group(ROUTE, hallmark)
                held = [d["model_name"] for d in admin.get("/model/info").json()["data"]]
                step(
                    "promote writes the deployment",
                    moved.status_code == 200 and held == [group],
                    f"{moved.text[:300]} {held}",
                )

                def invoke() -> httpx.Response:
                    body = {"variables": {"ticket_text": "VAT rate wrong on March invoices."}}
                    return client.post(f"/api/v1/invoke/{ROUTE}", json=body)

                # Changes nothing; counts the calls that carry the hallmark header.
                carried = stub.inject(hallmark=hallmark)
                answered = invoke()
                for _ in range(15):  # the proxy loads a new deployment shortly after
                    if answered.status_code == 200:
                        break
                    time.sleep(2)
                    answered = invoke()
                step(
                    "invoke through the gateway",
                    answered.status_code == 200 and answered.json()["valid"] is True,
                    answered.text[:400],
                )
                step(
                    "the answer is streamed and the hallmark reaches the upstream",
                    answered.is_success
                    and answered.json()["ttft_ms"] is not None
                    and carried.matched >= 1,
                    f"{answered.text[:300]} matched={carried.matched}",
                )

                chat = {"model": group, "messages": [{"role": "user", "content": "hi"}]}
                seen = len(stub.calls)
                refused = httpx.post(
                    f"{url}/chat/completions",
                    json=chat,
                    headers={"Authorization": f"Bearer {team}"},
                    timeout=30,
                )
                step(
                    "another team's key is refused the governed model (B07)",
                    refused.status_code in (401, 403) and len(stub.calls) == seen,
                    f"{refused.status_code} {refused.text[:300]}",
                )

                deployments = get_gateway_deployments()
                found = check_scope(deployments.admin, settings)
                step("the scope check finds nothing wrong", found == [], found)
                made_team = admin.post(
                    "/team/new", json={"team_alias": "wide", "models": ["assay-governed"]}
                )
                for extra in (
                    {"key_alias": "too-wide", "models": ["assay-governed"]},
                    {
                        "key_alias": "via-team",
                        "models": ["all-team-models"],
                        "team_id": made_team.json()["team_id"],
                    },
                    # The gateway pages its keys, newest first: bury the two.
                    *({"key_alias": f"filler-{i}", "models": ["x"]} for i in range(110)),
                ):
                    admin.post("/key/generate", json=extra).raise_for_status()
                found = check_scope(deployments.admin, settings)
                step(
                    "keys that reach governed models are found among 114 (B18)",
                    sorted(str(b.alias) for b in found) == ["too-wide", "via-team"],
                    found,
                )

                admin.patch(
                    f"/model/{hallmark}/update",
                    json={"litellm_params": {"model": "openai/another-model"}},
                )
                report = deployments.reconcile(actor="live")
                after = admin.get("/model/info").json()["data"]
                step(
                    "an edited deployment is put back (B17)",
                    len(report.repairs) == 1
                    and [d["litellm_params"]["model"] for d in after] == ["openai/stub-model"],
                    f"{report} {after}",
                )
                again = deployments.reconcile(actor="live")
                step("and then left alone", not again.repairs, again)

                active = client.get("/api/v1/policies").json()["active"]["content"]
                active["gateway"] = {"budget": {"max_usd": 5.0, "period": "day"}}
                client.post(
                    "/api/v1/policies",
                    json={"name": "default", "policy": yaml.safe_dump(active)},
                )
                wrote = sync_budgets(deployments.admin, settings)
                step(
                    "the route's budget is written once",
                    wrote == [f"assay-route:{ROUTE}"]
                    and sync_budgets(deployments.admin, settings) == [],
                    f"{wrote} {deployments.admin.tags()}",
                )
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
