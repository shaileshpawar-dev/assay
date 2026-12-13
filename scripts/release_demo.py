"""The whole prompt release loop on this machine, with no downloads.

A real Assay server with its background threads, and the stub upstream for both
the prompts and the judge. A version is evaluated, hallmarked and promoted; a
good canary is graded at every step and settles; one whose answers are worse is
withdrawn on its grades alone. Evidence about Assay, not about any model.

    python -m scripts.release_demo           # about a minute; exit 0 when every step holds
    python -m scripts.release_demo --serve   # then keep the console up
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ROUTE = "support/summary"
STEP_SECONDS = 5


def _environment(work: Path) -> None:
    os.environ["ASSAY_ENV"] = "test"
    os.environ["ASSAY_ENV_FILE"] = ""
    os.environ["ASSAY_JOBS__INLINE"] = "false"
    os.environ["ASSAY_JOBS__HEARTBEAT_SECONDS"] = "1"
    for name, sub in (
        ("DATA_DIR", "data"),
        ("ARTIFACTS_DIR", "artifacts"),
        ("STATE_DIR", "artifacts/state"),
        ("MODELS_DIR", "artifacts/models"),
        ("REPORTS_DIR", "artifacts/reports"),
    ):
        os.environ[f"ASSAY_PATHS__{name}"] = str(work / sub)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--serve", action="store_true", help="keep the console up afterwards")
    args = parser.parse_args()
    (ROOT / "artifacts").mkdir(exist_ok=True)
    _environment(Path(tempfile.mkdtemp(prefix="release-demo-", dir=ROOT / "artifacts")))

    import httpx
    import uvicorn
    import yaml

    from assay.api.main import create_app
    from assay.core.config import InvokeEndpoint, reload_settings
    from assay.golden.judges import JudgeCalibrations, calibrate, score
    from assay.golden.sets import load_manifest
    from assay.llmops.online_judge import completer, load_judge
    from assay.llmops.stub_upstream import StubUpstream

    settings = reload_settings()
    settings.paths.ensure()
    prompt = yaml.safe_load(
        (ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8")
    )
    results: list[tuple[str, bool]] = []

    def step(name: str, ok: bool, detail: Any = "") -> None:
        results.append((name, ok))
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'' if ok else f'  {detail}'}", flush=True)

    with StubUpstream(port=0) as stub:
        settings.invoke.endpoints["stub"].base_url = stub.base_url
        settings.invoke.endpoints["judge"] = InvokeEndpoint(
            base_url=stub.base_url, model="stub-judge", stream=False
        )
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(settings), host="127.0.0.1", port=args.port, log_level="warning"
            )
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        while not server.started:
            if not thread.is_alive():
                print(f"the server did not start; is port {args.port} in use?")
                return 2
            time.sleep(0.1)

        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=30) as api:

            def post(path: str, body: dict[str, Any]) -> httpx.Response:
                return api.post(f"/api/v1{path}", json=body)

            def register(text: str) -> int:
                content = {**prompt, "template": text + prompt["template"]}
                made = post(
                    "/artifacts/prompt", {"name": "support-summary", "content": content}
                )
                return made.raise_for_status().json()["version"]

            def hallmark(version: int) -> httpx.Response:
                return post(
                    "/hallmarks",
                    {
                        "kind": "prompt",
                        "name": "support-summary",
                        "version": version,
                        "stage": "production",
                        "golden_set": "support-forty",
                    },
                )

            def evaluate(version: int) -> str:
                path = f"/artifacts/prompt/support-summary/versions/{version}/evaluate"
                poll = (
                    post(path, {"golden_set": "support-forty"})
                    .raise_for_status()
                    .json()["poll"]
                )
                while True:
                    body = api.get(poll).json()
                    status = body.get("job", body)["status"]
                    if status not in ("queued", "running"):
                        return status
                    time.sleep(0.3)

            def canary(hallmark_id: str) -> dict[str, Any]:
                """Run one under steady traffic until the controller ends it."""
                body = {
                    "hallmark_id": hallmark_id,
                    "steps": [25, 50],
                    "step_seconds": STEP_SECONDS,
                }
                post(f"/routes/{ROUTE}/canary", body).raise_for_status()
                for n in range(3000):
                    variables = {"ticket_text": f"Ticket {n}: the March invoice is wrong."}
                    post(f"/invoke/{ROUTE}", {"variables": variables})
                    run = api.get(f"/api/v1/routes/{ROUTE}/canaries?limit=1").json()["runs"][0]
                    if run["status"] != "running":
                        break
                    time.sleep(0.02)
                return run

            golden = load_manifest(ROOT / "examples/golden_sets/support-triage/manifest.yaml")
            golden["splits"]["eval"] = [
                {
                    "id": f"t-{300 + i}",
                    "language": "en",
                    "input": {
                        "ticket_text": f"Case {i}: the export has been broken since Monday."
                    },
                    "expected": {"priority": "p3"},
                }
                for i in range(40)
            ]
            post(
                "/artifacts/golden_set", {"name": "support-forty", "content": golden}
            ).raise_for_status()
            spec = {"endpoint": "judge", "prompt": "Q: {input}\nA: {output}\nReply as JSON."}
            post("/artifacts/judge", {"name": "quality", "content": spec}).raise_for_status()

            judge, name, endpoint = load_judge("quality", settings)
            right = '{"summary": "s", "priority": "p3"}'
            with httpx.Client() as client:
                ask = completer(name, endpoint, client)
                outputs = [right if i % 2 else "no idea" for i in range(60)]
                judged = [score(judge, ask, "ticket", o)[0] for o in outputs]
            JudgeCalibrations().record(
                calibrate(
                    judge, judged, [3 if o == right else 0 for o in outputs], locale="en"
                )
            )
            step("calibrate the judge", judged.count(3) == 30)

            active = api.get("/api/v1/policies").json()["active"]["content"]
            active["prompts"]["evaluation"] = {"rule": "non_inferiority", "margin": 0.05}
            active["gateway"] = {
                # The worse canary must be caught by its grades, not by its format.
                "slo": {"max_invalid_output_rate": 1.0, "online_min_scored": 20},
                "online": {"judge": "quality", "sample_rate": 1.0},
            }
            made = post("/policies", {"name": "default", "policy": json.dumps(active)})
            step("policy asks for evaluation and online quality", made.is_success, made.text)

            first = hallmark(register("")).json()["id"]
            moved = post(f"/routes/{ROUTE}/promote", {"hallmark_id": first})
            step("the first version serves", moved.is_success, moved.text)

            version = register("Be brief. ")
            refused = hallmark(version)
            step("a version without an evaluation is refused", refused.status_code == 422)
            step("evaluate it on 40 golden items", evaluate(version) == "succeeded")
            granted = hallmark(version)
            step(
                "its hallmark is granted on the answers",
                granted.status_code == 201,
                granted.text,
            )
            run = canary(granted.json()["id"])
            step(
                "the canary is graded and settles", run["status"] == "settled", run["outcome"]
            )

            version = register("Be thorough. ")
            evaluate(version)
            worse = hallmark(version).json()["id"]
            stub.inject(hallmark=worse, malformed=True)
            run = canary(worse)
            step(
                "a canary whose answers got worse is withdrawn on its grades",
                run["status"] == "withdrawn" and "online quality" in run["outcome"],
                run["outcome"],
            )
            route = api.get(f"/api/v1/routes/{ROUTE}").json()
            step(
                "the good version still serves everyone",
                route["traffic"] == {granted.json()["id"]: 100.0},
                route["traffic"],
            )

        if args.serve:
            print(
                f"console: http://127.0.0.1:{args.port}/dashboard#/routes  (Ctrl+C stops it)"
            )
            try:
                while thread.is_alive():
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        server.should_exit = True
        thread.join(timeout=15)
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
