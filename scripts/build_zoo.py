"""Build the Assay Zoo through the public API (docs/zoo.md).

For each model in ``zoo/zoo.yaml``: import its dataset from the hub, run
AutoML, ask for a production hallmark, and deploy under it. Nothing here
touches the database or the registry directly, so every zoo model passed the
same gate, under the same policy, as any model a user builds. A model the gate
refuses stays refused, and the report says so.

    python -m scripts.build_zoo --base http://127.0.0.1:8000
    python -m scripts.build_zoo --only zoo-diabetes zoo-spam
    python -m scripts.build_zoo --report reports/zoo.json

With authentication on, set ASSAY_ZOO_ENGINEER_KEY and ASSAY_ZOO_APPROVER_KEY:
two different people's keys, since the author of a version may not approve it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from assay.hub.zoo import ZooEntry, load_manifest

TERMINAL_IMPORT = {"done", "failed"}
TERMINAL_RUN = {"completed", "failed", "cancelled"}
TERMINAL_JOB = {"succeeded", "failed", "cancelled"}


class Step(Exception):
    """One entry stopped at a named step; the build goes on to the next."""

    def __init__(self, step: str, message: str) -> None:
        super().__init__(message)
        self.step = step


class Kept(Exception):
    """The candidate did not beat production, which keeps serving."""


class Api:
    def __init__(self, base: str, engineer_key: str | None, approver_key: str | None) -> None:
        self.client = httpx.Client(base_url=base.rstrip("/"), timeout=120.0)
        self.engineer = {"X-API-Key": engineer_key} if engineer_key else {}
        self.approver = {"X-API-Key": approver_key} if approver_key else self.engineer

    def get(self, path: str) -> Any:
        reply = self.client.get(path, headers=self.engineer)
        reply.raise_for_status()
        return reply.json()

    def post(self, path: str, body: dict[str, Any], approver: bool = False) -> httpx.Response:
        return self.client.post(
            path, json=body, headers=self.approver if approver else self.engineer
        )

    def wait(
        self, path: str, field: str, terminal: set[str], timeout: float
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            body = self.get(path)
            if body.get(field) in terminal:
                return body
            if time.monotonic() > deadline:
                raise Step("timeout", f"{path} did not finish within {timeout:.0f}s")
            time.sleep(2)


def _error(reply: httpx.Response) -> str:
    try:
        err = reply.json().get("error") or {}
        return f"{reply.status_code} {err.get('code')}: {err.get('message')}"
    except ValueError:
        return f"{reply.status_code} {reply.text[:200]}"


def build(api: Api, entry: ZooEntry, timeout: float, out: dict[str, Any]) -> dict[str, Any]:
    """Build one entry, filling ``out`` as it goes so a stop keeps what was learnt."""
    started = time.monotonic()

    # 1. Import the dataset (reused when this revision was imported before).
    record = _import(api, entry.source, "dataset", entry.ref, entry.include, timeout)
    if not record["dataset_versions"]:
        raise Step("import", "no table was registered")
    out["import_id"] = record["id"]
    out["licence"] = record["licence"]
    out["dataset_version"] = _table(api, record, entry.table)
    calibration_version = (
        _table(api, record, entry.calibration_table) if entry.calibration_table else None
    )
    if entry.clean:
        reply = api.post(
            f"/api/v1/datasets/{out['dataset_version']}/derive",
            {
                "drop_duplicates": "duplicates" in entry.clean,
                "drop_missing_rows": "missing" in entry.clean,
            },
        )
        if reply.status_code != 201:
            raise Step("clean", _error(reply))
        cleaned = reply.json()
        out["imported_version"] = out["dataset_version"]
        out["dataset_version"] = cleaned["version"]
        out["rows_dropped"] = cleaned["dropped"]

    # 2. A candidate version: AutoML trains one, or a pretrained model is
    #    evaluated. Either way the gate decides Staging.
    promotion = (
        _train(api, entry, out, timeout)
        if entry.kind == "tabular"
        else _evaluate(api, entry, out, timeout, calibration_version)
    )
    version = out["version"]
    metrics: dict[str, Any] = {}
    if version is not None:
        # The version records its own metrics, refused or not.
        metrics = (
            api.get(f"/api/v1/models/{entry.name}/versions/{version}").get("metrics") or {}
        )
    out["metrics"] = {
        k: round(float(metrics[k]), 4) for k in ("roc_auc", "f1", "accuracy") if k in metrics
    }
    if not promotion.get("promoted") and not promotion.get("failed_checks"):
        # Every check passed but the champion held: the candidate did not beat
        # the model already serving. The zoo entry still serves -- that one.
        current = api.client.get(
            f"/api/v1/models/{entry.name}/production", headers=api.engineer
        )
        serving = (
            (current.json().get("production") or {}) if current.status_code == 200 else {}
        )
        if serving.get("version"):
            out["candidate_version"] = version
            out["version"] = serving["version"]
            out["kept"] = promotion.get("reason")
            out["seconds"] = round(time.monotonic() - started, 1)
            raise Kept(out["kept"])
    if not promotion.get("promoted"):
        out["refused_checks"] = promotion.get("failed_checks")
        raise Step("gate", promotion.get("reason") or "the gate refused the candidate")

    # 3. Production hallmark: the gate re-runs under the policy in force now.
    reply = api.post(
        f"/api/v1/models/{entry.name}/versions/{version}/approve",
        {"target_stage": "Production", "comment": "Assay Zoo build"},
        approver=True,
    )
    if reply.status_code == 202:
        raise Step("approve", "left pending: approval needs a second person's key")
    if reply.status_code != 200:
        raise Step("approve", _error(reply))

    # 4. Deploy under that hallmark.
    reply = api.post(
        "/api/v1/deployments",
        {
            "model_name": entry.name,
            "model_version": version,
            "strategy": "blue_green",
            "reason": "Assay Zoo build",
        },
    )
    if reply.status_code != 202:
        raise Step("deploy", _error(reply))
    out["hallmark_id"] = reply.json()["hallmark_id"]
    job = api.wait(reply.json()["poll"], "status", TERMINAL_JOB, timeout)
    if job["status"] != "succeeded":
        raise Step("deploy", job.get("error") or job["status"])
    out["seconds"] = round(time.monotonic() - started, 1)
    return out


def _import(
    api: Api, source: str, kind: str, ref: str, include: list[str], timeout: float
) -> dict[str, Any]:
    reply = api.post(
        "/api/v1/hub/imports", {"source": source, "kind": kind, "ref": ref, "include": include}
    )
    if reply.status_code not in (200, 202):
        raise Step("import", _error(reply))
    record = reply.json()["import"]
    record = api.wait(
        f"/api/v1/hub/imports/{record['id']}", "status", TERMINAL_IMPORT, timeout
    )
    if record["status"] != "done":
        raise Step("import", record.get("error") or record["status"])
    return record


def _train(api: Api, entry: ZooEntry, out: dict[str, Any], timeout: float) -> dict[str, Any]:
    body: dict[str, Any] = {
        "dataset_version": out["dataset_version"],
        "target_column": entry.target,
        "model_name": entry.name,
        "max_models": entry.max_models,
        "tune": entry.tune,
    }
    if entry.positive_label:
        body["positive_label"] = entry.positive_label
    reply = api.post("/api/v1/automl/runs", body)
    if reply.status_code != 202:
        raise Step("automl", _error(reply))
    run = api.wait(reply.json()["poll"], "status", TERMINAL_RUN, timeout)
    if run["status"] != "completed":
        raise Step("automl", run.get("error") or run["status"])
    out["version"] = run.get("best_model_version")
    out["algorithm"] = run.get("best_algorithm")
    out["positive_label"] = run.get("positive_label")
    return run.get("promotion") or {}


def _table(api: Api, record: dict[str, Any], suffix: str | None) -> str:
    """The import's dataset version whose name ends with ``suffix``, or its first."""
    versions = record["dataset_versions"]
    if suffix is None:
        return versions[0]
    for version in versions:
        name = api.get(f"/api/v1/datasets/{version}")["dataset_name"]
        if name.split("-0000")[0].endswith(suffix):
            return version
    raise Step("import", f"no table named *{suffix} among {len(versions)} registered")


def _evaluate(
    api: Api,
    entry: ZooEntry,
    out: dict[str, Any],
    timeout: float,
    calibration_version: str | None = None,
) -> dict[str, Any]:
    assert entry.model is not None
    model = _import(
        api, entry.model.source, "model", entry.model.ref, entry.model.include, timeout
    )
    out["model_import_id"] = model["id"]
    out["model_ref"] = f"{entry.model.ref}@{model['revision']}"
    out["model_licence"] = model["licence"]
    reply = api.post(
        f"/api/v1/hub/imports/{model['id']}/evaluate",
        {
            "model_name": entry.name,
            "dataset_version": out["dataset_version"],
            "text_column": entry.text_column,
            "target": entry.target,
            "positive_label": entry.positive_label,
            "model_label": entry.model_label,
            "display_labels": entry.display_labels,
            "sample": entry.sample,
            "calibration": entry.calibration,
            "calibration_dataset_version": calibration_version,
        },
    )
    if reply.status_code != 202:
        raise Step("evaluate", _error(reply))
    job = api.wait(f"/api/v1/jobs/{reply.json()['job_id']}", "status", TERMINAL_JOB, timeout)
    if job["status"] != "succeeded":
        raise Step("evaluate", job.get("error") or job["status"])
    result = job["result"]
    out["version"] = result["model_version"]
    out["algorithm"] = f"onnx:{entry.model.ref}"
    out["positive_label"] = entry.positive_label
    out["evaluated_rows"] = result["rows"]
    out["threshold"] = result["threshold"]
    if entry.caveat:
        out["caveat"] = entry.caveat
    return result["promotion"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base", default=os.environ.get("ASSAY_BASE_URL", "http://127.0.0.1:8000")
    )
    parser.add_argument("--only", nargs="*", default=None, help="build only these zoo names")
    parser.add_argument("--report", type=Path, default=None, help="write a JSON report here")
    parser.add_argument("--timeout", type=float, default=900.0, help="per step, in seconds")
    args = parser.parse_args(argv)

    entries = load_manifest().models
    if args.only:
        unknown = set(args.only) - {e.name for e in entries}
        if unknown:
            parser.error(f"not in the zoo: {sorted(unknown)}")
        entries = [e for e in entries if e.name in args.only]

    api = Api(
        args.base,
        os.environ.get("ASSAY_ZOO_ENGINEER_KEY"),
        os.environ.get("ASSAY_ZOO_APPROVER_KEY"),
    )
    results: list[dict[str, Any]] = []
    for entry in entries:
        print(f"{entry.name:<24} ", end="", flush=True)
        out: dict[str, Any] = {"name": entry.name, "domain": entry.domain, "ref": entry.ref}
        try:
            build(api, entry, args.timeout, out)
            out["outcome"] = "serving"
            auc = out["metrics"].get("roc_auc")
            print(
                f"serving   v{out['version']}  {out['algorithm']:<24} roc_auc {auc:.3f}  ({out['seconds']}s)"
            )
        except Kept as kept:
            out["outcome"] = "serving"
            print(
                f"serving   v{out['version']}  (kept; candidate v{out['candidate_version']}: {kept})"
            )
        except Step as stop:
            out.update(outcome=f"stopped_at_{stop.step}", reason=str(stop))
            print(f"stopped at {stop.step}: {stop}")
        except httpx.HTTPError as exc:
            out.update(outcome="error", reason=str(exc))
            print(f"error: {exc}")
        results.append(out)

    serving = sum(1 for r in results if r["outcome"] == "serving")
    print(f"\n{serving} of {len(results)} zoo models serving under a production hallmark")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {"serving": serving, "total": len(results), "models": results}, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
    # A gate refusal is an answer, not a failure: only a step that broke fails the build.
    broken = [r for r in results if r["outcome"] not in ("serving", "stopped_at_gate")]
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
