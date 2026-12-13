"""Assay command line interface.

Every pipeline stage is reachable from here, which is what lets CI, the
Makefile, cron and a developer's terminal all drive the platform the same way::

    assay data generate
    assay data validate
    assay train --tune
    assay promote --version 3
    assay deploy --version 3 --strategy canary
    assay simulate --rows 500 --drift severe
    assay drift scan
    assay retrain --force
    assay rollback
    assay llm generate --prompt support_summarizer --var ticket_text="..."
    assay llm eval --dataset support_triage --compare 1.0.0 1.1.0
    assay artifacts list
    assay artifacts backfill --verify
    assay artifacts register prompt support-summary examples/prompts/support-summary.yaml
    assay artifacts register golden_set support-triage examples/golden_sets/support-triage/manifest.yaml
    assay policies show
    assay artifacts register policy strict examples/policies/strict.yaml
    assay status

Implemented with argparse so the CLI has no dependency of its own.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from assay.core.config import get_settings, reload_settings
from assay.core.logging import configure_from_settings, get_logger

logger = get_logger("assay.cli")


def _out(payload: Any, as_json: bool = False) -> None:
    if as_json:
        from assay.core.utils import jsonable

        print(json.dumps(jsonable(payload), indent=2))
    else:
        print(payload)


def _rule(title: str) -> None:
    print(f"\n=== {title} ".ljust(72, "=") + "\n")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def cmd_data_generate(args: argparse.Namespace) -> int:
    from assay.data.generator import bootstrap_sample_data
    from assay.data.versioning import get_dataset_registry

    paths = bootstrap_sample_data(force=args.force)
    _rule("datasets generated")
    for name, path in paths.items():
        print(f"  {name:18s} {path}")

    registry = get_dataset_registry()
    for key in ("train", "train_v2"):
        record = registry.register(paths[key], description=f"{key} dataset")
        print(
            f"  registered {record.version}  ({record.n_rows} rows, "
            f"hash {record.content_hash[:12]})"
        )
    return 0


def cmd_data_validate(args: argparse.Namespace) -> int:
    from assay.data.validation import validate_dataframe
    from assay.data.versioning import get_dataset_registry

    registry = get_dataset_registry()
    frame, version = registry.resolve(version=args.version, path=args.path)
    report = validate_dataframe(frame, dataset_version=version.version if version else None)
    _rule("data validation")
    print(report.render_text())
    if args.json:
        _out(report.model_dump(mode="json"), as_json=True)
    return 0 if report.passed else 1


def cmd_data_versions(args: argparse.Namespace) -> int:
    from assay.data.versioning import get_dataset_registry

    registry = get_dataset_registry()
    _rule("dataset versions")
    for record in registry.list_versions():
        print(
            f"  {record.version:20s} {record.n_rows:>7d} rows  "
            f"hash={record.content_hash[:12]}  dvc={record.dvc_tracked}  "
            f"{record.description}"
        )
    print(f"\n  DVC: {registry.dvc.status()}")
    return 0


# --------------------------------------------------------------------------- #
# training / promotion
# --------------------------------------------------------------------------- #
def cmd_train(args: argparse.Namespace) -> int:
    from assay.schemas.model import TrainingRequest
    from assay.training.train import train_model

    request = TrainingRequest(
        dataset_version=args.dataset_version,
        dataset_path=args.dataset_path,
        algorithm=args.algorithm,
        tune=args.tune,
        run_name=args.run_name,
    )
    result = train_model(request, created_by="cli")
    _rule("training complete")
    metrics = result.evaluation.metrics if result.evaluation else None
    print(f"  run id           : {result.run_id}")
    print(f"  model version    : {result.registered_version}")
    print(f"  algorithm        : {result.algorithm}")
    print(f"  dataset          : {result.dataset_version}")
    print(f"  git commit       : {result.git_commit[:12]}")
    print(f"  duration         : {result.duration_seconds}s")
    if metrics and result.evaluation is not None:
        print(f"  threshold        : {result.evaluation.threshold:.4f}")
        print(
            f"  metrics          : f1={metrics.f1:.4f} roc_auc={metrics.roc_auc:.4f} "
            f"precision={metrics.precision:.4f} recall={metrics.recall:.4f}"
        )
        print(f"  latency p95      : {metrics.inference_latency_p95_ms:.2f} ms")
    if result.tuning:
        print(
            f"  tuning           : {result.tuning.backend}, "
            f"{result.tuning.n_trials} trials, best "
            f"{result.tuning.best_score:.5f} {result.tuning.best_params}"
        )
    if args.json:
        _out(result.model_dump(mode="json"), as_json=True)
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    from assay.registry.factory import get_registry
    from assay.schemas.common import ModelStage
    from assay.schemas.model import EvaluationResult, Metrics, TrainingRunResult
    from assay.training.registry import register_and_promote

    settings = get_settings()
    registry = get_registry()
    name = settings.tracking.registered_model_name
    latest = registry.get_latest(name)
    version = args.version or (latest.version if latest else None)
    if version is None:
        print("no model versions are registered; run 'assay train' first")
        return 1

    model_version = registry.get(name, version)
    run = TrainingRunResult(
        run_id=model_version.run_id or "",
        experiment_name=settings.tracking.experiment_name,
        model_name=name,
        algorithm=model_version.algorithm,
        registered_version=version,
        validation_passed=True,
        evaluation=EvaluationResult(
            model_name=name,
            model_version=version,
            metrics=Metrics.model_validate(
                {k: v for k, v in model_version.metrics.items() if k in Metrics.model_fields}
            ),
        ),
    )
    outcome = register_and_promote(
        run,
        registry,
        target_stage=ModelStage(args.stage),
        compare=not args.no_compare,
    )
    _rule(f"approval gate: {name} v{version}")
    print(outcome.render_text())
    if args.json:
        _out(
            {
                "promoted": outcome.promoted,
                "final_stage": outcome.final_stage.value,
                "approval": outcome.approval.model_dump(mode="json"),
                "comparison": (
                    outcome.comparison.model_dump(mode="json") if outcome.comparison else None
                ),
            },
            as_json=True,
        )
    return 0 if outcome.promoted or outcome.approval.approved else 2


def cmd_models(args: argparse.Namespace) -> int:
    from assay.registry.factory import get_registry

    registry = get_registry()
    settings = get_settings()
    versions = registry.list_versions(settings.tracking.registered_model_name)
    _rule(f"registry ({registry.backend})")
    if not versions:
        print("  no models registered")
        return 0
    print(f"  {'VER':>4}  {'STAGE':<12} {'STATUS':<10} {'ROC-AUC':>8} {'F1':>8}  DATASET")
    for v in versions:
        print(
            f"  {v.version:>4}  {v.stage.value:<12} {v.status.value:<10} "
            f"{v.metrics.get('roc_auc', 0):>8.4f} {v.metrics.get('f1', 0):>8.4f}  "
            f"{v.dataset_version or '-'}"
        )
    production = registry.get_production(settings.tracking.registered_model_name)
    previous = registry.previous_production(settings.tracking.registered_model_name)
    print(f"\n  production      : v{production.version if production else '-'}")
    print(f"  rollback target : v{previous.version if previous else '-'}")
    return 0


# --------------------------------------------------------------------------- #
# deployment
# --------------------------------------------------------------------------- #
def cmd_deploy(args: argparse.Namespace) -> int:
    from assay.deployment.manager import get_deployment_manager
    from assay.registry.factory import get_registry
    from assay.schemas.common import DeploymentStrategy
    from assay.schemas.deployment import DeploymentRequest

    if args.force:
        print(
            "deploy --force is gone: a deployment always runs under a hallmark. To ship a "
            "version the gate refuses, issue a forced hallmark -- signed, audited and "
            "flagged wherever it is shown -- and deploy under it:\n"
            "  assay hallmarks force model <name> <version> --reason '...'\n"
            "  assay deploy --version <version> --hallmark <hallmark id>",
            file=sys.stderr,
        )
        return 2
    settings = get_settings()
    registry = get_registry()
    name = settings.tracking.registered_model_name
    version = args.version
    if version is None:
        serving = registry.get_serving(name) or registry.get_latest(name)
        if serving is None:
            print("no model versions available to deploy")
            return 1
        version = serving.version

    manager = get_deployment_manager()
    result = manager.deploy(
        DeploymentRequest(
            model_version=version,
            hallmark_id=args.hallmark,
            strategy=DeploymentStrategy(args.strategy) if args.strategy else None,
            reason=args.reason,
        ),
        actor="cli",
    )
    _rule(f"deployment: {result.strategy.value}")
    print(f"  hallmark     : {result.deployment.metadata.get('hallmark_id')}")
    print(f"  succeeded    : {result.succeeded}")
    print(f"  message      : {result.message}")
    print(f"  state        : {result.deployment.state.value}")
    print(f"  active       : v{result.deployment.current_version}")
    print(f"  previous     : v{result.deployment.previous_version}")
    print(f"  traffic      : {result.deployment.traffic}")
    for step in result.steps:
        mark = "PASS" if step.passed else "FAIL"
        print(
            f"    [{mark}] step {step.step_index} @{step.traffic_percent}%: "
            f"{step.requests_observed} reqs, err={step.error_rate:.2%}, "
            f"p95={step.latency_p95_ms:.1f}ms -- {step.reason}"
        )
    return 0 if result.succeeded else 2


def cmd_rollback(args: argparse.Namespace) -> int:
    from assay.deployment.manager import get_deployment_manager

    result = get_deployment_manager().rollback(
        to_version=args.to_version, reason=args.reason, actor="cli"
    )
    _rule("rollback")
    print(f"  from version : v{result.rolled_back_from}")
    print(f"  to version   : v{result.rolled_back_to}")
    print(f"  succeeded    : {result.succeeded}")
    print(f"  reason       : {result.reason}")
    print(f"  message      : {result.message}")
    return 0 if result.succeeded else 2


def cmd_routes_list(args: argparse.Namespace) -> int:
    from assay.release.routes import get_route_store

    routes = get_route_store().all()
    if args.json:
        _out([r.model_dump(mode="json") for r in routes], as_json=True)
        return 0
    if not routes:
        print("no routes yet: a route is written by the first deployment under a hallmark")
    for route in routes:
        traffic = ", ".join(f"{h}={w:g}" for h, w in route.traffic.items()) or "-"
        print(
            f"{route.name}  ({route.kind}, revision {route.revision})  current "
            f"{route.current or '-'}  traffic {traffic}"
            + (f"  shadow {', '.join(route.shadow)}" if route.shadow else "")
        )
    return 0


def cmd_routes_promote(args: argparse.Namespace) -> int:
    from assay.release.hallmarks import get_hallmark_store
    from assay.release.promotion import PromptRoutes

    record = get_hallmark_store().get(args.hallmark_id)
    if record.artifact.kind != "prompt":
        print(
            "a model route moves through a deployment, so every strategy and health gate "
            f"applies: `assay deploy` or POST /api/v1/routes/{args.route}/promote",
            file=sys.stderr,
        )
        return 2
    route = PromptRoutes().promote(
        args.route,
        record,
        strategy=args.strategy,
        weight=args.weight,
        actor="cli",
        reason=args.reason or "",
    )
    if args.json:
        _out(route.model_dump(mode="json"), as_json=True)
        return 0
    traffic = ", ".join(f"{h}={w:g}" for h, w in route.traffic.items()) or "-"
    print(
        f"route {route.name} is at revision {route.revision}: current {route.current or '-'}"
        f"  traffic {traffic}"
        + (f"  shadow {', '.join(route.shadow)}" if route.shadow else "")
    )
    return 0


def cmd_routes_rollback(args: argparse.Namespace) -> int:
    from assay.deployment.manager import get_deployment_manager
    from assay.release.promotion import PromptRoutes
    from assay.release.routes import get_route_store

    route = get_route_store().get(args.route)
    if route.kind == "prompt":
        done = PromptRoutes().rollback(args.route, actor="cli", reason=args.reason)
        print(
            f"route {args.route}: {done.rolled_back_from or '-'} -> {done.rolled_back_to.id} "
            f"({done.rolled_back_to.artifact.key})"
        )
        return 0
    result = get_deployment_manager().rollback(
        endpoint_name=args.route, reason=args.reason, actor="cli"
    )
    print(
        f"route {args.route}: v{result.rolled_back_from} -> v{result.rolled_back_to}  "
        f"succeeded {result.succeeded}  {result.message}"
    )
    return 0 if result.succeeded else 2


def _variables(args: argparse.Namespace) -> dict[str, Any]:
    variables: dict[str, Any] = {}
    if args.vars:
        loaded = json.loads(args.vars)
        if not isinstance(loaded, dict):
            raise SystemExit("--vars must be a JSON object")
        variables.update(loaded)
    for item in args.var or []:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise SystemExit(f"--var takes name=value, not {item!r}")
        variables[name] = value
    return variables


def cmd_routes_invoke(args: argparse.Namespace) -> int:
    from assay.core.logging import new_request_id
    from assay.release.invoke import get_invoke_service

    request_id = new_request_id()
    service = get_invoke_service()
    variables = _variables(args)
    result = service.invoke(
        args.route, variables, key=args.key or request_id, request_id=request_id
    )
    _out(result.view(), as_json=True)
    if result.shadows:
        service.mirror(args.route, result.shadows, variables, request_id=request_id)
    return 0 if result.valid else 3


def cmd_routes_resolve(args: argparse.Namespace) -> int:
    from assay.release.invoke import get_invoke_service

    _out(get_invoke_service().resolve(args.route, args.key), as_json=True)
    return 0


def cmd_routes_show(args: argparse.Namespace) -> int:
    from assay.release.hallmarks import get_hallmark_store
    from assay.release.routes import get_route_store

    store = get_route_store()
    route = store.get(args.route)
    history = store.history(args.route, args.history)
    if args.json:
        _out(
            {
                "route": route.model_dump(mode="json"),
                "history": [c.model_dump(mode="json") for c in history],
            },
            as_json=True,
        )
        return 0
    hallmarks = get_hallmark_store()
    _rule(f"route {route.name} ({route.kind}, revision {route.revision})")
    for label, hallmark_id in (("current", route.current), ("previous", route.previous)):
        record = hallmarks.find(hallmark_id) if hallmark_id else None
        print(f"  {label:<9} {_hallmark_line(record) if record else '-'}")
    for hallmark_id, weight in route.traffic.items():
        record = hallmarks.find(hallmark_id)
        print(
            f"  traffic   {weight:>5g}%  {_hallmark_line(record) if record else hallmark_id}"
        )
    for hallmark_id in route.shadow:
        record = hallmarks.find(hallmark_id)
        print(f"  shadow           {_hallmark_line(record) if record else hallmark_id}")
    print("\n  history (newest first)")
    for change in history:
        traffic = ", ".join(f"{h[:11]}={w:g}" for h, w in change.traffic.items()) or "-"
        print(
            f"  r{change.revision:<4} {change.created_at[:19]}  {change.action:<9} "
            f"by {change.actor or '-'}  traffic {traffic}"
            + (f"  ({change.reason})" if change.reason else "")
        )
    return 0


def cmd_release_adopt(args: argparse.Namespace) -> int:
    from assay.release.adopt import Adopter

    results = Adopter().adopt(args.model, actor="cli", dry_run=args.dry_run)
    if args.json:
        _out([r.as_dict() for r in results], as_json=True)
    else:
        if not results:
            print("nothing is serving: there is nothing to adopt")
        for result in results:
            _rule(f"{result.model} -> {result.route}: {result.detail}")
            for adoption in result.versions:
                print(
                    f"  v{adoption.version:<4} {adoption.stage:<10} {adoption.outcome:<11} "
                    f"{adoption.hallmark_id or '-'}"
                    + (f"  {adoption.detail}" if adoption.detail else "")
                )
    unresolved = [
        a
        for r in results
        for a in r.versions
        if a.outcome in ("refused", "no_record", "pending")
    ]
    return 1 if unresolved else 0


def cmd_release_sweep(args: argparse.Namespace) -> int:
    from assay.release.staleness import StalenessEngine

    findings = StalenessEngine().sweep(actor="cli", deep=args.deep, dry_run=args.dry_run)
    changed = [f for f in findings if f.outcome not in ("holds", "skipped")]
    if args.json:
        _out([f.as_dict() for f in findings], as_json=True)
        return 0
    verb = "would change" if args.dry_run else "changed"
    print(f"{len(findings)} valid hallmark(s) checked; {len(changed)} {verb}")
    for finding in changed:
        print(
            f"  {finding.hallmark_id}  {finding.artifact} on {finding.route}: "
            f"{finding.outcome}" + (f" -> {finding.successor}" if finding.successor else "")
        )
        if finding.detail:
            print(f"      {finding.detail}")
        for reaction in finding.reactions:
            print(f"      route {reaction.route}: {reaction.effect}  {reaction.detail}")
    return 0


def cmd_gateway_reconcile(args: argparse.Namespace) -> int:
    """Make the gateway's deployments what the prompt routes need (docs/gateway.md)."""
    from assay.gateway.deployments import get_gateway_deployments

    service = get_gateway_deployments()
    if not service.active:
        print("gateway.adapter is direct: there is no gateway to reconcile", file=sys.stderr)
        return 2
    report = service.reconcile(route=args.route, dry_run=args.dry_run, actor="cli")
    failed = [r for r in report.repairs if r.error]
    if args.json:
        _out(report.as_dict(), as_json=True)
        return 1 if failed or report.problems else 0
    if report.clean:
        print("the gateway holds what the prompt routes need")
    verb = "would make" if args.dry_run else "made"
    if report.repairs:
        print(f"{len(report.repairs) - len(failed)} repair(s) {verb}, {len(failed)} failed")
    for repair in report.repairs:
        state = "failed" if repair.error else ("planned" if args.dry_run else "done")
        print(f"  {repair.action:<8} {repair.model_name}  {state}: {repair.why}")
        if repair.error:
            print(f"      {repair.error}")
    for problem in report.problems:
        print(f"  problem  {problem['route']} {problem['hallmark']}: {problem['problem']}")
    return 1 if failed or report.problems else 0


def cmd_gateway_check(args: argparse.Namespace) -> int:
    """Keys outside Assay that reach governed models, and the tag budgets synced."""
    from assay.gateway.deployments import get_gateway_deployments
    from assay.gateway.governance import check_scope, sync_budgets

    service = get_gateway_deployments()
    if not service.active:
        print("gateway.adapter is direct: there is no gateway to check", file=sys.stderr)
        return 2
    found = check_scope(service.admin, service.settings, actor="cli")
    budgets = sync_budgets(service.admin, service.settings)
    if args.json:
        _out({"breaches": [b.as_dict() for b in found], "budgets_synced": budgets}, True)
    else:
        for b in found:
            print(f"  breach  key {b.alias or b.token[:12]} reaches {b.reaches}")
        print(f"{len(found)} scope breach(es); {len(budgets)} tag budget(s) synced")
    return 1 if found else 0


def cmd_eval_paired(args: argparse.Namespace) -> int:
    """Candidate against incumbent on the same items (docs: Phase 4)."""
    from assay.golden.paired import paired_bootstrap
    from assay.golden.scorers import SCORERS
    from assay.golden.sets import read_jsonl

    scorer = SCORERS[args.scorer]
    runs = [
        {str(r["id"]): r for r in read_jsonl(Path(path))}
        for path in (args.candidate, args.incumbent)
    ]
    if runs[0].keys() != runs[1].keys():
        print("candidate and incumbent must answer the same item ids", file=sys.stderr)
        return 2
    ids = sorted(runs[0])
    scores = [[scorer(r[i]["output"], r[i].get("reference")) for i in ids] for r in runs]
    result = paired_bootstrap(
        scores[0],
        scores[1],
        rule=args.rule,
        min_effect=args.min_effect,
        margin=args.margin,
        seed=args.seed,
    )
    _out(
        {
            **result.as_dict(),
            "items": (
                [
                    dict(zip(("id", "candidate", "incumbent"), row, strict=True))
                    for row in zip(ids, *scores, strict=True)
                ]
                if args.items
                else None
            ),
        },
        as_json=True,
    )
    return {"promote": 0, "refuse": 1, "underpowered": 3}[result.outcome]


def cmd_eval_prompt(args: argparse.Namespace) -> int:
    """Answer a golden set with a prompt version and the one its route serves."""
    from assay.golden.prompt_eval import evaluate_prompt

    result = evaluate_prompt(
        args.name,
        args.version,
        args.golden_set,
        actor="cli",
        concurrency=args.concurrency,
    )
    _out(result, as_json=True)
    return 0


def cmd_eval_performance(args: argparse.Namespace) -> int:
    """Two configured endpoints under the same load, through the I7 gate."""
    from assay.core.config import get_settings
    from assay.golden.sets import read_jsonl
    from assay.release.performance import gate, load_run

    endpoints = get_settings().invoke.endpoints
    missing = {args.candidate, args.baseline} - endpoints.keys()
    if missing:
        print(f"not in invoke.endpoints: {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    if args.runs < 3:
        print("the gate needs at least 3 runs a side", file=sys.stderr)
        return 2
    prompts = [str(r["prompt"]) for r in read_jsonl(Path(args.prompts))]
    runs: dict[str, list[list[float]]] = {"candidate": [], "baseline": []}
    # Alternating, so a slow minute on the machine falls on both sides.
    for _ in range(args.runs):
        for side, name in (("candidate", args.candidate), ("baseline", args.baseline)):
            e = endpoints[name]
            runs[side].append(
                load_run(
                    e.base_url,
                    e.model,
                    prompts,
                    concurrency=args.concurrency,
                    timeout=e.timeout_seconds,
                    api_key=e.api_key.get_secret_value() if e.api_key else None,
                )
            )
    decision = gate(runs["candidate"], runs["baseline"], tolerance=args.tolerance)
    _out(decision.as_dict(), as_json=True)
    return 0 if decision.outcome == "promote" else 1


def cmd_judges_calibrate(args: argparse.Namespace) -> int:
    """Grade people's labelled items with a registered judge and record how far
    they agree."""
    import httpx

    from assay.core.config import get_settings
    from assay.golden.judges import JudgeCalibrations, calibrate, score
    from assay.golden.sets import read_jsonl
    from assay.llmops.online_judge import completer, load_judge

    judge, name, endpoint = load_judge(args.name, get_settings())
    rows = read_jsonl(Path(args.labels))
    judged: list[int] = []
    kept: list[Any] = []
    with httpx.Client() as client:
        ask = completer(name, endpoint, client)
        for row in rows:
            try:
                judged.append(score(judge, ask, str(row["input"]), str(row["output"]))[0])
                kept.append(row)
            except ValueError:
                continue
    unreadable = len(rows) - len(kept)
    if len(kept) < 30 or unreadable > 0.05 * len(rows):
        print(
            f"not recorded: {len(kept)} of {len(rows)} answers were on the scale; a "
            "calibration needs at least 30, and at most 5% unreadable",
            file=sys.stderr,
        )
        return 2
    twice = [r for r in kept if "human2" in r]
    report = calibrate(
        judge,
        judged,
        [int(r["human"]) for r in kept],
        locale=args.locale,
        lengths=[len(str(r["output"])) for r in kept],
        relabelled=(
            ([int(r["human"]) for r in twice], [int(r["human2"]) for r in twice])
            if twice
            else None
        ),
    )
    JudgeCalibrations().record(report)
    _out({**report.as_dict(), "unreadable": unreadable}, as_json=True)
    return 0


def cmd_judges_status(args: argparse.Namespace) -> int:
    from assay.llmops.online_judge import judge_status, online_rules

    status = judge_status(args.name, min_kappa=online_rules().min_kappa)
    _out(status, as_json=True)
    return 0 if any(v["may_gate"] for v in status["locales"].values()) else 1


def cmd_judges_anchors(args: argparse.Namespace) -> int:
    """Grade the anchors again; a judge that drifted from them is suspended."""
    import httpx

    from assay.core.config import get_settings
    from assay.golden.judges import JudgeCalibrations, score
    from assay.golden.sets import read_jsonl
    from assay.llmops.online_judge import completer, load_judge

    judge, name, endpoint = load_judge(args.name, get_settings())
    rows = read_jsonl(Path(args.anchors))
    with httpx.Client() as client:
        ask = completer(name, endpoint, client)
        again = [score(judge, ask, str(r["input"]), str(r["output"]))[0] for r in rows]
    agrees = JudgeCalibrations().check_anchors(
        judge, args.locale, [int(r["score"]) for r in rows], again
    )
    print("the judge still agrees with its anchors" if agrees else "drifted: suspended")
    return 0 if agrees else 1


def cmd_online_score(args: argparse.Namespace) -> int:
    from assay.llmops.online_judge import score_traces

    report = score_traces(limit=args.limit)
    _out(report.as_dict(), as_json=True)
    return 1 if report.error or report.refused else 0


def cmd_online_drift(args: argparse.Namespace) -> int:
    from assay.llmops.online_judge import route_drift

    report = route_drift(args.route)
    _out(report, as_json=True)
    return {"stable": 0, "drift": 1, "too_few_calls": 3}[report["status"]]


def cmd_deployments(args: argparse.Namespace) -> int:
    from assay.deployment.manager import get_deployment_manager

    manager = get_deployment_manager()
    _rule("deployments")
    for d in manager.list(limit=args.limit):
        print(
            f"  {d.created_at[:19]}  {d.strategy.value:<11} {d.state.value:<12} "
            f"v{d.current_version}  {d.message[:60]}"
        )
    health = manager.health()
    print(f"\n  endpoint health : {health.status.value}  {health.checks}")
    return 0


# --------------------------------------------------------------------------- #
# traffic / drift / retraining
# --------------------------------------------------------------------------- #
def cmd_simulate(args: argparse.Namespace) -> int:
    from scripts.simulate_traffic import simulate

    stats = simulate(
        rows=args.rows,
        drift=args.drift,
        drift_strength=args.strength,
        label_fraction=args.label_fraction,
        seed=args.seed,
    )
    _rule("traffic simulation")
    for key, value in stats.items():
        print(f"  {key:22s} {value}")
    return 0


def cmd_drift_scan(args: argparse.Namespace) -> int:
    from assay.monitoring.service import get_monitoring_service

    report = get_monitoring_service().run_drift_scan()
    _rule("drift scan")
    print(report.render_text())
    if args.json:
        _out(report.model_dump(mode="json"), as_json=True)
    return 2 if report.drift_detected else 0


def cmd_drift_list(args: argparse.Namespace) -> int:
    from assay.monitoring.drift import recent_drift_reports

    _rule("drift history")
    for r in recent_drift_reports(limit=args.limit):
        flag = "DRIFT" if r["drift_detected"] else "ok   "
        print(
            f"  {r['created_at'][:19]}  {flag}  score={r['dataset_drift_score']:.4f}  "
            f"features={len(r['drifted_features'])}"
        )
    return 0


def cmd_retrain(args: argparse.Namespace) -> int:
    from assay.retraining.pipeline import RetrainingPipeline
    from assay.retraining.trigger import evaluate_trigger

    if args.check_only:
        decision = evaluate_trigger(force=args.force)
        _rule("retraining trigger")
        print(decision.render_text())
        return 0 if not decision.should_retrain else 2

    result = RetrainingPipeline().run(force=args.force, deploy=args.deploy)
    _rule("retraining")
    print(f"  triggered        : {result.triggered}")
    print(f"  trigger          : {result.trigger.value if result.trigger else '-'}")
    print(f"  status           : {result.status.value}")
    print(f"  reason           : {result.reason}")
    print(f"  candidate        : v{result.candidate_version}")
    print(f"  production        : v{result.production_version}")
    print(f"  deployed         : {result.deployed}")
    if result.comparison:
        c = result.comparison
        print(
            f"  comparison       : {c.metric} candidate={c.candidate_score:.4f} "
            f"baseline={c.baseline_score:.4f} delta={c.improvement:+.4f} "
            f"(min {c.min_improvement}) -> {c.decision}"
        )
    print(f"  message          : {result.message}")
    if args.json:
        _out(result.model_dump(mode="json"), as_json=True)
    return 0


# --------------------------------------------------------------------------- #
# llmops
# --------------------------------------------------------------------------- #
def cmd_llm_generate(args: argparse.Namespace) -> int:
    from assay.llmops.client import get_llm_client
    from assay.schemas.llm import LLMGenerateRequest

    variables: dict[str, Any] = {}
    for item in args.var or []:
        if "=" not in item:
            print(f"invalid --var {item!r}; expected key=value")
            return 1
        key, value = item.split("=", 1)
        variables[key] = value

    response = get_llm_client().generate(
        LLMGenerateRequest(
            prompt_name=args.prompt,
            prompt_version=args.prompt_version,
            variables=variables,
            text=args.text,
            model=args.model,
            provider=args.provider,
        )
    )
    _rule("llm response")
    print(response.text)
    print(
        f"\n  provider={response.provider} model={response.model} "
        f"prompt={response.prompt_name}@{response.prompt_version}"
    )
    print(
        f"  tokens: in={response.usage.input_tokens} out={response.usage.output_tokens} "
        f"total={response.usage.total_tokens} (estimated={response.usage.estimated})"
    )
    print(
        f"  latency={response.latency_ms:.1f}ms cost=${response.estimated_cost_usd:.6f} "
        f"trace={response.trace_id}"
    )
    if response.safety:
        print(
            f"  safety: passed={response.safety.passed} "
            f"risk={response.safety.risk_score} "
            f"triggered={[f.check for f in response.safety.triggered_findings]}"
        )
    return 0


def cmd_llm_prompts(args: argparse.Namespace) -> int:
    from assay.llmops.prompts.registry import get_prompt_registry

    registry = get_prompt_registry()
    _rule("prompt library")
    for name in registry.list_names():
        versions = registry.list_versions(name)
        print(f"  {name}")
        for v in versions:
            marker = " (latest)" if v.version == versions[-1].version else ""
            print(
                f"      {v.version:<8} hash={v.content_hash[:10]} "
                f"vars={v.variables} tags={v.tags}{marker}"
            )
    return 0


def cmd_llm_eval(args: argparse.Namespace) -> int:
    from assay.llmops.evaluation.runner import EvaluationRunner, compare

    runner = EvaluationRunner()
    if args.compare:
        version_a, version_b = args.compare
        result_a = runner.run(args.dataset, prompt_version=version_a, suite="cli-compare")
        result_b = runner.run(args.dataset, prompt_version=version_b, suite="cli-compare")
        comparison = compare(result_a, result_b, args.metric)
        _rule(f"prompt A/B: {comparison.variant_a} vs {comparison.variant_b}")
        print(f"  metric   : {comparison.metric}")
        print(f"  A ({comparison.variant_a}) : {comparison.score_a:.4f}")
        print(f"  B ({comparison.variant_b}) : {comparison.score_b:.4f}")
        print(f"  delta    : {comparison.delta:+.4f}")
        print(f"  winner   : {comparison.winner}")
        print("\n  per metric:")
        for name, values in comparison.per_metric.items():
            print(
                f"    {name:<20} A={values['a']:.4f}  B={values['b']:.4f}  "
                f"delta={values['delta']:+.4f}"
            )
        print(f"\n  cost: A=${comparison.cost_a_usd:.6f} B=${comparison.cost_b_usd:.6f}")
        print(
            f"  latency: A={comparison.latency_a_ms:.1f}ms B={comparison.latency_b_ms:.1f}ms"
        )
        return 0

    result = runner.run(
        args.dataset,
        prompt_version=args.prompt_version,
        model=args.model,
        provider=args.provider,
        suite=args.suite,
    )
    _rule(f"llm evaluation: {result.dataset}")
    print(f"  id           : {result.id}")
    print(f"  provider     : {result.provider}  model: {result.model}")
    print(f"  prompt       : {result.prompt_name}@{result.prompt_version}")
    print(f"  cases        : {result.n_cases}")
    print(f"  tokens       : {result.total_tokens}  cost: ${result.total_cost_usd:.6f}")
    print("\n  scores:")
    for name, value in sorted(result.aggregate.items()):
        print(f"    {name:<22} {value:.4f}")
    if result.provider == "mock":
        print(
            "\n  NOTE: the mock provider is deterministic and offline. These "
            "scores exercise the evaluation harness; they do not measure the "
            "quality of any real model."
        )
    return 0


def cmd_llm_cost(args: argparse.Namespace) -> int:
    from assay.llmops.cost import get_cost_tracker
    from assay.llmops.token_tracking import get_trace_store

    tracker = get_cost_tracker()
    summary = tracker.summary()
    totals = get_trace_store().token_totals(30)
    _rule("llm cost and tokens (30 days)")
    print(f"  calls            : {totals['calls']} ({totals['failed_calls']} failed)")
    print(
        f"  tokens           : {totals['total_tokens']} "
        f"(in {totals['input_tokens']} / out {totals['output_tokens']})"
    )
    print(f"  avg latency      : {totals['avg_latency_ms']} ms")
    print(
        f"  cost today       : ${summary.today_cost_usd:.6f} "
        f"({summary.daily_budget_used_pct:.1f}% of ${summary.daily_budget_usd})"
    )
    print(
        f"  cost this month  : ${summary.month_cost_usd:.6f} "
        f"({summary.monthly_budget_used_pct:.1f}% of ${summary.monthly_budget_usd})"
    )
    if summary.by_model:
        print("\n  by model:")
        for model, bucket in summary.by_model.items():
            print(
                f"    {model:<45} {bucket.requests:>5} calls  "
                f"{bucket.total_tokens:>8} tok  ${bucket.total_cost_usd:.6f}"
            )
    return 0


def cmd_llm_safety(args: argparse.Namespace) -> int:
    from assay.llmops.safety.checks import get_safety_screen

    verdict = get_safety_screen().screen(args.text, args.output or "", args.context or "")
    _rule("safety screen")
    print(f"  passed     : {verdict.passed}")
    print(f"  blocked    : {verdict.blocked}")
    print(f"  risk score : {verdict.risk_score}")
    for finding in verdict.findings:
        mark = "HIT " if finding.triggered else "    "
        print(f"  [{mark}] {finding.check:<26} {finding.detail}")
    print(f"\n  {verdict.detail}")
    return 0


# --------------------------------------------------------------------------- #
# status / serve
# --------------------------------------------------------------------------- #
def cmd_status(args: argparse.Namespace) -> int:
    from assay.api.routes.dashboard import dashboard_data

    data = dashboard_data()
    if args.json:
        _out(data, as_json=True)
        return 0

    service = data["service"]
    _rule("Assay platform status")
    print(
        f"  environment : {service['environment']}  v{service['version']}  "
        f"commit {service['git_commit']}"
    )
    print(
        f"  backends    : deploy={service['deployment_provider']} "
        f"registry={service['registry_backend']} llm={service['llm_provider']} "
        f"aws={'on' if service['aws_enabled'] else 'off'}"
    )

    model = data["model"]
    print("\n  MODEL")
    if model.get("available"):
        print(
            f"    production v{model['current_version']} ({model['algorithm']}), "
            f"previous v{model['previous_version']}"
        )
        print(
            f"    roc_auc={model['metrics'].get('roc_auc', 0):.4f} "
            f"f1={model['metrics'].get('f1', 0):.4f}"
        )
        print(f"    dataset {model['dataset_version']}, {model['total_versions']} versions")
    else:
        print("    no production model")

    deployment = data["deployment"]
    print("\n  DEPLOYMENT")
    if deployment.get("available"):
        print(
            f"    {deployment['endpoint']}: {deployment['state']} / "
            f"{deployment['health']} via {deployment['strategy']}"
        )
        print(f"    traffic {deployment['traffic']}")
    else:
        print("    none")

    drift = data["drift"]
    print("\n  DRIFT")
    if drift.get("available"):
        print(
            f"    score {drift['dataset_drift_score']:.4f} "
            f"(threshold {drift['threshold']}) -> "
            f"{'DETECTED' if drift['drift_detected'] else 'stable'}"
        )
        print(f"    drifted features: {drift['drifted_features']}")
        print(f"    concept drift: {drift['concept_drift_status']}")
    else:
        print("    no scan yet")

    system = data["system"]
    print("\n  SYSTEM")
    if "requests" not in system:
        print(f"    unavailable: {system.get('error', 'no data')}")
    else:
        print(
            f"    {system['requests']} requests/60min  err={system['error_rate']:.2%}  "
            f"p95={system['latency_p95_ms']:.1f}ms  cpu={system['cpu_percent']}%  "
            f"mem={system['memory_percent']}%"
        )

    llm = data["llm"]
    print("\n  LLM")
    print(
        f"    {llm['provider']}/{llm['model']}  {llm['calls']} calls  "
        f"{llm['total_tokens']} tokens  ${llm['today_cost_usd']:.6f} today"
    )

    retraining = data["retraining"]
    print("\n  RETRAINING")
    print(f"    would trigger: {retraining['would_trigger']} -- {retraining['reason']}")

    print(f"\n  OPEN ALERTS : {data['alerts'].get('open_count', 0)}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "assay.api.main:app",
        host=args.host or settings.server.host,
        port=args.port or settings.server.port,
        workers=args.workers or settings.server.workers,
        reload=args.reload,
        log_config=None,
    )
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    _out(get_settings().redacted(), as_json=True)
    return 0


def cmd_aws_status(args: argparse.Namespace) -> int:
    from assay.aws.client import aws_status

    _rule("aws status")
    for key, value in aws_status().items():
        print(f"  {key:22s} {value}")
    return 0


# --------------------------------------------------------------------------- #
# artifacts
# --------------------------------------------------------------------------- #
def cmd_artifacts_list(args: argparse.Namespace) -> int:
    from assay.core.digest import short
    from assay.registry.artifacts import ArtifactRepository, registry_view
    from assay.registry.factory import get_registry

    entries = registry_view(ArtifactRepository(), get_registry(), args.kind)
    if args.json:
        _out([entry.model_dump(mode="json") for entry in entries], as_json=True)
        return 0
    _rule("artifacts")
    if not entries:
        print("  nothing registered")
        return 0
    print(f"  {'KIND':<16} {'NAME':<28} {'VER':>4}  DIGEST")
    for entry in entries:
        digest = short(entry.digest) if entry.digest else "pending (assay artifacts backfill)"
        print(f"  {entry.kind.value:<16} {entry.name:<28} {entry.version:>4}  {digest}")
    return 0


def cmd_artifacts_backfill(args: argparse.Namespace) -> int:
    from assay.core.digest import short
    from assay.registry.artifacts import ArtifactRepository, backfill_models
    from assay.registry.factory import get_registry

    settings = get_settings()
    report = backfill_models(
        ArtifactRepository(),
        get_registry(),
        verify=args.verify,
        dry_run=args.dry_run,
        scratch_dir=settings.paths.models_dir / "_cache",
    )
    if args.json:
        _out(report.model_dump(mode="json"), as_json=True)
    else:
        _rule("artifact backfill" + (" (dry run: nothing recorded)" if args.dry_run else ""))
        print(f"  recorded   : {len(report.recorded)}")
        print(f"  verified   : {len(report.verified)}")
        print(f"  skipped    : {len(report.skipped)} (already digested; --verify re-hashes)")
        print(f"  unreadable : {len(report.unreadable)}")
        print(f"  conflicts  : {len(report.conflicts)}")
        if report.unreadable or report.conflicts:
            print()
        for item in report.unreadable:
            print(f"  unreadable {item['model']}: {item['reason']}")
        for item in report.conflicts:
            print(
                f"  CONFLICT {item['model']}: recorded {short(item['recorded'])}, "
                f"file now gives {short(item['current'])}"
            )
    # A conflict means recorded content changed; an unreadable file is only reported.
    return 1 if report.conflicts else 0


def cmd_artifacts_register(args: argparse.Namespace) -> int:
    from pathlib import Path

    import yaml

    from assay.core.digest import short
    from assay.core.exceptions import ArtifactError
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    path = Path(args.file)
    if args.kind == "golden_set":
        from assay.golden.sets import load_manifest

        content = load_manifest(path)  # the manifest names a JSON Lines file per split
    else:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))  # JSON is YAML too
        if not isinstance(content, dict):
            raise ArtifactError(f"{args.file} must hold one object (a mapping)")
    record, created = register_artifact(
        ArtifactRepository(),
        args.kind,
        args.name,
        content,
        description=args.description or "",
        author="cli",
    )
    if args.json:
        _out({**record.model_dump(mode="json"), "created": created}, as_json=True)
        return 0
    state = "registered" if created else "unchanged; already"
    print(f"{record.kind.value} {record.name}: {state} version {record.version}")
    print(f"  digest {record.digest}  ({short(record.digest)})")
    return 0


# --------------------------------------------------------------------------- #
# policies
# --------------------------------------------------------------------------- #
def cmd_policies_show(args: argparse.Namespace) -> int:
    from assay.core.exceptions import ArtifactNotFoundError
    from assay.policy.active import GATE_POLICY, active_policy
    from assay.policy.spec import parse_policy
    from assay.registry.artifacts import ArtifactKind, ArtifactRepository

    if args.name:
        record = ArtifactRepository().latest(ArtifactKind.POLICY, args.name)
        if record is None:
            raise ArtifactNotFoundError(
                f"no policy {args.name!r}", kind="policy", name=args.name
            )
        reference = {"name": record.name, "version": record.version, "digest": record.digest}
        where = f"policy {record.name} version {record.version}"
        policy = parse_policy(record.content)
    else:
        active = active_policy()
        reference = active.reference.model_dump(mode="json")
        policy = active.policy
        where = (
            f"policy {active.reference.name} version {active.reference.version}"
            if active.reference.source == "registered"
            else f"derived from the profile's approval: block (register it as "
            f"'{GATE_POLICY}' to version it)"
        )
    if args.json:
        _out({**reference, "content": policy.content()}, as_json=True)
        return 0
    label = "the approval gate's policy now" if not args.name else "newest version"
    print(f"# {label}: {where}")
    print(f"# digest {reference['digest']}")
    print(policy.to_yaml(), end="")
    return 0


# --------------------------------------------------------------------------- #
# audit
# --------------------------------------------------------------------------- #
def cmd_audit_verify(args: argparse.Namespace) -> int:
    from assay.core.audit import get_audit_log

    report = get_audit_log().verify()
    if args.json:
        _out(report.as_dict(), as_json=True)
        return 0 if report.ok else 1
    if report.broken_seq is not None:
        print(f"BROKEN at event {report.broken_seq} (row {report.broken_id}): {report.reason}")
        print(f"  the first {report.events} event(s) verify")
        return 1
    head = f"head {report.head_seq} {report.head_hash}" if report.head_seq else "empty"
    print(f"{report.events} event(s) verify; {head}")
    if not report.ok:
        print(f"NOT OK: {report.reason}")
        return 1
    print("compare the head with the last audit line your log store kept")
    return 0


# --------------------------------------------------------------------------- #
# hallmarks and signing keys
# --------------------------------------------------------------------------- #
def _hallmark_line(record: Any) -> str:
    from assay.core.digest import short

    forced = "  FORCED" if record.forced else ""
    return (
        f"{record.id}  {record.status.value:<10}  {record.artifact.key}  "
        f"{short(record.artifact.digest)}  -> {record.scope.route} ({record.scope.stage})"
        f"{forced}"
    )


def cmd_hallmarks_list(args: argparse.Namespace) -> int:
    from assay.release.hallmarks import get_hallmark_store

    records = get_hallmark_store().recent(
        limit=args.limit, route=args.route, status=args.status, kind=args.kind, name=args.name
    )
    if args.json:
        _out([r.view() for r in records], as_json=True)
        return 0
    if not records:
        print("no hallmarks")
    for record in records:
        print(_hallmark_line(record))
    return 0


def _usage_line(label: str, usage: dict[str, Any]) -> str:
    """One hallmark's usage, on one line."""

    def ms(value: Any) -> str:
        return "-" if value is None else f"{value:g}ms"

    def share(value: Any) -> str:
        return "-" if value is None else f"{value:.1%}"

    per_1k = usage["cost_per_1k_usd"]
    return (
        f"  {label:<9} {usage['hallmark_id']}  calls {usage['calls']}  "
        f"errors {share(usage['error_rate'])}  invalid {share(usage['invalid_output_rate'])}  "
        f"cost ${usage['cost_usd']:.4f}  per 1k "
        f"{'-' if per_1k is None else f'${per_1k:.4f}'}  "
        f"p50 {ms(usage['latency_p50_ms'])}  p95 {ms(usage['latency_p95_ms'])}  "
        f"ttft p95 {ms(usage['ttft_p95_ms'])}"
        + (f"  blocked {usage['blocked']}" if usage.get("blocked") else "")
        + (f"  masked {usage['masked']}" if usage.get("masked") else "")
        + (f"  shadow calls {usage['shadow_calls']}" if usage["shadow_calls"] else "")
    )


def cmd_hallmarks_usage(args: argparse.Namespace) -> int:
    from assay.release.hallmarks import get_hallmark_store
    from assay.release.usage import usage_in_window

    get_hallmark_store().get(args.hallmark_id)
    usage = usage_in_window(args.hallmark_id, args.window).as_dict()
    if args.json:
        _out({"window": args.window, **usage}, as_json=True)
        return 0
    _rule(f"usage of {args.hallmark_id} over the last {args.window}")
    print(_usage_line("hallmark", usage))
    return 0


def cmd_routes_usage(args: argparse.Namespace) -> int:
    from assay.gateway.budgets import budget_view
    from assay.release.routes import get_route_store
    from assay.release.usage import usage_on_route

    route = get_route_store().get(args.route)
    rows = usage_on_route(route, args.window)
    budget = budget_view(route.name)
    if args.json:
        _out(
            {"route": route.name, "window": args.window, "hallmarks": rows, "budget": budget},
            as_json=True,
        )
        return 0
    _rule(f"usage on route {route.name} over the last {args.window}")
    for row in rows:
        print(_usage_line(row["role"], row))
    if budget is not None:
        state = "spent: calls are refused" if budget["exhausted"] else "open"
        print(
            f"budget  ${budget['spent_usd']:.6f} of ${budget['max_usd']:g} this "
            f"{budget['period']} (UTC), {state}; resets {budget['resets_at']}"
        )
    return 0


def _canary_shares(text: str) -> list[float]:
    """``--steps``: shares such as ``10,50,100``. A word that is not a number
    is a usage error, not a traceback; the controller checks the rest."""
    try:
        return [float(share) for share in text.split(",") if share.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"shares such as 10,50,100, not {text!r}") from None


def _canary_step_line(run: Any, step: Any) -> str:
    """One step of a canary run, on one line."""
    where = f"step {step.step} of {len(run.steps)} ({step.weight:g}%)"
    if step.outcome == "watching":
        return f"{where}: started {step.started_at}"

    def share(value: float | None) -> str:
        return "-" if value is None else f"{value:.1%}"

    figures = (
        f"{step.calls} calls, errors {share(step.error_rate)}, invalid "
        f"{share(step.invalid_output_rate)}, per 1k "
        f"{'-' if step.cost_per_1k_usd is None else f'${step.cost_per_1k_usd:.4f}'}, p95 "
        f"{'-' if step.latency_p95_ms is None else f'{step.latency_p95_ms:g}ms'}"
    )
    broke = "; ".join(b["text"] for b in step.breaches)
    return f"{where}: {step.outcome.replace('_', ' ')} ({figures})" + (
        f": {broke}" if broke else ""
    )


def _canary_progress(run: Any, printed: set[tuple[int, str]]) -> None:
    """Print each step's start and verdict once."""
    for step in run.results:
        if (step.step, step.outcome) not in printed:
            printed.add((step.step, step.outcome))
            print("  " + _canary_step_line(run, step))


def cmd_routes_canary(args: argparse.Namespace) -> int:
    import time

    from assay.core.exceptions import CanaryNotFoundError
    from assay.release.controller import RUNNING, SETTLED, CanaryController, shares_text

    controller = CanaryController()
    run = controller.start(
        args.route,
        args.hallmark_id,
        steps=args.steps,
        step_seconds=args.step_seconds,
        actor="cli",
        reason=args.reason or "",
    )
    printed: set[tuple[int, str]] = set()
    if not args.json:
        print(
            f"canary run {run.id}: {run.hallmark_id} on {run.route}, {shares_text(run.steps)}, "
            f"{run.step_seconds} s a step; {run.baseline_id} takes the rest"
        )
        _canary_progress(run, printed)
    if args.detach:
        if args.json:
            _out(run.view(), as_json=True)
        else:
            print(
                "detached: the API's job runner advances the run on its heartbeat; follow it "
                f"with `assay routes canaries {run.route}`"
            )
        return 0
    try:
        while run.status == RUNNING:
            time.sleep(min(5.0, float(run.step_seconds)))
            run = controller.advance(run.id)
            if not args.json:
                _canary_progress(run, printed)
    except KeyboardInterrupt:
        try:
            run = controller.cancel(run.route, actor="cli", reason="stopped at the terminal")
        except CanaryNotFoundError:  # it ended meanwhile
            run = controller.get(run.id)
    if args.json:
        _out(run.view(), as_json=True)
    else:
        print(run.outcome)
    return 0 if run.status == SETTLED else 3


def cmd_routes_canaries(args: argparse.Namespace) -> int:
    from assay.release.controller import CanaryController, shares_text
    from assay.release.routes import get_route_store

    route = get_route_store().get(args.route)
    runs = CanaryController().runs_on(route.name, args.limit)
    if args.json:
        _out({"route": route.name, "runs": [run.view() for run in runs]}, as_json=True)
        return 0
    if not runs:
        print(f"no canary has run on route {route.name}")
    for run in runs:
        _rule(f"{run.id}  {run.status}  {run.hallmark_id}  {shares_text(run.steps)}")
        print(f"  started by {run.requested_by or '-'} at {run.created_at}")
        for step in run.results:
            print("  " + _canary_step_line(run, step))
        if run.outcome:
            print(f"  {run.outcome}")
    return 0


def cmd_routes_canary_cancel(args: argparse.Namespace) -> int:
    from assay.release.controller import CanaryController

    run = CanaryController().cancel(args.route, actor="cli", reason=args.reason or "")
    if args.json:
        _out(run.view(), as_json=True)
    else:
        print(run.outcome)
    return 0


def cmd_hallmarks_show(args: argparse.Namespace) -> int:
    from assay.core.digest import short
    from assay.release.hallmarks import get_hallmark_store

    store = get_hallmark_store()
    record = store.get(args.hallmark_id)
    dependencies = store.dependencies(args.hallmark_id)
    if args.json:
        _out(
            {**record.view(), "dependencies": [d.__dict__ for d in dependencies]}, as_json=True
        )
        return 0
    policy = record.policy
    print(_hallmark_line(record))
    print(
        f"  policy     {policy.name or '-'} v{policy.version or '-'} "
        f"{short(policy.digest)} ({policy.source})"
    )
    print(f"  requested  by {record.requested_by or '-'} at {record.created_at}")
    if record.signed:
        print(
            f"  decided    {record.decision} by {record.approved_by or 'the policy'} at "
            f"{record.issued_at}; key {record.key_id}"
        )
    if record.reason:
        print(f"  reason     {record.reason}")
    if record.status_reason:
        print(f"  status     {record.status.value}: {record.status_reason}")
    _print_checks(record)
    for dep in dependencies:
        version = f" v{dep.version}" if dep.version is not None else ""
        print(f"  depends on {dep.kind} {dep.name}{version} ({dep.binding})")
    return 0


def cmd_hallmarks_verify(args: argparse.Namespace) -> int:
    from assay.release.dependencies import verify_fully
    from assay.release.hallmarks import get_hallmark_store

    record = get_hallmark_store().get(args.hallmark_id)
    result = verify_fully(record, deep=args.deep)
    if args.json:
        _out(result.as_dict(), as_json=True)
        return 0 if result.serves else 1
    print(_hallmark_line(record))
    if record.signed:
        print(
            f"  signature  {'valid' if result.signature_valid else 'INVALID'}; record "
            f"{'consistent' if result.record_consistent else 'INCONSISTENT'}"
        )
    for dep in result.dependencies:
        detail = f": {dep.detail}" if dep.detail else ""
        print(f"  {'holds' if dep.holds else 'FAILS':<10} {dep.kind} {dep.name}{detail}")
    if result.serves:
        print("SERVES")
        return 0
    print("DOES NOT SERVE: " + "; ".join(result.failures()))
    return 1


def _hallmark_request(args: argparse.Namespace, reason: str | None) -> Any:
    from assay.release.decisions import HallmarkRequest

    return HallmarkRequest(
        kind=args.kind,
        name=args.name,
        version=args.version,
        stage=args.stage,
        route=args.route,
        golden_set=args.golden_set,
        reason=reason,
    )


def _print_checks(record: Any) -> None:
    for check in record.checks:
        mark = "pass" if check.passed else ("FAIL" if check.blocking else "warn")
        print(
            f"  check      {mark}  {check.name}{'  ' + check.detail if check.detail else ''}"
        )


def cmd_hallmarks_request(args: argparse.Namespace) -> int:
    from assay.release.decisions import get_decision_service

    record = get_decision_service().request(_hallmark_request(args, args.reason), actor="cli")
    if args.json:
        _out(record.view(), as_json=True)
        return 0
    print(_hallmark_line(record))
    _print_checks(record)
    if record.status.value == "pending":
        print(
            f"  {record.status_reason}: an approver approves it with "
            f"POST /api/v1/hallmarks/{record.id}/approve"
        )
    return 0


def cmd_hallmarks_force(args: argparse.Namespace) -> int:
    from assay.release.decisions import get_decision_service

    record = get_decision_service().force(
        _hallmark_request(args, args.reason), actor="cli", reason=args.reason
    )
    if args.json:
        _out(record.view(), as_json=True)
        return 0
    print(_hallmark_line(record))
    _print_checks(record)
    print("  forced: signed and audited as forced, and flagged wherever it is shown")
    return 0


def cmd_hallmarks_revoke(args: argparse.Namespace) -> int:
    from assay.release.decisions import get_decision_service

    record = get_decision_service().revoke(args.hallmark_id, actor="cli", reason=args.reason)
    if args.json:
        _out(record.view(), as_json=True)
        return 0
    print(_hallmark_line(record))
    return 0


def cmd_keys_show(args: argparse.Namespace) -> int:
    from assay.core.signing import ALGORITHM, get_keyring

    keys = get_keyring().public_keys()
    if args.json:
        _out({"algorithm": ALGORITHM, "keys": keys}, as_json=True)
        return 0
    if not keys:
        print("no signing key yet; one is generated when the first hallmark is signed")
    for key in keys:
        role = "signing" if key["signing"] else "trusted"
        print(f"{key['key_id']}  {role:<8} {key['public_key']}")
    return 0


def cmd_keys_rotate(args: argparse.Namespace) -> int:
    from assay.core.audit import get_audit_log
    from assay.core.signing import get_keyring

    keyring = get_keyring()
    previous = keyring.current_key_id()
    key = keyring.rotate()
    get_audit_log().record(
        "signing_key.rotate",
        "signing_key",
        key.key_id,
        actor="cli",
        detail={"previous_key_id": previous},
    )
    if args.json:
        _out({"key_id": key.key_id, "previous_key_id": previous}, as_json=True)
        return 0
    print(f"signing with {key.key_id}; {previous} stays trusted for verification")
    return 0


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assay", description="Assay: release control for ML models and LLM prompts"
    )
    parser.add_argument("--env", help="override ASSAY_ENV for this invocation")
    parser.add_argument("--json", action="store_true", help="emit JSON where supported")
    sub = parser.add_subparsers(dest="command", required=True)

    # data
    data = sub.add_parser("data", help="dataset generation, validation, versions")
    data_sub = data.add_subparsers(dest="subcommand", required=True)
    gen = data_sub.add_parser("generate", help="generate the sample datasets")
    gen.add_argument("--force", action="store_true", help="overwrite existing files")
    gen.set_defaults(func=cmd_data_generate)
    val = data_sub.add_parser("validate", help="run the validation suite")
    val.add_argument("--version", help="registered dataset version")
    val.add_argument("--path", help="path to a CSV file")
    val.set_defaults(func=cmd_data_validate)
    ver = data_sub.add_parser("versions", help="list dataset versions")
    ver.set_defaults(func=cmd_data_versions)

    # train
    train = sub.add_parser("train", help="run the training pipeline")
    train.add_argument("--dataset-version")
    train.add_argument("--dataset-path")
    train.add_argument("--algorithm")
    train.add_argument("--run-name")
    tune_group = train.add_mutually_exclusive_group()
    tune_group.add_argument("--tune", dest="tune", action="store_true", default=None)
    tune_group.add_argument("--no-tune", dest="tune", action="store_false")
    train.set_defaults(func=cmd_train)

    # promote
    promote = sub.add_parser("promote", help="run the approval gate and promote")
    promote.add_argument("--version", type=int)
    promote.add_argument("--stage", default="Production")
    promote.add_argument(
        "--no-compare",
        action="store_true",
        help="skip the champion/challenger comparison",
    )
    promote.set_defaults(func=cmd_promote)

    models = sub.add_parser("models", help="list registered model versions")
    models.set_defaults(func=cmd_models)

    # deploy
    deploy = sub.add_parser("deploy", help="deploy a model version")
    deploy.add_argument("--version", type=int)
    deploy.add_argument("--strategy", choices=["blue_green", "canary", "shadow", "direct"])
    deploy.add_argument("--reason", default="cli deployment")
    deploy.add_argument(
        "--hallmark",
        help="the hallmark to roll out (default: the newest valid one for the version)",
    )
    deploy.add_argument(
        "--force",
        action="store_true",
        help="removed: use `assay hallmarks force`, then deploy under that hallmark",
    )
    deploy.set_defaults(func=cmd_deploy)

    rollback = sub.add_parser("rollback", help="roll back to the previous version")
    rollback.add_argument("--to-version", type=int)
    rollback.add_argument("--reason", default="cli rollback")
    rollback.set_defaults(func=cmd_rollback)

    deployments = sub.add_parser("deployments", help="deployment history")
    deployments.add_argument("--limit", type=int, default=10)
    deployments.set_defaults(func=cmd_deployments)

    # simulate
    simulate = sub.add_parser("simulate", help="send synthetic traffic to the model")
    simulate.add_argument("--rows", type=int, default=500)
    simulate.add_argument(
        "--drift",
        default="none",
        choices=["none", "covariate", "categorical", "concept", "severe"],
    )
    simulate.add_argument("--strength", type=float, default=1.0)
    simulate.add_argument(
        "--label-fraction",
        type=float,
        default=0.0,
        help="fraction of requests to submit ground-truth labels for",
    )
    simulate.add_argument("--seed", type=int, default=None)
    simulate.set_defaults(func=cmd_simulate)

    # drift
    drift = sub.add_parser("drift", help="drift detection")
    drift_sub = drift.add_subparsers(dest="subcommand", required=True)
    scan = drift_sub.add_parser("scan", help="run a drift scan")
    scan.set_defaults(func=cmd_drift_scan)
    dlist = drift_sub.add_parser("list", help="drift history")
    dlist.add_argument("--limit", type=int, default=10)
    dlist.set_defaults(func=cmd_drift_list)

    # retrain
    retrain = sub.add_parser("retrain", help="run the retraining pipeline")
    retrain.add_argument("--force", action="store_true", help="ignore triggers")
    retrain.add_argument(
        "--check-only", action="store_true", help="evaluate triggers without training"
    )
    deploy_group = retrain.add_mutually_exclusive_group()
    deploy_group.add_argument("--deploy", dest="deploy", action="store_true", default=None)
    deploy_group.add_argument("--no-deploy", dest="deploy", action="store_false")
    retrain.set_defaults(func=cmd_retrain)

    # llm
    llm = sub.add_parser("llm", help="LLMOps commands")
    llm_sub = llm.add_subparsers(dest="subcommand", required=True)

    gen_llm = llm_sub.add_parser("generate", help="invoke the configured LLM")
    gen_llm.add_argument("--prompt", help="prompt name from the library")
    gen_llm.add_argument("--prompt-version")
    gen_llm.add_argument("--var", action="append", help="key=value prompt variable")
    gen_llm.add_argument("--text", help="raw prompt text instead of a named prompt")
    gen_llm.add_argument("--model")
    gen_llm.add_argument("--provider")
    gen_llm.set_defaults(func=cmd_llm_generate)

    prompts = llm_sub.add_parser("prompts", help="list prompt versions")
    prompts.set_defaults(func=cmd_llm_prompts)

    ev = llm_sub.add_parser("eval", help="run an evaluation suite")
    ev.add_argument("--dataset", default="support_triage")
    ev.add_argument("--prompt-version")
    ev.add_argument("--model")
    ev.add_argument("--provider")
    ev.add_argument("--suite", default="cli")
    ev.add_argument("--metric", default="overall")
    ev.add_argument(
        "--compare",
        nargs=2,
        metavar=("VERSION_A", "VERSION_B"),
        help="A/B two prompt versions",
    )
    ev.set_defaults(func=cmd_llm_eval)

    cost = llm_sub.add_parser("cost", help="token and cost summary")
    cost.set_defaults(func=cmd_llm_cost)

    safety = llm_sub.add_parser("safety", help="run the safety screen on text")
    safety.add_argument("text")
    safety.add_argument("--output", help="model output to screen as well")
    safety.add_argument("--context", help="grounding context")
    safety.set_defaults(func=cmd_llm_safety)

    # artifacts
    artifacts = sub.add_parser("artifacts", help="content-addressed artifacts and digests")
    artifacts_sub = artifacts.add_subparsers(dest="subcommand", required=True)
    alist = artifacts_sub.add_parser("list", help="the newest version of every artifact")
    alist.add_argument("--kind", help="only this kind: model, prompt, golden_set, policy, ...")
    alist.set_defaults(func=cmd_artifacts_list)
    backfill = artifacts_sub.add_parser(
        "backfill", help="digest model versions registered before digests existed"
    )
    backfill.add_argument(
        "--verify",
        action="store_true",
        help="also re-hash versions that have a digest, and report any that changed",
    )
    backfill.add_argument(
        "--dry-run", action="store_true", help="hash and report; record nothing"
    )
    backfill.set_defaults(func=cmd_artifacts_backfill)
    register = artifacts_sub.add_parser(
        "register", help="register a prompt, golden set or policy from its file"
    )
    register.add_argument("kind", help="the artifact kind: prompt, golden_set or policy")
    register.add_argument("name", help="the artifact's name, e.g. support-summary")
    register.add_argument(
        "file",
        help="YAML or JSON holding the content; for a golden set, its manifest, which "
        "names a JSON Lines file for each split",
    )
    register.add_argument("--description", help="what this version is for")
    register.set_defaults(func=cmd_artifacts_register)

    # policies
    policies = sub.add_parser("policies", help="the rules the approval gate decides under")
    policies_sub = policies.add_subparsers(dest="subcommand", required=True)
    pshow = policies_sub.add_parser(
        "show", help="print the gate's policy now (or a named policy) as YAML"
    )
    pshow.add_argument(
        "name", nargs="?", help="a registered policy's name; default: the gate's"
    )
    pshow.set_defaults(func=cmd_policies_show)

    # audit
    audit = sub.add_parser("audit", help="the hash-chained audit log")
    audit_sub = audit.add_subparsers(dest="subcommand", required=True)
    averify = audit_sub.add_parser(
        "verify", help="walk the hash chain; exit 1 at the first event that does not fit"
    )
    averify.set_defaults(func=cmd_audit_verify)

    # hallmarks
    hallmarks = sub.add_parser("hallmarks", help="signed release decisions")
    hallmarks_sub = hallmarks.add_subparsers(dest="subcommand", required=True)
    hlist = hallmarks_sub.add_parser("list", help="hallmarks, newest first")
    hlist.add_argument("--route")
    hlist.add_argument(
        "--status", choices=["pending", "valid", "refused", "stale", "revoked", "superseded"]
    )
    hlist.add_argument("--kind", choices=["model", "prompt"])
    hlist.add_argument("--name")
    hlist.add_argument("--limit", type=int, default=50)
    hlist.set_defaults(func=cmd_hallmarks_list)
    hshow = hallmarks_sub.add_parser("show", help="one hallmark and what it was decided on")
    hshow.add_argument("hallmark_id")
    hshow.set_defaults(func=cmd_hallmarks_show)
    husage = hallmarks_sub.add_parser(
        "usage", help="calls, errors, cost per 1,000 calls and latency over a window"
    )
    husage.add_argument("hallmark_id")
    husage.add_argument("--window", default="24h", help="30m, 24h, 7d (default 24h)")
    husage.set_defaults(func=cmd_hallmarks_usage)
    hverify = hallmarks_sub.add_parser(
        "verify", help="check signature, record and dependencies; exit 1 unless it serves"
    )
    hverify.add_argument("hallmark_id")
    hverify.add_argument(
        "--deep", action="store_true", help="also re-hash a model's file (slow for big models)"
    )
    hverify.set_defaults(func=cmd_hallmarks_verify)
    for command, helptext in (
        ("request", "decide a hallmark for one artifact version, route and stage"),
        ("force", "issue a forced hallmark: the checks run and are recorded, then ignored"),
    ):
        hreq = hallmarks_sub.add_parser(command, help=helptext)
        hreq.add_argument("kind", choices=["model", "prompt"])
        hreq.add_argument("name")
        hreq.add_argument("version", type=int)
        hreq.add_argument("--stage", choices=["staging", "production"], default="production")
        hreq.add_argument(
            "--route", help="default: the model's endpoint or the prompt's route"
        )
        hreq.add_argument(
            "--golden-set", dest="golden_set", help="prompts: a golden set's name"
        )
        hreq.add_argument(
            "--reason", required=command == "force", help="why (required to force)"
        )
        hreq.set_defaults(
            func=cmd_hallmarks_request if command == "request" else cmd_hallmarks_force
        )
    hrevoke = hallmarks_sub.add_parser("revoke", help="withdraw a valid hallmark")
    hrevoke.add_argument("hallmark_id")
    hrevoke.add_argument("--reason", required=True)
    hrevoke.set_defaults(func=cmd_hallmarks_revoke)

    # routes
    routes = sub.add_parser("routes", help="the names callers use, pointing at hallmarks")
    routes_sub = routes.add_subparsers(dest="subcommand", required=True)
    rlist = routes_sub.add_parser("list", help="every route and what it serves")
    rlist.set_defaults(func=cmd_routes_list)
    rshow = routes_sub.add_parser("show", help="one route, its hallmarks and its history")
    rshow.add_argument("route")
    rshow.add_argument("--history", type=int, default=20)
    rshow.set_defaults(func=cmd_routes_show)
    rusage = routes_sub.add_parser(
        "usage", help="usage of every hallmark the route names, over a window"
    )
    rusage.add_argument("route")
    rusage.add_argument("--window", default="24h", help="30m, 24h, 7d (default 24h)")
    rusage.set_defaults(func=cmd_routes_usage)
    rpromote = routes_sub.add_parser(
        "promote", help="move a prompt route to a hallmark: direct, canary or shadow"
    )
    rpromote.add_argument("route")
    rpromote.add_argument("hallmark_id")
    rpromote.add_argument(
        "--strategy", choices=["direct", "blue_green", "canary", "shadow"], default="direct"
    )
    rpromote.add_argument(
        "--weight", type=float, help="a canary's share of traffic, in percent"
    )
    rpromote.add_argument("--reason")
    rpromote.set_defaults(func=cmd_routes_promote)
    rrollback = routes_sub.add_parser(
        "rollback", help="return a route to its previous hallmark that still serves"
    )
    rrollback.add_argument("route")
    rrollback.add_argument("--reason", default="manual rollback")
    rrollback.set_defaults(func=cmd_routes_rollback)
    rcanary = routes_sub.add_parser(
        "canary",
        help="run a prompt canary in steps, held to the policy's SLOs at every step",
    )
    rcanary.add_argument("route")
    rcanary.add_argument("hallmark_id")
    rcanary.add_argument(
        "--steps",
        type=_canary_shares,
        help="shares of traffic, rising, such as 10,50,100; 100 is added if missing "
        "(default: the deployment settings' canary steps)",
    )
    rcanary.add_argument(
        "--step-seconds",
        type=int,
        help="how long each step lasts (default: the deployment settings' canary step time)",
    )
    rcanary.add_argument("--reason")
    rcanary.add_argument(
        "--detach",
        action="store_true",
        help="start the run and return; the API's job runner advances it",
    )
    rcanary.set_defaults(func=cmd_routes_canary)
    rcanaries = routes_sub.add_parser(
        "canaries", help="the release controller's runs on a route, newest first"
    )
    rcanaries.add_argument("route")
    rcanaries.add_argument("--limit", type=int, default=10)
    rcanaries.set_defaults(func=cmd_routes_canaries)
    rcancel = routes_sub.add_parser(
        "canary-cancel",
        help="stop the canary running on a route; the route stays as its last step left it",
    )
    rcancel.add_argument("route")
    rcancel.add_argument("--reason")
    rcancel.set_defaults(func=cmd_routes_canary_cancel)
    rinvoke = routes_sub.add_parser(
        "invoke", help="call a prompt route, as POST /api/v1/invoke/{route} does"
    )
    rinvoke.add_argument("route")
    rinvoke.add_argument("--vars", help="the variables, as a JSON object")
    rinvoke.add_argument(
        "--var", action="append", metavar="NAME=VALUE", help="one string variable (repeatable)"
    )
    rinvoke.add_argument("--key", help="the split key (default: a new request id)")
    rinvoke.set_defaults(func=cmd_routes_invoke)
    rresolve = routes_sub.add_parser(
        "resolve", help="where a split key lands on a prompt route; calls nothing"
    )
    rresolve.add_argument("route")
    rresolve.add_argument("key")
    rresolve.set_defaults(func=cmd_routes_resolve)

    # eval
    evaluation = sub.add_parser("eval", help="paired evaluation of a candidate (Phase 4)")
    eval_sub = evaluation.add_subparsers(dest="subcommand", required=True)
    paired = eval_sub.add_parser(
        "paired", help="paired bootstrap of two JSONL runs ({id, output, reference})"
    )
    paired.add_argument("candidate")
    paired.add_argument("incumbent")
    paired.add_argument(
        "--scorer", default="token_f1", choices=["exact_match", "token_f1", "json_valid"]
    )
    paired.add_argument(
        "--rule", default="superiority", choices=["superiority", "non_inferiority"]
    )
    paired.add_argument("--min-effect", type=float, default=0.0)
    paired.add_argument("--margin", type=float, default=0.01)
    paired.add_argument("--seed", type=int, default=0)
    paired.add_argument("--items", action="store_true", help="include per-item scores")
    paired.set_defaults(func=cmd_eval_paired)
    eprompt = eval_sub.add_parser(
        "prompt",
        help="answer a golden set with a prompt version and the one its route serves; "
        "a hallmark is decided on the stored answers",
    )
    eprompt.add_argument("name")
    eprompt.add_argument("version", type=int)
    eprompt.add_argument("--golden-set", required=True)
    eprompt.add_argument("--concurrency", type=int, default=4, choices=range(1, 33))
    eprompt.set_defaults(func=cmd_eval_prompt)
    perf = eval_sub.add_parser(
        "performance", help="load two configured endpoints and hold the candidate to I7"
    )
    perf.add_argument("candidate", help="an endpoint in invoke.endpoints")
    perf.add_argument("baseline", help="an endpoint in invoke.endpoints")
    perf.add_argument("--prompts", required=True, help="JSONL of {id, prompt}")
    perf.add_argument("--runs", type=int, default=3, help="repeat runs a side, 3 or more")
    perf.add_argument("--concurrency", type=int, default=4)
    perf.add_argument("--tolerance", type=float, default=0.05)
    perf.set_defaults(func=cmd_eval_performance)

    # judges
    judges = sub.add_parser("judges", help="calibrated LLM judges (docs/judges.md)")
    judges_sub = judges.add_subparsers(dest="subcommand", required=True)
    jcal = judges_sub.add_parser(
        "calibrate", help="measure a judge against people's grades and record it"
    )
    jcal.add_argument("name")
    jcal.add_argument("labels", help="JSONL of {id, input, output, human[, human2]}")
    jcal.add_argument("--locale", required=True, choices=["en", "ja"])
    jcal.set_defaults(func=cmd_judges_calibrate)
    jstatus = judges_sub.add_parser("status", help="where a judge may gate, and why not")
    jstatus.add_argument("name")
    jstatus.set_defaults(func=cmd_judges_status)
    janchors = judges_sub.add_parser(
        "check-anchors", help="grade the anchors again; drift suspends the judge"
    )
    janchors.add_argument("name")
    janchors.add_argument("anchors", help="JSONL of {id, input, output, score}")
    janchors.add_argument("--locale", required=True, choices=["en", "ja"])
    janchors.set_defaults(func=cmd_judges_anchors)

    # online
    online = sub.add_parser("online", help="online evaluation of live calls (docs/online.md)")
    online_sub = online.add_subparsers(dest="subcommand", required=True)
    oscore = online_sub.add_parser("score", help="grade sampled live calls now")
    oscore.add_argument("--limit", type=int, default=50)
    oscore.set_defaults(func=cmd_online_score)
    odrift = online_sub.add_parser("drift", help="a route's last day against the six before")
    odrift.add_argument("route")
    odrift.set_defaults(func=cmd_online_drift)

    # gateway
    gateway = sub.add_parser("gateway", help="the LiteLLM gateway prompt routes call through")
    gateway_sub = gateway.add_subparsers(dest="subcommand", required=True)
    greconcile = gateway_sub.add_parser(
        "reconcile",
        help="make the gateway's deployments what the prompt routes need, auditing each repair",
    )
    greconcile.add_argument("--route", help="only this route's deployments")
    greconcile.add_argument(
        "--dry-run", action="store_true", help="report the repairs without making them"
    )
    greconcile.add_argument("--json", action="store_true")
    greconcile.set_defaults(func=cmd_gateway_reconcile)
    gcheck = gateway_sub.add_parser(
        "check", help="report keys that reach governed models; sync route tag budgets"
    )
    gcheck.add_argument("--json", action="store_true")
    gcheck.set_defaults(func=cmd_gateway_check)

    # release
    release = sub.add_parser("release", help="release control")
    release_sub = release.add_subparsers(dest="subcommand", required=True)
    adopt = release_sub.add_parser(
        "adopt",
        help="decide hallmarks for versions serving from before routes existed",
    )
    adopt.add_argument("--model", help="one model (default: every registered model)")
    adopt.add_argument(
        "--dry-run", action="store_true", help="decide and report; store and write nothing"
    )
    adopt.set_defaults(func=cmd_release_adopt)
    sweep = release_sub.add_parser(
        "sweep",
        help="re-check every valid hallmark's dependencies; stale ones move their routes",
    )
    sweep.add_argument(
        "--deep", action="store_true", help="also re-hash each model's file against its record"
    )
    sweep.add_argument(
        "--dry-run", action="store_true", help="report what would change; change nothing"
    )
    sweep.set_defaults(func=cmd_release_sweep)

    # signing keys
    keys = sub.add_parser("keys", help="the keys hallmarks are signed with")
    keys_sub = keys.add_subparsers(dest="subcommand", required=True)
    kshow = keys_sub.add_parser("show", help="the trusted public keys")
    kshow.set_defaults(func=cmd_keys_show)
    krotate = keys_sub.add_parser(
        "rotate", help="sign with a new key from now on; earlier hallmarks still verify"
    )
    krotate.set_defaults(func=cmd_keys_rotate)

    # meta
    status = sub.add_parser("status", help="platform status summary")
    status.set_defaults(func=cmd_status)

    serve = sub.add_parser("serve", help="run the API server")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.add_argument("--workers", type=int)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    config = sub.add_parser("config", help="print the effective configuration")
    config.set_defaults(func=cmd_config)

    aws = sub.add_parser("aws", help="AWS integration commands")
    aws_sub = aws.add_subparsers(dest="subcommand", required=True)
    aws_status = aws_sub.add_parser("status", help="check AWS configuration")
    aws_status.set_defaults(func=cmd_aws_status)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.env:
        import os

        os.environ["ASSAY_ENV"] = args.env
        reload_settings()

    configure_from_settings(force=True)

    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        from assay.core.exceptions import AssayError

        if isinstance(exc, AssayError):
            print(f"\nERROR [{exc.code}] {exc.message}", file=sys.stderr)
            if exc.details:
                from assay.core.utils import jsonable

                print(json.dumps(jsonable(exc.details), indent=2)[:4000], file=sys.stderr)
            return 1
        logger.error("cli.unhandled", exc_info=exc)
        print(f"\nERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
