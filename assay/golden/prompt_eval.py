"""Measured evidence for a prompt's hallmark (Phase 4, docs/evaluation.md).

``evaluate_prompt`` sends every item of a golden set's eval split to the
route's endpoint twice, once rendered by the candidate version and once by the
version the route serves now, and stores both answers. The record is named by
the digest of its content, so an edited one is refused when it is read.

Nothing is decided here. The decision service scores the stored answers under
the policy's ``prompts.evaluation`` rule (:func:`quality_check`), so changing
the rule re-reads the evidence rather than calling a model again.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

from assay.core.config import InvokeEndpoint, Settings, get_settings
from assay.core.db import Database, dumps, get_database, loads
from assay.core.digest import digest_json, short
from assay.core.exceptions import (
    ArtifactNotFoundError,
    ConfigurationError,
    EvidenceMissingError,
)
from assay.core.utils import utcnow_iso
from assay.golden.paired import paired_bootstrap
from assay.golden.scorers import SCORERS
from assay.llmops.prompts.spec import PromptSpec, parse_prompt, render
from assay.policy.spec import EvaluationRules
from assay.registry.artifacts import Artifact, ArtifactKind, ArtifactRepository
from assay.release.hallmarks import Check, get_hallmark_store
from assay.release.routes import get_route_store

CHECK = "golden_quality"
_DOMAIN = "prompt_evaluation"
# Shorter inputs ("ok", "hello") turn up in a template by chance.
_MIN_LEAK_CHARS = 20

INSERT_SQL = (
    "INSERT INTO prompt_evaluations (id, candidate, incumbent, golden_set, endpoint, model, "
    "content, requested_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT (id) DO NOTHING"
)
FIND_SQL = (
    "SELECT * FROM prompt_evaluations WHERE candidate = ? AND incumbent = ? "
    "AND golden_set = ? AND endpoint = ? AND model = ? ORDER BY created_at DESC LIMIT 1"
)
GET_SQL = "SELECT * FROM prompt_evaluations WHERE id = ?"


def serving_prompt(route: str, repository: ArtifactRepository) -> Artifact | None:
    """The prompt version ``route`` serves now: what a candidate has to beat."""
    current = get_route_store().find(route)
    if current is None or not current.current:
        return None
    record = get_hallmark_store().find(current.current)
    if record is None or record.artifact.kind != ArtifactKind.PROMPT.value:
        return None
    return repository.find(ArtifactKind.PROMPT, record.artifact.name, record.artifact.version)


def evaluate_prompt(
    name: str,
    version: int,
    golden_set: str,
    *,
    actor: str,
    settings: Settings | None = None,
    db: Database | None = None,
    transport: httpx.BaseTransport | None = None,
    concurrency: int = 4,
    checkpoint: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Answer the eval split with the candidate and the route's version.

    A call that fails ends the run with nothing stored: scoring it as a wrong
    answer would blame a version for its endpoint's outage.
    """
    from assay.gateway.contract import Call
    from assay.gateway.direct import DirectGateway
    from assay.golden.sets import read_split

    settings, db = settings or get_settings(), db or get_database()
    repository = ArtifactRepository(db)
    candidate = repository.get(ArtifactKind.PROMPT, name, version)
    spec = parse_prompt(candidate.content)
    incumbent = serving_prompt(spec.target_route, repository)
    if incumbent is None or incumbent.digest == candidate.digest:
        raise ConfigurationError(
            f"route {spec.target_route!r} serves "
            + ("nothing" if incumbent is None else "this version already")
            + ": there is nothing to compare it with, and its decision needs no evaluation"
        )
    golden = repository.latest(ArtifactKind.GOLDEN_SET, golden_set)
    if golden is None:
        raise ArtifactNotFoundError(f"no golden set named {golden_set!r} is registered")
    resolved = settings.invoke.endpoint_for(spec.target_route)
    if resolved is None:
        raise ConfigurationError(f"no endpoint is configured for {spec.target_route!r}")
    endpoint_name, endpoint = resolved
    items = read_split(golden, "eval")

    gateway = DirectGateway(transport=transport)

    def answer(side: PromptSpec, item: dict[str, Any]) -> str:
        return gateway.complete(
            Call(
                endpoint_name=endpoint_name,
                endpoint=endpoint,
                rendered=render(side, item.get("input")),
                parameters=side.parameters,
            )
        ).text

    serving = parse_prompt(incumbent.content)
    rows = []
    try:
        with ThreadPoolExecutor(max(1, concurrency)) as pool:
            # In batches, both sides of an item together: a cancellation is
            # honoured between them, and a slow spell falls on both sides.
            for start in range(0, len(items), concurrency):
                checkpoint()
                batch = items[start : start + concurrency]
                ours = [pool.submit(answer, spec, item) for item in batch]
                theirs = [pool.submit(answer, serving, item) for item in batch]
                rows += [
                    {
                        "id": str(item["id"]),
                        "expected": item.get("expected"),
                        "candidate": a.result(),
                        "incumbent": b.result(),
                    }
                    for item, a, b in zip(batch, ours, theirs, strict=True)
                ]
    finally:
        gateway.close()

    content = {
        "candidate": candidate.digest,
        "incumbent": incumbent.digest,
        "golden_set": golden.digest,
        "endpoint": endpoint_name,
        "model": endpoint.model,
        "items": rows,
    }
    evaluation_id = _identity(content)
    db.execute(
        INSERT_SQL,
        (
            evaluation_id,
            candidate.digest,
            incumbent.digest,
            golden.digest,
            endpoint_name,
            endpoint.model,
            dumps(content),
            actor,
            utcnow_iso(),
        ),
    )
    return {
        "id": evaluation_id,
        "candidate": candidate.key,
        "incumbent": incumbent.key,
        "golden_set": golden.key,
        "endpoint": endpoint_name,
        "model": endpoint.model,
        "items": len(rows),
    }


def _identity(content: dict[str, Any]) -> str:
    return "pe_" + digest_json(_DOMAIN, content).split(":", 1)[1][:32]


def _read(row: Any) -> dict[str, Any]:
    content = loads(row["content"], {})
    if _identity(content) != row["id"]:
        raise EvidenceMissingError(
            f"evaluation {row['id']} no longer matches its digest; run it again"
        )
    return content


def get_evaluation(evaluation_id: str, db: Database | None = None) -> dict[str, Any] | None:
    row = (db or get_database()).query_one(GET_SQL, (evaluation_id,))
    return None if row is None else _read(row)


def leaked_items(spec: PromptSpec, items: list[dict[str, Any]]) -> list[str]:
    """Ids of the items whose text the prompt itself contains, say as an
    example: answering those correctly proves nothing."""

    def normal(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.casefold()))

    template = normal(f"{spec.system or ''}\n{spec.template}")
    found = []
    for item in items:
        values = item.get("input")
        texts = [v for v in values.values() if isinstance(v, str)] if values else []
        if any(len(normal(t)) >= _MIN_LEAK_CHARS and normal(t) in template for t in texts):
            found.append(str(item["id"]))
    return found


# --------------------------------------------------------------------------- #
# What the decision asks
# --------------------------------------------------------------------------- #
def quality_check(
    candidate: Artifact,
    route: str,
    golden: Artifact | None,
    rules: EvaluationRules,
    endpoint: tuple[str, InvokeEndpoint] | None,
    *,
    repository: ArtifactRepository,
    recorded: Check | None = None,
) -> Check:
    """Whether the evidence shows what the policy asks of the candidate.

    ``recorded`` is the check of a hallmark being re-decided: it is held to
    the evidence it was issued on, since by now it may be what the route serves.
    """
    from assay.golden.sets import read_split

    def missing(detail: str) -> Check:
        return Check(name=CHECK, passed=False, code="evidence_missing", detail=detail)

    def nothing_to_beat(detail: str) -> Check:
        return Check(
            name=CHECK, passed=True, observed={"basis": "no_incumbent"}, detail=detail
        )

    db = repository.db
    if recorded is not None:
        seen = recorded.observed if isinstance(recorded.observed, dict) else {}
        if seen.get("basis") == "no_incumbent":
            return nothing_to_beat("nothing served the route when it was issued")
        row = db.query_one(GET_SQL, (seen.get("evaluation"),))
        if row is None:
            return missing("the evaluation it was issued on is gone; request a new hallmark")
    else:
        incumbent = serving_prompt(route, repository)
        if incumbent is None:
            return nothing_to_beat("nothing serves the route yet")
        if incumbent.digest == candidate.digest:
            return nothing_to_beat("the route serves this version already")
        if golden is None or endpoint is None:
            return missing("the policy asks for an evaluation on a golden set")
        name, configured = endpoint
        key = (candidate.digest, incumbent.digest, golden.digest, name, configured.model)
        row = db.query_one(FIND_SQL, key)
        if row is None:
            return missing(
                f"no evaluation of {candidate.key} against {incumbent.key}, which the route "
                f"serves, on {golden.key} with {name}: {configured.model}; run `assay eval "
                f"prompt {candidate.name} {candidate.version} --golden-set {golden.name}`"
            )
    try:
        content = _read(row)
    except EvidenceMissingError as exc:
        return missing(exc.message)
    if content["candidate"] != candidate.digest:
        return missing(f"evaluation {row['id']} is of another artifact")

    items = content["items"]
    observed: dict[str, Any] = {
        "evaluation": row["id"],
        "incumbent": short(content["incumbent"]),
        "scorer": rules.scorer,
        "items": len(items),
    }

    def failed(detail: str) -> Check:
        return Check(
            name=CHECK,
            passed=False,
            observed=observed,
            threshold=rules.model_dump(mode="json"),
            detail=detail,
        )

    if len(items) < rules.min_items:
        return failed(f"{len(items)} items were answered; the policy needs {rules.min_items}")
    if golden is not None:
        leaks = leaked_items(parse_prompt(candidate.content), read_split(golden, "eval"))
        if leaks:
            return failed(f"the prompt contains eval items: {', '.join(leaks[:5])}")
    scorer = SCORERS[rules.scorer]
    ours = [scorer(i["candidate"], i["expected"]) for i in items]
    theirs = [scorer(i["incumbent"], i["expected"]) for i in items]
    result = paired_bootstrap(
        ours, theirs, rule=rules.rule, min_effect=rules.min_effect, margin=rules.margin
    )
    observed |= {
        "candidate_mean": sum(ours) / len(ours),
        "incumbent_mean": sum(theirs) / len(theirs),
        **{k: v for k, v in result.as_dict().items() if k not in ("rule", "reason", "n")},
    }
    if result.outcome != "promote":
        return failed(f"{result.outcome}: {result.reason}")
    return Check(
        name=CHECK,
        passed=True,
        observed=observed,
        threshold=rules.model_dump(mode="json"),
        detail=result.reason,
    )
