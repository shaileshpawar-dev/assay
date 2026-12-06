"""What a hallmark's dependencies must still be (Phase 2, docs/hallmarks.md).

| Dependency | Holds while |
|---|---|
| the artifact | its record still hashes to its digest (and, checked deeply, a model's file still hashes to its recorded SHA-256) |
| the policy | the policy in force for the scope has the decision rules of the one the hallmark names |
| each golden set | the newest version of that name is the one the hallmark names |
| the upstream | the configured endpoint still names the model the hallmark names |
| its age | it has not passed its ``expires_at`` |

The artifact is bound to its exact version, so a new version under a served
name changes nothing. Evidence and policies are bound by name, so a
re-versioned golden set or a new policy version means the evidence is no
longer the current measure. A policy is compared by its decision rules: a
new version that changes only its ``gateway`` section -- budgets, guardrails,
SLOs, the ``max_tokens`` cap -- governs calls from the next one on, and stales
nothing (Phase 3, docs/gateway.md, Policy).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from assay.core.config import Settings, get_settings
from assay.core.digest import short
from assay.core.exceptions import ArtifactConflictError, ConfigurationError, PolicyError
from assay.core.signing import Keyring
from assay.policy.active import ActivePolicy, active_policy, decision_digest
from assay.policy.spec import parse_policy
from assay.registry.artifacts import ArtifactKind, ArtifactRepository
from assay.release.hallmarks import (
    ArtifactRef,
    DependencyCheck,
    EvidenceRef,
    Hallmark,
    Scope,
    Upstream,
    Verification,
    verify_hallmark,
)
from assay.schemas.evaluation import PolicyReference


def policy_for_scope(
    scope: Scope,
    settings: Settings | None = None,
    repository: ArtifactRepository | None = None,
) -> ActivePolicy:
    """The policy that decides for a route and stage.

    In Phase 2 every scope decides under the gate's policy: the newest
    ``default``, else the profile's. Policies per route come later.
    """
    return active_policy(settings, repository)


def check_dependencies(
    record: Hallmark,
    *,
    settings: Settings | None = None,
    repository: ArtifactRepository | None = None,
    deep: bool = False,
    now: datetime | None = None,
) -> list[DependencyCheck]:
    """Check every dependency of a hallmark, each with its own result.

    ``deep`` also re-hashes a model's file, which may be large and remote;
    the serving path does not need it, because the model cache checks the
    file before it loads one.
    """
    settings = settings or get_settings()
    repository = repository or ArtifactRepository()
    checks = [
        check_artifact(record.artifact, repository, deep=deep),
        check_policy(record.policy, record.scope, settings, repository),
    ]
    checks += [check_evidence(item, repository) for item in record.evidence]
    if record.upstream is not None:
        checks.append(check_upstream(record.upstream, settings, record.scope.route))
    if record.expires_at:
        checks.append(check_age(record.expires_at, now))
    return checks


def verify_fully(
    record: Hallmark,
    *,
    settings: Settings | None = None,
    repository: ArtifactRepository | None = None,
    keyring: Keyring | None = None,
    deep: bool = False,
    now: datetime | None = None,
) -> Verification:
    """Verify a hallmark's signature, its record and every dependency.

    An unsigned row (pending or refused) has no dependencies to check: it
    serves nothing whatever they are.
    """
    checks = (
        check_dependencies(
            record, settings=settings, repository=repository, deep=deep, now=now
        )
        if record.signed
        else []
    )
    return verify_hallmark(record, keyring=keyring, dependency_checks=checks)


def check_artifact(
    artifact: ArtifactRef, repository: ArtifactRepository, deep: bool = False
) -> DependencyCheck:
    def result(holds: bool, current: str | None, detail: str = "") -> DependencyCheck:
        return DependencyCheck(
            artifact.kind,
            artifact.name,
            artifact.version,
            artifact.digest,
            current,
            "exact",
            holds,
            detail,
        )

    try:
        record = repository.find(artifact.kind, artifact.name, artifact.version)
    except Exception as exc:  # an unknown kind reads as a missing record
        return result(False, None, f"its record cannot be read: {exc}")
    if record is None:
        return result(False, None, f"there is no record of {artifact.key}")
    if record.digest != artifact.digest:
        return result(
            False,
            record.digest,
            f"{artifact.key} is recorded with digest {short(record.digest)}",
        )
    if not record.verify():
        return result(
            False,
            record.digest,
            f"the record of {artifact.key} no longer matches its digest: it was edited",
        )
    if deep and artifact.kind == ArtifactKind.MODEL.value:
        detail = _model_file_problem(artifact, record.content)
        if detail:
            return result(False, record.digest, detail)
    return result(True, record.digest)


def _model_file_problem(artifact: ArtifactRef, content: dict[str, Any]) -> str:
    """Why a model's file no longer matches its record, or "" when it does."""
    from assay.registry.artifacts import _model_file_sha256
    from assay.registry.factory import get_registry

    try:
        version = get_registry().get(artifact.name, artifact.version)
        sha256 = _model_file_sha256(version, None)
    except Exception as exc:
        return f"its model file cannot be read: {exc}"
    if sha256 != content.get("artifact_sha256"):
        return "its model file no longer hashes to the recorded SHA-256: it was replaced"
    return ""


def check_policy(
    policy: PolicyReference,
    scope: Scope,
    settings: Settings,
    repository: ArtifactRepository,
) -> DependencyCheck:
    name = policy.name or "default"
    try:
        active = policy_for_scope(scope, settings, repository)
    except (ArtifactConflictError, ConfigurationError) as exc:
        return DependencyCheck(
            "policy",
            name,
            policy.version,
            policy.digest,
            None,
            "current",
            False,
            f"the policy in force cannot be read: {exc.message}",
        )
    current = active.reference
    holds = current.digest == policy.digest
    detail = ""
    if not holds:
        where = (
            f"{current.name} v{current.version}"
            if current.source == "registered"
            else "the policy derived from the profile"
        )
        if decided_under(policy, repository) == active.decision_digest:
            holds = True
            detail = (
                f"the policy in force is now {where}; only its gateway section differs, "
                "and that governs calls, not decisions"
            )
        else:
            detail = f"the policy in force is now {where} ({short(current.digest)})"
    return DependencyCheck(
        "policy", name, policy.version, policy.digest, current.digest, "current", holds, detail
    )


def decided_under(policy: PolicyReference, repository: ArtifactRepository) -> str | None:
    """The decision digest of the policy a hallmark names: the digest of its
    rules without the ``gateway`` section. None when its record is missing or
    no longer bears the digest the hallmark names -- then only the full digest
    can match.

    A policy derived from approval thresholds has no gateway section, so its
    digest is its decision digest; a registered one is read back from its
    record.
    """
    if policy.source != "registered":
        return policy.digest
    if policy.name is None or policy.version is None:
        return None
    try:
        record = repository.find(ArtifactKind.POLICY, policy.name, policy.version)
    except Exception:  # an unreadable record cannot vouch for anything
        return None
    if record is None or record.digest != policy.digest or not record.verify():
        return None
    try:
        return decision_digest(parse_policy(record.content))
    except PolicyError:
        return None


def check_evidence(item: EvidenceRef, repository: ArtifactRepository) -> DependencyCheck:
    def result(holds: bool, current: str | None, detail: str = "") -> DependencyCheck:
        return DependencyCheck(
            item.kind, item.name, item.version, item.digest, current, "current", holds, detail
        )

    try:
        latest = repository.latest(item.kind, item.name)
    except Exception as exc:
        return result(False, None, f"it cannot be read: {exc}")
    if latest is None:
        return result(False, None, f"{item.kind} {item.name} is no longer registered")
    if latest.digest != item.digest:
        return result(
            False,
            latest.digest,
            f"{item.kind} {item.name} is now version {latest.version} "
            f"({short(latest.digest)}); the hallmark was decided on version {item.version}",
        )
    if not latest.verify():
        return result(
            False,
            latest.digest,
            f"the record of {item.kind} {item.name} v{latest.version} no longer matches its "
            "digest: it was edited",
        )
    return result(True, latest.digest)


def check_upstream(upstream: Upstream, settings: Settings, route: str) -> DependencyCheck:
    """The route still calls the endpoint the hallmark names, and that endpoint
    still names the model the hallmark names."""
    resolved = settings.invoke.endpoint_for(route)
    configured = settings.invoke.endpoints.get(upstream.endpoint)
    model = configured.model if configured is not None else None
    if configured is None:
        detail = f"no endpoint {upstream.endpoint!r} is configured"
    elif resolved is None or resolved[0] != upstream.endpoint:
        now = repr(resolved[0]) if resolved is not None else "no endpoint"
        detail = f"route {route!r} now calls {now}; the hallmark covers {upstream.endpoint!r}"
    elif model != upstream.model:
        detail = (
            f"endpoint {upstream.endpoint!r} now serves {model!r}; the hallmark covers "
            f"{upstream.model!r}"
        )
    else:
        detail = ""
    return DependencyCheck(
        "upstream",
        upstream.endpoint,
        None,
        upstream.model,
        model,
        "current",
        not detail,
        detail,
    )


def check_age(expires_at: str, now: datetime | None = None) -> DependencyCheck:
    now = now or datetime.now(UTC)
    expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    holds = now < expiry
    return DependencyCheck(
        "age",
        "expires_at",
        None,
        expires_at,
        now.isoformat(),
        "current",
        holds,
        "" if holds else f"it expired at {expires_at}",
    )
