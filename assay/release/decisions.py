"""The decision service: every hallmark is decided here (docs/hallmarks.md).

1. Resolve the policy for the scope: in Phase 2, the gate's policy.
2. Collect the evidence the request names. A kind the policy requires and the
   request did not name refuses with ``evidence_missing`` (422).
3. Confirm the artifact and every evidence record still match their digests.
4. Run the checks for the artifact's kind and the stage.
5. If the policy needs a person for the stage, store the hallmark as
   ``pending``. Approval re-runs steps 1 to 4, and the approver may not be
   the artifact's author (I5).
6. Otherwise sign the hallmark and store it as valid with its audit event,
   in one transaction.

Every request leaves a row: a refused request is stored with the checks that
failed, so a refusal can be explained as well as a grant.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from assay.core.audit import AuditLog, get_audit_log
from assay.core.config import Settings, get_settings
from assay.core.digest import short
from assay.core.exceptions import (
    ApproverIsAuthorError,
    ApproverUnidentifiedError,
    ArtifactConflictError,
    ArtifactNotFoundError,
    AssayError,
    EvidenceMissingError,
    HallmarkRefusedError,
    HallmarkStateError,
    PromptRenderError,
)
from assay.core.logging import get_logger
from assay.core.utils import utcnow
from assay.policy.active import ActivePolicy
from assay.registry.artifacts import Artifact, ArtifactKind, ArtifactRepository
from assay.release.dependencies import policy_for_scope
from assay.release.hallmarks import (
    ArtifactRef,
    Check,
    EvidenceRef,
    Hallmark,
    HallmarkDraft,
    HallmarkStatus,
    HallmarkStore,
    Scope,
    Stage,
    Upstream,
    get_hallmark_store,
    new_hallmark_id,
)
from assay.release.routes import RouteStore, get_route_store

if TYPE_CHECKING:
    from assay.llmops.prompts.spec import PromptSpec
    from assay.registry.base import ModelRegistry
    from assay.schemas.evaluation import GateCheck, ModelComparison
    from assay.schemas.model import ModelVersion

logger = get_logger(__name__)

HUMAN_NEEDED = "the policy needs a person to approve a production release"
# How many render failures a check spells out before it summarises.
_SHOWN_FAILURES = 5


class HallmarkRequest(BaseModel):
    """What a hallmark is asked for: one exact artifact version, a route and a stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["model", "prompt"]
    name: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    stage: Stage = "production"
    # Default: a model's endpoint, or a prompt's target route.
    route: str | None = Field(default=None, min_length=1, max_length=256)
    # Prompts: the golden set the decision is made on, by name (its newest version).
    golden_set: str | None = Field(default=None, min_length=1, max_length=64)
    reason: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _golden_sets_are_prompt_evidence(self) -> HallmarkRequest:
        if self.kind == "model" and self.golden_set is not None:
            raise ValueError("a golden set is evidence for a prompt, not a model")
        return self


@dataclass(frozen=True)
class Facts:
    """What the caller knows that the registry does not keep.

    ``None`` means "read what the version recorded". A decision made later --
    an approval, a re-decision -- reads them from the checks it recorded.

    ``comparison`` is a holdout comparison the caller already ran (training,
    ``/approve``, retraining). It is used only if it compared this candidate
    with the incumbent the decision would compare it with, under the policy
    the decision resolves; otherwise the comparison is run again.
    """

    validation_passed: bool | None = None
    drift_score: float | None = None
    comparison: ModelComparison | None = None


@dataclass(frozen=True)
class Decision:
    """What deciding a request found. Nothing is stored yet."""

    draft: HallmarkDraft
    needs_human: bool
    # Who made the artifact: separation of duties keeps them from approving it.
    author: str | None
    max_age_days: int | None

    @property
    def failed(self) -> list[Check]:
        return self.draft.failed_checks

    @property
    def missing_evidence(self) -> list[Check]:
        return [c for c in self.failed if c.code == "evidence_missing"]

    def refusal(self) -> str:
        return "failed checks: " + ", ".join(c.name for c in self.failed)

    def expires_at(self) -> str | None:
        if self.max_age_days is None:
            return None
        expiry = utcnow() + timedelta(days=self.max_age_days)
        return expiry.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@dataclass(frozen=True)
class Redecision:
    """What deciding a valid hallmark again, under the policy in force, found."""

    outcome: Literal["holds", "reissued", "pending", "stale"]
    detail: str
    # The re-issued hallmark, or the pending one waiting for a person.
    successor: str | None = None


def _failure_details(decision: Decision) -> list[dict[str, Any]]:
    return [c.model_dump(mode="json") for c in decision.failed]


def request_of(record: Hallmark) -> HallmarkRequest:
    """The request a stored hallmark answers, to decide it again."""
    golden = next((e.name for e in record.evidence if e.kind == "golden_set"), None)
    return HallmarkRequest(
        kind=record.artifact.kind,  # type: ignore[arg-type]
        name=record.artifact.name,
        version=record.artifact.version,
        stage=record.scope.stage,
        route=record.scope.route,
        golden_set=golden,
        reason=record.reason,
    )


def facts_of(record: Hallmark) -> Facts:
    """The training facts a stored decision recorded in its checks."""
    observed = {c.name: c.observed for c in record.checks}
    validation = observed.get("data_validation")
    drift = observed.get("drift_score")
    return Facts(
        validation_passed=None if validation is None else validation == "passed",
        drift_score=float(drift) if isinstance(drift, int | float) else None,
    )


class DecisionService:
    """Decides hallmark requests, approvals, rejections, revocations and forcing."""

    def __init__(
        self,
        store: HallmarkStore | None = None,
        repository: ArtifactRepository | None = None,
        settings: Settings | None = None,
        registry: ModelRegistry | None = None,
        audit_log: AuditLog | None = None,
        routes: RouteStore | None = None,
    ) -> None:
        self._store = store
        self._repository = repository
        self._settings = settings
        self._registry = registry
        self._audit = audit_log
        self._routes = routes

    @property
    def store(self) -> HallmarkStore:
        return self._store or get_hallmark_store()

    @property
    def repository(self) -> ArtifactRepository:
        return self._repository or ArtifactRepository()

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    @property
    def registry(self) -> ModelRegistry:
        if self._registry is not None:
            return self._registry
        from assay.registry.factory import get_registry

        return get_registry()

    @property
    def audit_log(self) -> AuditLog:
        return self._audit or get_audit_log()

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    # -- deciding ------------------------------------------------------------ #
    def decide(
        self,
        request: HallmarkRequest,
        *,
        requested_by: str,
        hallmark_id: str | None = None,
        facts: Facts | None = None,
    ) -> Decision:
        """Steps 1 to 4: resolve, collect, confirm and check. Stores nothing."""
        facts = facts or Facts()
        record = self._artifact(request)
        upstream: Upstream | None = None
        evidence: list[EvidenceRef] = []
        if request.kind == ArtifactKind.MODEL.value:
            from assay.registry.context import endpoint_for

            version = self.registry.get(request.name, request.version)
            endpoint = endpoint_for(request.name, self.settings)
            scope = Scope(route=request.route or endpoint, stage=request.stage)
            active = policy_for_scope(scope, self.settings, self.repository)
            checks = [_route_check(endpoint, scope.route, "the model's endpoint")]
            checks += self._model_checks(version, scope, active, facts)
            author = record.author or version.created_by
        else:
            from assay.llmops.prompts.spec import parse_prompt

            spec = parse_prompt(record.content)
            scope = Scope(route=request.route or spec.target_route, stage=request.stage)
            active = policy_for_scope(scope, self.settings, self.repository)
            golden = self._golden_set(request.golden_set)
            if golden is not None:
                evidence.append(
                    EvidenceRef(
                        kind=golden.kind.value,
                        name=golden.name,
                        version=golden.version,
                        digest=golden.digest,
                    )
                )
            checks, upstream = self._prompt_checks(
                spec, scope, active, request, golden, record
            )
            author = record.author
        draft = HallmarkDraft(
            id=hallmark_id or new_hallmark_id(),
            artifact=ArtifactRef(
                kind=record.kind.value,
                name=record.name,
                version=record.version,
                digest=record.digest,
            ),
            scope=scope,
            policy=active.reference,
            evidence=tuple(evidence),
            upstream=upstream,
            checks=tuple(checks),
            requested_by=requested_by,
            reason=request.reason,
        )
        config = active.config
        return Decision(
            draft=draft,
            needs_human=(
                scope.stage == "production"
                and config.enabled
                and config.require_manual_approval
            ),
            author=author if author not in (None, "", "system") else None,
            max_age_days=active.policy.release.max_age_days,
        )

    def _artifact(self, request: HallmarkRequest) -> Artifact:
        record = self.repository.find(request.kind, request.name, request.version)
        key = f"{request.kind}/{request.name}/{request.version}"
        if record is None:
            hint = (
                "; models registered before artifact records existed are added by "
                "`assay artifacts backfill`"
                if request.kind == ArtifactKind.MODEL.value
                else ""
            )
            raise ArtifactNotFoundError(
                f"there is no record of {key}{hint}",
                kind=request.kind,
                name=request.name,
                version=request.version,
            )
        if not record.verify():
            raise ArtifactConflictError(
                f"the record of {key} no longer matches its digest; nothing is decided on it",
                digest=record.digest,
            )
        return record

    def _golden_set(self, name: str | None) -> Artifact | None:
        if name is None:
            return None
        return self.repository.latest(ArtifactKind.GOLDEN_SET, name)

    # -- model checks ---------------------------------------------------------- #
    def _model_checks(
        self, version: ModelVersion, scope: Scope, active: ActivePolicy, facts: Facts
    ) -> list[Check]:
        """The Phase 1 gate, check by check; production adds the holdout comparison."""
        from assay.training.approval import evaluate_approval
        from assay.training.holdout import compare_on_shared_holdout

        validation = facts.validation_passed
        recorded = version.tags.get("validation")
        if validation is None and recorded in ("passed", "failed"):
            validation = recorded == "passed"
        approval = evaluate_approval(
            version.metrics,
            version.name,
            version.version,
            validation_passed=True if validation is None else validation,
            drift_score=facts.drift_score,
            settings=self.settings,
            policy=active,
        )
        checks = [
            _from_gate(c, validation_unknown=validation is None) for c in approval.checks
        ]
        if not active.config.enabled:
            # Recorded, so the signed body says the gate was off and by what.
            checks.append(
                Check(name="gate", passed=False, blocking=False, detail=approval.reason)
            )
            return checks
        if scope.stage == "production":
            incumbent = self.incumbent(version.name, scope.route)
            comparison = facts.comparison
            if not _compares(comparison, version, incumbent, active):
                comparison = compare_on_shared_holdout(
                    version, incumbent, self.settings, policy=active
                )
            assert comparison is not None
            checks.append(self._comparison_check(comparison, version, incumbent))
        return checks

    def incumbent(self, model_name: str, route: str) -> ModelVersion | None:
        """The version a candidate must beat: what the route serves now, else
        the registry's Production version (nothing deployed yet)."""
        current = self.routes.find(route)
        if current is not None and current.current:
            record = self.store.find(current.current)
            if (
                record is not None
                and record.artifact.kind == ArtifactKind.MODEL.value
                and record.artifact.name == model_name
            ):
                return self.registry.get(model_name, record.artifact.version)
        return self.registry.get_production(model_name)

    def _comparison_check(
        self,
        comparison: ModelComparison,
        candidate: ModelVersion,
        incumbent: ModelVersion | None,
    ) -> Check:
        if incumbent is None:
            against = "no incumbent"
        elif incumbent.version == candidate.version:
            against = "the candidate is the incumbent"
        else:
            record = self.repository.find(
                ArtifactKind.MODEL, incumbent.name, incumbent.version
            )
            digest = f" ({short(record.digest)})" if record is not None else ""
            against = f"incumbent {incumbent.name} v{incumbent.version}{digest}"
        return Check(
            name="holdout_comparison",
            passed=comparison.candidate_is_better,
            observed={
                "metric": comparison.metric,
                "candidate": comparison.candidate_score,
                "incumbent": comparison.baseline_score,
                "improvement": comparison.improvement,
                "basis": getattr(comparison, "basis", None),
            },
            threshold=comparison.min_improvement,
            detail=f"{against}: {comparison.reason}",
        )

    # -- prompt checks --------------------------------------------------------- #
    def _prompt_checks(
        self,
        spec: PromptSpec,
        scope: Scope,
        active: ActivePolicy,
        request: HallmarkRequest,
        golden: Artifact | None,
        artifact: Artifact,
        reissue_of: Hallmark | None = None,
    ) -> tuple[list[Check], Upstream | None]:
        """Structural checks, then measured quality where the policy asks for it.
        ``reissue_of`` is the hallmark being re-decided, held to its own evidence."""
        checks = [_route_check(spec.target_route, scope.route, "the prompt's target route")]
        rules = active.policy.prompts
        if golden is not None:
            checks.append(self._renders(spec, golden))
        elif request.golden_set is not None:
            checks.append(
                Check(
                    name="golden_set",
                    passed=False,
                    code="evidence_missing",
                    detail=f"no golden set named {request.golden_set!r} is registered",
                )
            )
        elif rules.require_golden_set:
            checks.append(
                Check(
                    name="golden_set",
                    passed=False,
                    code="evidence_missing",
                    detail="the policy requires a golden set; name one in the request",
                )
            )
        if rules.require_output_schema:
            declared = spec.output_schema is not None
            checks.append(
                Check(
                    name="output_schema",
                    passed=declared,
                    detail="" if declared else "the policy requires an output schema",
                )
            )
        upstream, check = self._upstream(scope.route)
        checks.append(check)
        # Quality is asked of production only: staging is where it is tried.
        if rules.evaluation is not None and scope.stage == "production":
            from assay.golden.prompt_eval import CHECK, quality_check

            recorded = None
            if reissue_of is not None:
                recorded = next(
                    (c for c in reissue_of.checks if c.name == CHECK),
                    Check(name=CHECK, passed=False),
                )
            checks.append(
                quality_check(
                    artifact,
                    scope.route,
                    golden,
                    rules.evaluation,
                    self.settings.invoke.endpoint_for(scope.route),
                    repository=self.repository,
                    recorded=recorded,
                )
            )
        return checks, upstream

    def _renders(self, spec: PromptSpec, golden: Artifact) -> Check:
        """Every eval item renders in the sandbox, with its ``input`` as the variables."""
        from assay.golden.sets import read_split
        from assay.llmops.prompts.spec import render

        try:
            items = read_split(golden, "eval")
        except AssayError as exc:
            return Check(
                name="golden_set_renders",
                passed=False,
                detail=f"the eval split of {golden.key} cannot be used: {exc.message}",
            )
        failures = []
        for index, item in enumerate(items):
            try:
                render(spec, item.get("input"))
            except PromptRenderError as exc:
                failures.append(f"item {item.get('id', index)}: {exc.message}")
        detail = "; ".join(failures[:_SHOWN_FAILURES])
        if len(failures) > _SHOWN_FAILURES:
            detail += f"; and {len(failures) - _SHOWN_FAILURES} more"
        return Check(
            name="golden_set_renders",
            passed=bool(items) and not failures,
            observed=len(items) - len(failures),
            threshold=len(items),
            detail=detail,
        )

    def _upstream(self, route: str) -> tuple[Upstream | None, Check]:
        resolved = self.settings.invoke.endpoint_for(route)
        if resolved is None:
            return None, Check(
                name="upstream",
                passed=False,
                detail=(
                    f"no endpoint is configured for route {route!r} "
                    "(invoke.endpoints with invoke.routes or invoke.default_endpoint)"
                ),
            )
        name, endpoint = resolved
        return Upstream(endpoint=name, model=endpoint.model), Check(
            name="upstream", passed=True, observed=f"{name}: {endpoint.model}"
        )

    # -- outcomes -------------------------------------------------------------- #
    def request(
        self, request: HallmarkRequest, *, actor: str, facts: Facts | None = None
    ) -> Hallmark:
        """Decide a request: valid, pending, or refused (stored, then raised)."""
        decision = self.decide(request, requested_by=actor, facts=facts)
        draft = decision.draft
        if decision.failed:
            refused = self.store.record_request(
                draft, HallmarkStatus.REFUSED, decision.refusal()
            )
            error = EvidenceMissingError if decision.missing_evidence else HallmarkRefusedError
            raise error(
                f"no hallmark for {draft.artifact.key} on {draft.scope.route} "
                f"({draft.scope.stage}): {decision.refusal()}",
                hallmark=refused.id,
                failed_checks=_failure_details(decision),
            )
        if decision.needs_human:
            return self.store.record_request(draft, HallmarkStatus.PENDING, HUMAN_NEEDED)
        return self.store.issue(draft, expires_at=decision.expires_at())

    def approve(
        self,
        hallmark_id: str,
        *,
        approver: str,
        identified: bool,
        comment: str | None = None,
        facts: Facts | None = None,
    ) -> Hallmark:
        """A person's approval of a pending hallmark, after re-running its checks."""
        pending = self.store.get(hallmark_id)
        if pending.status is not HallmarkStatus.PENDING:
            raise HallmarkStateError(
                f"hallmark {hallmark_id} is {pending.status.value}; only a pending hallmark "
                "is approved",
                hallmark=hallmark_id,
                status=pending.status.value,
            )
        if not identified:
            self._denied(pending, approver, "approver_unidentified")
            raise ApproverUnidentifiedError(
                "a policy that needs a person needs API keys: with authentication off, "
                "nobody can be told apart from the author",
                hallmark=hallmark_id,
            )
        recorded = facts_of(pending)
        decision = self.decide(
            request_of(pending),
            requested_by=pending.requested_by or "unknown",
            hallmark_id=pending.id,
            facts=Facts(
                validation_passed=recorded.validation_passed,
                drift_score=recorded.drift_score,
                comparison=facts.comparison if facts is not None else None,
            ),
        )
        if decision.author is not None and decision.author == approver:
            self._denied(pending, approver, "approver_is_author")
            raise ApproverIsAuthorError(
                f"{approver} made {pending.artifact.key}; separation of duties needs "
                "another approver",
                hallmark=hallmark_id,
                author=decision.author,
            )
        if decision.failed:
            self.store.move(
                hallmark_id,
                HallmarkStatus.REFUSED,
                actor=approver,
                reason=f"approval re-ran the checks: {decision.refusal()}",
            )
            raise HallmarkRefusedError(
                f"cannot approve {pending.artifact.key}: {decision.refusal()}",
                hallmark=hallmark_id,
                failed_checks=_failure_details(decision),
            )
        return self.store.issue(
            decision.draft,
            approved_by=approver,
            actor=approver,
            expires_at=decision.expires_at(),
            comment=comment,
        )

    def reject(self, hallmark_id: str, *, actor: str, comment: str) -> Hallmark:
        """A person's refusal of a pending hallmark."""
        return self.store.move(
            hallmark_id, HallmarkStatus.REFUSED, actor=actor, reason=f"rejected: {comment}"
        )

    def revoke(self, hallmark_id: str, *, actor: str, reason: str) -> Hallmark:
        """Withdraw a valid hallmark. The routes it serves react at once, as the
        ``on_stale`` setting of the policy in force says."""
        from assay.release.staleness import StalenessEngine

        revoked = self.store.move(
            hallmark_id, HallmarkStatus.REVOKED, actor=actor, reason=reason
        )
        reactions = StalenessEngine(
            settings=self._settings,
            store=self.store,
            routes=self.routes,
            repository=self.repository,
            service=self,
        ).react(revoked, actor="system", reason=f"revoked by {actor}: {reason}")
        if reactions:
            logger.warning(
                "hallmark.revoked_routes_reacted",
                extra={"hallmark": hallmark_id, "reactions": [r.__dict__ for r in reactions]},
            )
        return revoked

    # -- deciding again ------------------------------------------------------- #
    def redecide(self, record: Hallmark, *, actor: str, dry_run: bool = False) -> Redecision:
        """Decide a valid hallmark again under the policy now in force.

        From what it recorded, nothing re-measured: a model's thresholds against
        the metrics, validation and drift its version recorded, and its holdout
        comparison from the observation it recorded -- the incumbent it was
        compared with then, the margin the policy asks for now. A prompt's
        structural checks are run again. So loosening a policy never promotes
        anything, and tightening it stops whatever no longer clears the bar.

        - ``reissued``: every check passes and the policy needs no person the
          hallmark lacked. A successor is signed under the policy, the old
          hallmark is superseded and its routes move to the successor, in one
          transaction.
        - ``pending``: the checks pass but the policy now needs a person; a
          pending successor waits for one. The caller marks the old one stale.
        - ``stale``: a check fails, or the policy asks what it never recorded.
        """
        active = policy_for_scope(record.scope, self.settings, self.repository)
        if active.reference.digest == record.policy.digest:
            return Redecision("holds", "it was decided under the policy in force")
        under = _policy_label(active)
        if record.artifact.kind == ArtifactKind.MODEL.value:
            checks = self._recheck_model(record, active)
        else:
            checks = self._recheck_prompt(record, active)
        draft = HallmarkDraft(
            id=new_hallmark_id(),
            artifact=record.artifact,
            scope=record.scope,
            policy=active.reference,
            evidence=tuple(record.evidence),
            upstream=record.upstream,
            checks=tuple(checks),
            requested_by=record.requested_by or "unknown",
            reason=f"re-decided under {under}; supersedes {record.id}",
        )
        if draft.failed_checks:
            failed = ", ".join(
                f"{c.name} ({c.detail})" if c.detail else c.name for c in draft.failed_checks
            )
            return Redecision("stale", f"it does not clear {under}: failed checks: {failed}")
        expires_at = _expiry(record.issued_at, active.policy.release.max_age_days)
        if expires_at is not None and expires_at <= utcnow():
            return Redecision(
                "stale",
                f"under {under} it lapses {active.policy.release.max_age_days} days after it "
                f"was issued, at {_iso(expires_at)}",
            )
        config = active.config
        needs_human = (
            record.scope.stage == "production"
            and config.enabled
            and config.require_manual_approval
            and not record.approved_by
        )
        if needs_human:
            if dry_run:
                return Redecision("pending", f"{under} needs a person to approve it")
            pending = self.store.record_request(
                draft, HallmarkStatus.PENDING, f"{HUMAN_NEEDED}; it would succeed {record.id}"
            )
            return Redecision(
                "pending",
                f"{under} needs a person to approve it: pending successor {pending.id}",
                pending.id,
            )
        if dry_run:
            return Redecision("reissued", f"it clears {under}")
        reason = f"re-issued under {under} as {draft.id}"
        self._prepare_successor(record, draft, actor)
        with self.store.db.transaction() as tx:
            successor = self.store.issue(
                draft,
                approved_by=record.approved_by,
                expires_at=_iso(expires_at),
                actor=actor,
                conn=tx,
            )
            self.store.move(
                record.id,
                HallmarkStatus.SUPERSEDED,
                actor=actor,
                reason=reason,
                superseded_by=successor.id,
                conn=tx,
            )
            self.routes.supersede(record.id, successor.id, actor=actor, reason=reason, conn=tx)
        return Redecision("reissued", reason, successor.id)

    def _prepare_successor(self, record: Hallmark, draft: HallmarkDraft, actor: str) -> None:
        """Under the litellm adapter, the successor's deployment on each prompt
        route the hallmark serves is written before the successor takes its
        place there (docs/gateway.md, Order)."""
        from assay.gateway.deployments import get_gateway_deployments

        service = get_gateway_deployments()
        if not service.active:
            return
        for route in self.routes.naming(record.id):
            if route.kind != "prompt":
                continue
            weight = route.traffic.get(record.id, 0.0)
            if weight > 0 or record.id in route.shadow:
                service.prepare(
                    route.name, {draft.id: weight}, actor=actor, records={draft.id: draft}
                )

    def _recheck_model(self, record: Hallmark, active: ActivePolicy) -> list[Check]:
        from assay.registry.context import endpoint_for
        from assay.training.approval import evaluate_approval

        version = self.registry.get(record.artifact.name, record.artifact.version)
        recorded = facts_of(record)
        approval = evaluate_approval(
            version.metrics,
            version.name,
            version.version,
            validation_passed=(
                True if recorded.validation_passed is None else recorded.validation_passed
            ),
            drift_score=recorded.drift_score,
            settings=self.settings,
            policy=active,
        )
        checks = [
            _route_check(
                endpoint_for(version.name, self.settings),
                record.scope.route,
                "the model's endpoint",
            )
        ]
        checks += [
            _from_gate(c, validation_unknown=recorded.validation_passed is None)
            for c in approval.checks
        ]
        if not active.config.enabled:
            checks.append(
                Check(name="gate", passed=False, blocking=False, detail=approval.reason)
            )
        elif record.scope.stage == "production":
            checks.append(self._recorded_comparison(record, version, active))
        return checks

    def _recorded_comparison(
        self, record: Hallmark, version: ModelVersion, active: ActivePolicy
    ) -> Check:
        """The holdout comparison a hallmark recorded, held to the policy's margin."""
        from assay.training.approval import compare_to_production

        config = active.config
        recorded = next((c for c in record.checks if c.name == "holdout_comparison"), None)
        observed = recorded.observed if recorded is not None else None
        if not isinstance(observed, dict):
            return Check(
                name="holdout_comparison",
                passed=False,
                detail="it recorded no comparison with an incumbent (the gate was off when it "
                "was issued); request a new hallmark",
            )
        if observed.get("basis") == "no_incumbent":
            # Nothing to beat then; the candidate still needs the metric.
            comparison = compare_to_production(
                version.metrics,
                None,
                candidate_version=version.version,
                settings=self.settings,
                policy=active,
            )
            return Check(
                name="holdout_comparison",
                passed=comparison.candidate_is_better,
                observed={**observed, "metric": comparison.metric},
                threshold=comparison.min_improvement,
                detail=f"no incumbent when it was issued: {comparison.reason}",
            )
        if observed.get("metric") != config.comparison_metric:
            return Check(
                name="holdout_comparison",
                passed=False,
                observed=observed,
                detail=(
                    f"it was compared on {observed.get('metric')!r}; the policy now compares on "
                    f"{config.comparison_metric!r}, which it has no comparison for"
                ),
            )
        improvement = observed.get("improvement")
        passed = isinstance(improvement, int | float) and improvement >= config.min_improvement
        shown = f"{improvement:+.4f}" if isinstance(improvement, int | float) else "unknown"
        return Check(
            name="holdout_comparison",
            passed=passed,
            observed=observed,
            threshold=config.min_improvement,
            detail=(
                f"as recorded: {observed.get('metric')} improved by {shown} on the incumbent it "
                f"was compared with; the policy asks for {config.min_improvement:.4f}"
            ),
        )

    def _recheck_prompt(self, record: Hallmark, active: ActivePolicy) -> list[Check]:
        from assay.llmops.prompts.spec import parse_prompt

        artifact = self.repository.find(
            record.artifact.kind, record.artifact.name, record.artifact.version
        )
        if artifact is None:
            return [Check(name="artifact", passed=False, detail="its record is missing")]
        request = request_of(record)
        checks, _ = self._prompt_checks(
            parse_prompt(artifact.content),
            record.scope,
            active,
            request,
            self._golden_set(request.golden_set),
            artifact,
            record,
        )
        return checks

    def force(self, request: HallmarkRequest, *, actor: str, reason: str) -> Hallmark:
        """An operator's override, from the CLI only: the checks run and are
        recorded as they came out, and the hallmark says it was forced."""
        if not reason.strip():
            raise ValueError("a forced hallmark needs a reason")
        decision = self.decide(
            request.model_copy(update={"reason": reason}), requested_by=actor
        )
        logger.warning(
            "hallmark.forced",
            extra={
                "artifact": decision.draft.artifact.key,
                "route": decision.draft.scope.route,
                "failed_checks": [c.name for c in decision.failed],
            },
        )
        return self.store.issue(
            decision.draft, decision="forced", actor=actor, expires_at=decision.expires_at()
        )

    def _denied(self, record: Hallmark, actor: str, code: str) -> None:
        self.audit_log.record(
            "hallmark.approve",
            "hallmark",
            record.id,
            outcome="denied",
            actor=actor,
            detail={**record.summary(), "code": code},
            hallmark_id=record.id,
        )


def _compares(
    comparison: ModelComparison | None,
    candidate: ModelVersion,
    incumbent: ModelVersion | None,
    active: ActivePolicy,
) -> bool:
    """Whether ``comparison`` is the one this decision would run."""
    if comparison is None or comparison.policy is None:
        return False
    against = (
        incumbent.version
        if incumbent is not None and incumbent.version != candidate.version
        else None
    )
    return (
        comparison.candidate_version == candidate.version
        and comparison.baseline_version == against
        and comparison.policy.digest == active.reference.digest
    )


def _policy_label(active: ActivePolicy) -> str:
    reference = active.reference
    if reference.source == "registered":
        return f"policy {reference.name} v{reference.version} ({short(reference.digest)})"
    return f"the profile's policy ({short(reference.digest)})"


def _expiry(issued_at: str | None, max_age_days: int | None) -> datetime | None:
    """When a hallmark issued at ``issued_at`` lapses under ``max_age_days``:
    re-issuing it does not make its evidence any younger."""
    if max_age_days is None or not issued_at:
        return None
    issued = datetime.fromisoformat(issued_at.replace("Z", "+00:00"))
    return issued + timedelta(days=max_age_days)


def _iso(value: datetime | None) -> str | None:
    """A time in the store's ``...Z`` form."""
    if value is None:
        return None
    return value.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _route_check(expected: str, route: str, what: str) -> Check:
    matches = expected == route
    return Check(
        name="target_route",
        passed=matches,
        observed=route,
        threshold=expected,
        detail="" if matches else f"{what} is {expected!r}, not {route!r}",
    )


def _from_gate(check: GateCheck, validation_unknown: bool = False) -> Check:
    detail = check.message
    observed: Any = check.observed
    if check.name == "data_validation" and validation_unknown:
        observed = "not recorded"
        detail = (
            "the version does not record its validation result; it was registered "
            "after training, which validates first"
        )
    return Check(
        name=check.name,
        passed=check.passed,
        observed=observed,
        threshold=check.threshold,
        detail=detail,
        blocking=check.blocking,
    )


_SERVICE: DecisionService | None = None


def get_decision_service() -> DecisionService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = DecisionService()
    return _SERVICE
