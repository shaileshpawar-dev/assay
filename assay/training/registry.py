"""Training-side registry helpers.

Thin orchestration over :mod:`assay.registry`, :mod:`assay.training.approval`
and the decision service: the pipeline calls :func:`register_and_promote` and
gets back a single decision object describing what happened and why.

A trained version moves up the stages only once it holds a valid hallmark for
the target stage (docs/hallmarks.md). The stages are the compatibility view;
the hallmark is what serving checks.
"""

from __future__ import annotations

from dataclasses import dataclass

from assay.core.config import Settings, get_settings
from assay.core.exceptions import AssayError
from assay.core.logging import get_logger
from assay.registry.base import ModelRegistry
from assay.registry.factory import get_registry
from assay.release.hallmarks import Hallmark, HallmarkStatus
from assay.schemas.common import ApprovalDecision, ModelStage
from assay.schemas.evaluation import ApprovalResult, ModelComparison
from assay.schemas.model import ModelVersion, TrainingRunResult
from assay.training.approval import approve_and_compare, promote_if_eligible
from assay.training.decisions import get_gate_decisions

logger = get_logger(__name__)

# Target stages a hallmark exists for.
_HALLMARK_STAGES = {ModelStage.STAGING: "staging", ModelStage.PRODUCTION: "production"}


@dataclass
class PromotionOutcome:
    """What the gates decided about one trained model."""

    model_version: ModelVersion
    approval: ApprovalResult
    comparison: ModelComparison | None
    promoted: bool
    final_stage: ModelStage
    reason: str
    hallmark: Hallmark | None = None

    def render_text(self) -> str:
        lines = [
            self.approval.render_text(),
            "",
            f"Promotion: {'YES' if self.promoted else 'NO'} "
            f"-> stage {self.final_stage.value}",
            f"  reason: {self.reason}",
        ]
        if self.hallmark is not None:
            lines.append(
                f"Hallmark: {self.hallmark.id} ({self.hallmark.status.value}, "
                f"{self.hallmark.scope.stage} on {self.hallmark.scope.route})"
            )
        if self.comparison:
            lines.insert(
                1,
                f"Comparison ({self.comparison.metric}): candidate "
                f"{self.comparison.candidate_score:.4f} vs baseline "
                f"{self.comparison.baseline_score:.4f} "
                f"({self.comparison.improvement:+.4f}) -> "
                f"{self.comparison.decision}",
            )
        return "\n".join(lines)


def register_and_promote(
    run: TrainingRunResult,
    registry: ModelRegistry | None = None,
    target_stage: ModelStage = ModelStage.PRODUCTION,
    drift_score: float | None = None,
    compare: bool = True,
    settings: Settings | None = None,
    actor: str = "system",
) -> PromotionOutcome:
    """Run both approval gates over a finished training run and act on them."""
    settings = settings or get_settings()
    registry = registry or get_registry()

    if run.registered_version is None:
        raise ValueError("training run was not registered; re-run with register_model=True")
    if run.evaluation is None:
        raise ValueError("training run has no evaluation result to gate on")

    approval, comparison = approve_and_compare(
        run.evaluation,
        run.model_name,
        run.registered_version,
        registry,
        validation_passed=run.validation_passed,
        drift_score=drift_score,
        settings=settings,
    )  # under the gate's active policy, which the decision record names
    effective_comparison = comparison if compare else None
    beaten = effective_comparison is not None and not effective_comparison.candidate_is_better

    before = registry.get(run.model_name, run.registered_version)
    hallmark: Hallmark | None = None
    withheld: str | None = None
    if (
        target_stage in _HALLMARK_STAGES
        and not beaten
        and (approval.approved or approval.decision == ApprovalDecision.PENDING_MANUAL)
    ):
        hallmark, withheld = _request_hallmark(
            run, target_stage, comparison, drift_score, settings, actor
        )

    if hallmark is not None and hallmark.status is HallmarkStatus.VALID:
        after = promote_if_eligible(
            run.model_name,
            run.registered_version,
            approval,
            effective_comparison,
            registry,
            target_stage=target_stage,
            actor=actor,
        )
    elif withheld is not None:
        # The gate's checks passed but no valid hallmark was issued: it waits
        # for a person, or the decision service refused it. The stage stays.
        waiting = hallmark is not None and hallmark.status is HallmarkStatus.PENDING
        registry.update_status(
            run.model_name, run.registered_version, "pending" if waiting else "rejected"
        )
        after = registry.get(run.model_name, run.registered_version)
    else:
        after = promote_if_eligible(
            run.model_name,
            run.registered_version,
            approval,
            effective_comparison,
            registry,
            target_stage=target_stage,
            actor=actor,
        )
    promoted = after.stage != before.stage

    if beaten:
        assert effective_comparison is not None
        reason = effective_comparison.reason
    elif not approval.approved and approval.decision != ApprovalDecision.PENDING_MANUAL:
        reason = approval.reason
    elif withheld is not None:
        reason = withheld
    elif promoted or not approval.approved:
        reason = approval.reason
    else:
        reason = "model already at the target stage"

    # The verdict as a record, not only as side effects on the version.
    refused = withheld is not None and hallmark is None
    get_gate_decisions().record(
        model_name=run.model_name,
        model_version=run.registered_version,
        source="pipeline",
        decision="rejected" if beaten or refused else approval.decision.value,
        reason=reason,
        approval=approval,
        comparison=comparison,
        target_stage=target_stage.value,
        final_stage=after.stage.value,
        actor=actor,
    )

    return PromotionOutcome(
        model_version=after,
        approval=approval,
        comparison=comparison,
        promoted=promoted,
        final_stage=after.stage,
        reason=reason,
        hallmark=hallmark,
    )


def _request_hallmark(
    run: TrainingRunResult,
    target_stage: ModelStage,
    comparison: ModelComparison,
    drift_score: float | None,
    settings: Settings,
    actor: str,
) -> tuple[Hallmark | None, str | None]:
    """Ask the decision service for the target stage's hallmark.

    Returns the hallmark (valid or pending) and, unless it is valid, why the
    version may not move: it waits for an approver, or it was refused -- the
    refused request is stored with every failed check.
    """
    from assay.release.decisions import HUMAN_NEEDED, DecisionService, Facts, HallmarkRequest

    assert run.registered_version is not None
    request = HallmarkRequest(
        kind="model",
        name=run.model_name,
        version=run.registered_version,
        stage=_HALLMARK_STAGES[target_stage],  # type: ignore[arg-type]
    )
    facts = Facts(
        validation_passed=run.validation_passed, drift_score=drift_score, comparison=comparison
    )
    try:
        # Under the caller's settings: a retraining run decides under the
        # model's own data contract, not the reference model's.
        service = DecisionService(settings=settings)
        hallmark = service.request(request, actor=actor, facts=facts)
    except AssayError as exc:
        logger.warning(
            "approval.hallmark_withheld",
            extra={
                "model": run.model_name,
                "version": run.registered_version,
                "stage": request.stage,
                "error": exc.message,
                "code": exc.code,
            },
        )
        return None, f"no hallmark: {exc.message}"
    if hallmark.status is HallmarkStatus.PENDING:
        return hallmark, f"hallmark {hallmark.id} waits for an approver: {HUMAN_NEEDED}"
    return hallmark, None
