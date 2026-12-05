"""Training-side registry helpers.

Thin orchestration over :mod:`assay.registry` and :mod:`assay.training.approval`:
the pipeline calls :func:`register_and_promote` and gets back a single decision
object describing what happened and why.
"""

from __future__ import annotations

from dataclasses import dataclass

from assay.core.config import Settings, get_settings
from assay.core.logging import get_logger
from assay.registry.base import ModelRegistry
from assay.registry.factory import get_registry
from assay.schemas.common import ModelStage
from assay.schemas.evaluation import ApprovalResult, ModelComparison
from assay.schemas.model import ModelVersion, TrainingRunResult
from assay.training.approval import approve_and_compare, promote_if_eligible
from assay.training.decisions import get_gate_decisions

logger = get_logger(__name__)


@dataclass
class PromotionOutcome:
    """What the gates decided about one trained model."""

    model_version: ModelVersion
    approval: ApprovalResult
    comparison: ModelComparison | None
    promoted: bool
    final_stage: ModelStage
    reason: str

    def render_text(self) -> str:
        lines = [
            self.approval.render_text(),
            "",
            f"Promotion: {'YES' if self.promoted else 'NO'} "
            f"-> stage {self.final_stage.value}",
            f"  reason: {self.reason}",
        ]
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

    before = registry.get(run.model_name, run.registered_version)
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

    if promoted or not approval.approved:
        reason = approval.reason
    elif effective_comparison and not effective_comparison.candidate_is_better:
        reason = effective_comparison.reason
    else:
        reason = "model already at the target stage"

    # The verdict as a record, not only as side effects on the version.
    beaten = effective_comparison is not None and not effective_comparison.candidate_is_better
    get_gate_decisions().record(
        model_name=run.model_name,
        model_version=run.registered_version,
        source="pipeline",
        decision="rejected" if beaten else approval.decision.value,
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
    )
