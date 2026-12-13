"""Approval gates.

A model does **not** reach production because training succeeded. It reaches
production because it cleared an explicit, configurable set of checks, each of
which is recorded on the resulting :class:`~assay.schemas.evaluation.ApprovalResult`
so the decision can be explained months later.

Two gates live here:

:func:`evaluate_approval`
    Absolute quality bar. F1, ROC-AUC, precision, recall, inference latency,
    clean data validation, and acceptable drift.

:func:`compare_to_production`
    Relative bar (champion vs challenger). A retrained model must beat the
    incumbent on the configured metric by at least ``min_improvement``. This is
    what stops a worse model from replacing a working one.

Both bars come from the gate's policy (:mod:`assay.policy`): the newest
registered version of the ``default`` policy, or -- until one is registered --
the policy derived from the profile's ``approval:`` block, so development,
staging and production hold models to different bars. Every result names the
policy it was decided under and the thresholds it applied.
"""

from __future__ import annotations

from assay.core.config import ApprovalConfig, Settings
from assay.core.logging import get_logger
from assay.policy.active import ActivePolicy, active_policy
from assay.registry.base import ModelRegistry
from assay.schemas.common import ApprovalDecision, ModelStage
from assay.schemas.evaluation import ApprovalResult, GateCheck, ModelComparison
from assay.schemas.model import EvaluationResult, Metrics, ModelVersion

logger = get_logger(__name__)


def _policy_for(
    config: ApprovalConfig | None, settings: Settings | None, policy: ActivePolicy | None
) -> ActivePolicy:
    """The policy to decide under: the one given, else explicit thresholds,
    else the gate's active policy."""
    if policy is not None:
        return policy
    if config is not None:
        return ActivePolicy.derived(config, source="explicit")
    return active_policy(settings)


def _check(
    name: str,
    observed: float | None,
    threshold: float,
    comparison: str = ">=",
    blocking: bool = True,
) -> GateCheck:
    if observed is None:
        return GateCheck(
            name=name,
            passed=False,
            observed=None,
            threshold=round(float(threshold), 6),
            blocking=blocking,
            message=f"metric '{name}' is unavailable; verified evaluation evidence is required",
        )
    passed = observed >= threshold if comparison == ">=" else observed <= threshold
    return GateCheck(
        name=name,
        passed=passed,
        observed=round(float(observed), 6),
        threshold=round(float(threshold), 6),
        blocking=blocking,
        message="" if passed else f"{observed:.4f} fails {comparison} {threshold:.4f}",
    )


def evaluate_approval(
    metrics: Metrics | dict[str, float] | None,
    model_name: str,
    model_version: int | None = None,
    validation_passed: bool = True,
    drift_score: float | None = None,
    config: ApprovalConfig | None = None,
    settings: Settings | None = None,
    policy: ActivePolicy | None = None,
) -> ApprovalResult:
    """Run the absolute quality gate over a candidate model.

    Decided under ``policy`` when given, else under ``config`` (explicit
    thresholds), else under the gate's active policy.
    """
    resolved = _policy_for(config, settings, policy)
    config = resolved.config

    values = (
        metrics.as_dict()
        if isinstance(metrics, Metrics)
        else (dict(metrics) if metrics is not None else {})
    )

    if not config.enabled:
        reference = resolved.reference
        # The record says what turned the gate off: a registered policy is
        # named by version, so the decision points at the rule that allowed it.
        disabled_by = (
            f"policy {reference.name} v{reference.version}"
            if reference.source == "registered"
            else "configuration"
        )
        logger.warning(
            "approval.gate_disabled",
            extra={
                "model": model_name,
                "version": model_version,
                "policy_digest": reference.digest,
            },
        )
        return ApprovalResult(
            model_name=model_name,
            model_version=model_version,
            decision=ApprovalDecision.APPROVED,
            reason=f"approval gate disabled by {disabled_by}",
            evaluated_metrics=values,
            policy=resolved.reference,
            thresholds=resolved.thresholds(),
        )

    checks: list[GateCheck] = [
        _check("f1", values.get("f1"), config.min_f1),
        _check("roc_auc", values.get("roc_auc"), config.min_roc_auc),
    ]
    if config.min_precision > 0:
        checks.append(_check("precision", values.get("precision"), config.min_precision))
    if config.min_recall > 0:
        checks.append(_check("recall", values.get("recall"), config.min_recall))

    checks.append(
        _check(
            "inference_latency_p95_ms",
            values.get("inference_latency_p95_ms"),
            config.max_inference_latency_ms,
            comparison="<=",
        )
    )

    if config.require_clean_validation:
        checks.append(
            GateCheck(
                name="data_validation",
                passed=bool(validation_passed),
                observed="passed" if validation_passed else "failed",
                threshold="passed",
                message=(
                    ""
                    if validation_passed
                    else "the training dataset did not clear the validation suite"
                ),
            )
        )

    if drift_score is not None:
        checks.append(
            _check(
                "drift_score",
                drift_score,
                config.max_drift_score,
                comparison="<=",
            )
        )

    failed = [c for c in checks if not c.passed and c.blocking]
    if failed:
        decision = ApprovalDecision.REJECTED
        reason = "failed gate checks: " + ", ".join(c.name for c in failed)
    elif config.require_manual_approval:
        decision = ApprovalDecision.PENDING_MANUAL
        reason = (
            "all automated checks passed; this environment requires a person to "
            "approve any promotion"
        )
    else:
        decision = ApprovalDecision.APPROVED
        reason = "all gate checks passed"

    result = ApprovalResult(
        model_name=model_name,
        model_version=model_version,
        decision=decision,
        checks=checks,
        reason=reason,
        evaluated_metrics=values,
        policy=resolved.reference,
        thresholds=resolved.thresholds(),
    )
    logger.info(
        "approval.evaluated",
        extra={
            "model": model_name,
            "version": model_version,
            "decision": decision.value,
            "failed_checks": [c.name for c in failed],
            "reason": reason,
            "policy_digest": resolved.reference.digest,
        },
    )
    return result


def compare_to_production(
    candidate_metrics: Metrics | dict[str, float],
    baseline_metrics: Metrics | dict[str, float] | None,
    candidate_version: int | None = None,
    baseline_version: int | None = None,
    config: ApprovalConfig | None = None,
    settings: Settings | None = None,
    policy: ActivePolicy | None = None,
) -> ModelComparison:
    """Champion vs challenger on the policy's comparison metric.

    With no incumbent the candidate wins by default -- there is nothing to
    protect. With an incumbent, the candidate must exceed it by at least
    ``min_improvement``; a tie or a regression keeps the incumbent live.
    """
    resolved = _policy_for(config, settings, policy)
    config = resolved.config
    metric = config.comparison_metric

    if candidate_metrics is None:
        candidate_values = {}
    elif isinstance(candidate_metrics, Metrics):
        candidate_values = candidate_metrics.as_dict()
    else:
        candidate_values = dict(candidate_metrics)

    candidate_score_val = candidate_values.get(metric)
    if candidate_score_val is None:
        return ModelComparison(
            metric=metric,
            baseline_version=baseline_version,
            candidate_version=candidate_version,
            baseline_score=0.0,
            candidate_score=0.0,
            improvement=0.0,
            min_improvement=config.min_improvement,
            candidate_is_better=False,
            decision="reject",
            reason=f"candidate has no verified evaluation metric for {metric!r}; evaluation evidence is required",
            policy=resolved.reference,
        )
    candidate_score = float(candidate_score_val)

    if baseline_metrics is None:
        comparison = ModelComparison(
            metric=metric,
            baseline_version=baseline_version,
            candidate_version=candidate_version,
            baseline_score=0.0,
            candidate_score=candidate_score,
            improvement=candidate_score,
            min_improvement=config.min_improvement,
            candidate_is_better=True,
            decision="promote",
            reason="no production model exists; the candidate becomes the baseline",
            policy=resolved.reference,
        )
        logger.info(
            "approval.comparison",
            extra={
                "metric": metric,
                "candidate": round(candidate_score, 5),
                "baseline": None,
                "decision": "promote",
            },
        )
        return comparison

    baseline_values = (
        baseline_metrics.as_dict()
        if isinstance(baseline_metrics, Metrics)
        else dict(baseline_metrics)
    )
    baseline_score = float(baseline_values.get(metric, 0.0))
    improvement = candidate_score - baseline_score
    is_better = improvement >= config.min_improvement

    if is_better:
        reason = (
            f"candidate improves {metric} by {improvement:+.4f} "
            f"(>= required {config.min_improvement:.4f})"
        )
        decision = "promote"
    else:
        reason = (
            f"candidate {metric} {candidate_score:.4f} does not beat production "
            f"{baseline_score:.4f} by the required margin "
            f"{config.min_improvement:.4f} (actual {improvement:+.4f}); "
            "keeping the production model"
        )
        decision = "reject"

    comparison = ModelComparison(
        metric=metric,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
        baseline_score=round(baseline_score, 6),
        candidate_score=round(candidate_score, 6),
        improvement=round(improvement, 6),
        min_improvement=config.min_improvement,
        candidate_is_better=is_better,
        decision=decision,
        reason=reason,
        policy=resolved.reference,
    )
    logger.info(
        "approval.comparison",
        extra={
            "metric": metric,
            "candidate_version": candidate_version,
            "baseline_version": baseline_version,
            "candidate": round(candidate_score, 5),
            "baseline": round(baseline_score, 5),
            "improvement": round(improvement, 5),
            "decision": decision,
        },
    )
    return comparison


def approve_and_compare(
    evaluation: EvaluationResult,
    model_name: str,
    model_version: int,
    registry: ModelRegistry,
    validation_passed: bool = True,
    drift_score: float | None = None,
    settings: Settings | None = None,
    policy: ActivePolicy | None = None,
) -> tuple[ApprovalResult, ModelComparison]:
    """Run both gates against the current production model, if any, under
    one policy -- resolved once, so the two can never disagree on it."""
    policy = policy or active_policy(settings)
    approval = evaluate_approval(
        evaluation.metrics,
        model_name,
        model_version,
        validation_passed=validation_passed,
        drift_score=drift_score,
        settings=settings,
        policy=policy,
    )
    from assay.training.holdout import compare_on_shared_holdout

    comparison = compare_on_shared_holdout(
        registry.get(model_name, model_version),
        registry.get_production(model_name),
        settings=settings,
        policy=policy,
    )
    return approval, comparison


def promote_if_eligible(
    model_name: str,
    model_version: int,
    approval: ApprovalResult,
    comparison: ModelComparison | None,
    registry: ModelRegistry,
    target_stage: ModelStage = ModelStage.PRODUCTION,
    actor: str = "system",
) -> ModelVersion:
    """Walk an approved model up the stage chain, or leave it where it is.

    Promotion is stepwise (Development -> Validation -> Staging -> Production)
    because the stage machine forbids jumps; each hop is recorded in the
    transition history.
    """
    current = registry.get(model_name, model_version)

    if not approval.approved:
        registry.update_status(
            model_name,
            model_version,
            "rejected" if approval.decision.value == "rejected" else "pending",
        )
        logger.info(
            "approval.promotion_skipped",
            extra={
                "model": model_name,
                "version": model_version,
                "decision": approval.decision.value,
                "reason": approval.reason,
            },
        )
        # Re-read: ``current`` was fetched before update_status, so returning it
        # would report the pre-rejection status to the caller.
        return registry.get(model_name, model_version)

    if comparison is not None and not comparison.candidate_is_better:
        registry.update_status(model_name, model_version, "rejected")
        registry.set_tags(
            model_name,
            model_version,
            {"rejected_reason": "did not beat production baseline"},
        )
        logger.info(
            "approval.promotion_skipped",
            extra={
                "model": model_name,
                "version": model_version,
                "reason": comparison.reason,
            },
        )
        return registry.get(model_name, model_version)

    chain = [
        ModelStage.DEVELOPMENT,
        ModelStage.VALIDATION,
        ModelStage.STAGING,
        ModelStage.PRODUCTION,
    ]
    try:
        start = chain.index(current.stage)
        end = chain.index(target_stage)
    except ValueError:
        start, end = 0, chain.index(target_stage)

    updated = current
    for stage in chain[start + 1 : end + 1]:
        updated = registry.transition_stage(
            model_name,
            model_version,
            stage,
            reason=approval.reason,
            actor=actor,
        )
    registry.update_status(model_name, model_version, "approved")
    logger.info(
        "approval.promoted",
        extra={
            "model": model_name,
            "version": model_version,
            "from_stage": current.stage.value,
            "to_stage": updated.stage.value,
        },
    )
    return registry.get(model_name, model_version)
