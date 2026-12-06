"""Policies: the rules a release decision is held to, as versioned code.

A policy is YAML, validated here and recorded as an artifact of kind
``policy``: canonical JSON with every default filled in, versioned and
digested like any other artifact, so a decision can name the exact rules it
was made under. Five sections:

``thresholds``
    the absolute bar every candidate must clear;
``comparison``
    the margin by which a candidate must beat the production model;
``approval``
    whether the gate runs, and what it requires besides metrics;
``release``
    what a route does when its hallmark goes stale, and how long a hallmark
    lasts (Phase 2, docs/hallmarks.md);
``prompts``
    the evidence a prompt hallmark needs (Phase 2).

The gate reads one policy -- the newest version of the policy named
``default`` -- in place of the profile's ``approval:`` block (see
:mod:`assay.policy.active`). Policies registered before a section existed are
read with its defaults; their digests do not change, since a digest covers
the stored record. Design: ``docs/artifacts.md`` and ``docs/hallmarks.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from assay.core.config import ApprovalConfig
from assay.core.exceptions import PolicyError

# Metrics where higher is better: the comparison requires the candidate's
# score minus production's to reach the margin, which is meaningless for a
# loss.
ComparisonMetric = Literal["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]

MAX_POLICY_YAML_CHARS = 64 * 1024


class Thresholds(BaseModel):
    """The absolute bar: every candidate must clear each of these."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_f1: float = Field(default=0.60, ge=0, le=1)
    min_roc_auc: float = Field(default=0.70, ge=0, le=1)
    min_precision: float = Field(default=0.0, ge=0, le=1, description="0 skips the check")
    min_recall: float = Field(default=0.0, ge=0, le=1, description="0 skips the check")
    max_inference_latency_ms: float = Field(default=250.0, gt=0)
    max_drift_score: float = Field(default=0.30, ge=0)


class Comparison(BaseModel):
    """The relative bar: how far a candidate must beat the production model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: ComparisonMetric = "roc_auc"
    min_improvement: float = Field(default=0.005, ge=0, le=1)


class ApprovalRules(BaseModel):
    """Whether the gate runs, and what it requires besides metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate_enabled: bool = True
    require_clean_validation: bool = True
    require_manual_approval: bool = False


class ReleaseRules(BaseModel):
    """How hallmarks issued under the policy behave once issued."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # What a route does when its hallmark goes stale: return to its previous
    # valid hallmark, or refuse requests until a new one is promoted.
    on_stale: Literal["fallback", "refuse"] = "fallback"
    # A hallmark lapses this many days after it is issued; None: never.
    max_age_days: int | None = Field(default=None, ge=1, le=3650)


class PromptRules(BaseModel):
    """What a prompt hallmark needs besides its structural checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    require_golden_set: bool = True
    require_output_schema: bool = True


class Policy(BaseModel):
    """One policy version's content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thresholds: Thresholds = Field(default_factory=Thresholds)
    comparison: Comparison = Field(default_factory=Comparison)
    approval: ApprovalRules = Field(default_factory=ApprovalRules)
    release: ReleaseRules = Field(default_factory=ReleaseRules)
    prompts: PromptRules = Field(default_factory=PromptRules)

    def content(self) -> dict[str, Any]:
        """The content its digest covers: every field, defaults filled in."""
        return self.model_dump(mode="json")

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.content(), sort_keys=True, default_flow_style=False)

    def approval_config(self) -> ApprovalConfig:
        """The gate's thresholds, in the shape the gate and the console read."""
        return ApprovalConfig(
            enabled=self.approval.gate_enabled,
            min_f1=self.thresholds.min_f1,
            min_roc_auc=self.thresholds.min_roc_auc,
            min_precision=self.thresholds.min_precision,
            min_recall=self.thresholds.min_recall,
            max_inference_latency_ms=self.thresholds.max_inference_latency_ms,
            require_clean_validation=self.approval.require_clean_validation,
            max_drift_score=self.thresholds.max_drift_score,
            comparison_metric=self.comparison.metric,
            min_improvement=self.comparison.min_improvement,
            require_manual_approval=self.approval.require_manual_approval,
        )

    @classmethod
    def from_approval_config(cls, config: ApprovalConfig) -> Policy:
        """The policy a profile's ``approval:`` block amounts to."""
        return parse_policy(
            {
                "thresholds": {
                    "min_f1": config.min_f1,
                    "min_roc_auc": config.min_roc_auc,
                    "min_precision": config.min_precision,
                    "min_recall": config.min_recall,
                    "max_inference_latency_ms": config.max_inference_latency_ms,
                    "max_drift_score": config.max_drift_score,
                },
                "comparison": {
                    "metric": config.comparison_metric,
                    "min_improvement": config.min_improvement,
                },
                "approval": {
                    "gate_enabled": config.enabled,
                    "require_clean_validation": config.require_clean_validation,
                    "require_manual_approval": config.require_manual_approval,
                },
            }
        )


def parse_policy(content: Mapping[str, Any]) -> Policy:
    """``content`` as a policy, or a PolicyError listing what is wrong."""
    if not isinstance(content, Mapping):
        raise PolicyError("a policy must be an object (a mapping)")
    if not content:
        # Every default would silently stand in for whatever the author meant.
        raise PolicyError("the policy is empty; state at least one section")
    try:
        return Policy.model_validate(dict(content))
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in error['loc']) or 'policy'}: {error['msg']}"
            for error in exc.errors()[:10]
        ]
        raise PolicyError(
            "the policy is not valid: " + "; ".join(problems), problems=problems
        ) from None


def policy_from_yaml(text: str) -> Policy:
    """A policy from its YAML text (JSON is YAML too)."""
    if len(text) > MAX_POLICY_YAML_CHARS:
        raise PolicyError(
            f"the policy is {len(text)} characters; the limit is {MAX_POLICY_YAML_CHARS}"
        )
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyError(f"the policy is not valid YAML: {exc}") from None
    return parse_policy({} if loaded is None else loaded)
