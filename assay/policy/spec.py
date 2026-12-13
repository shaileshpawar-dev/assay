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
    the evidence a prompt hallmark needs (Phase 2);
``gateway``
    how calls through prompt routes are run: the SLOs a canary must hold, a
    budget per route, a cap on ``max_tokens``, and guardrails (Phase 3,
    docs/gateway.md). It governs calls, not decisions: a change to it applies
    from the next call and stales no hallmark (:meth:`Policy.decision_content`).

The gate reads one policy -- the newest version of the policy named
``default`` -- in place of the profile's ``approval:`` block (see
:mod:`assay.policy.active`). Policies registered before a section existed are
read with its defaults; their digests do not change, since a digest covers
the stored record. A section added later is left out of the content while it
holds only its defaults, so the digest of a policy written before it -- and of
every profile's derived policy -- stays the same. Design:
``docs/artifacts.md``, ``docs/hallmarks.md`` and ``docs/gateway.md``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from assay.core.config import ApprovalConfig
from assay.core.exceptions import PolicyError
from assay.gateway.guardrails import BUILTIN_PATTERNS

# Metrics where higher is better: the comparison requires the candidate's
# score minus production's to reach the margin, which is meaningless for a
# loss.
ComparisonMetric = Literal["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]

MAX_POLICY_YAML_CHARS = 64 * 1024
# A guardrail pattern's name: it is also its mask, upper-cased
# (``employee_id`` masks as ``[EMPLOYEE_ID_REDACTED]``).
GUARDRAIL_NAME = r"^[a-z][a-z0-9_]{0,39}$"
MAX_GUARDRAIL_REGEX_CHARS = 500
# Texts a policy's own regex is tried on: one that matches an empty string in
# any of them would match between every two characters of a call.
_EMPTY_MATCH_PROBES = ("", "a", "A", "0", " ", "a b", "a-0", "\n")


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


class EvaluationRules(BaseModel):
    """What a prompt version must show against the version its route serves, on
    the same golden items (docs/evaluation.md)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scorer: Literal["fields_match", "exact_match", "token_f1", "json_valid"] = "fields_match"
    rule: Literal["superiority", "non_inferiority"] = "non_inferiority"
    # Superiority: the improvement the lower bound must clear.
    min_effect: float = Field(default=0.0, ge=0, le=1)
    # Non-inferiority: the loss the lower bound must rule out.
    margin: float = Field(default=0.02, gt=0, le=1)
    # A handful of items that happen to agree prove nothing.
    min_items: int = Field(default=30, ge=10, le=100_000)


class PromptRules(BaseModel):
    """What a prompt hallmark needs besides its structural checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    require_golden_set: bool = True
    require_output_schema: bool = True
    # None: a prompt is decided on its structural checks alone.
    evaluation: EvaluationRules | None = None


class SloRules(BaseModel):
    """What a canary's own calls must hold at every step of a stepped canary
    (Phase 3, docs/gateway.md, The release controller)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_error_rate: float = Field(default=0.05, ge=0, le=1)
    max_invalid_output_rate: float = Field(default=0.10, ge=0, le=1)
    # None: not checked.
    max_cost_per_1k_usd: float | None = Field(default=None, gt=0)
    max_p95_latency_ms: float | None = Field(default=None, gt=0)
    # A step with fewer calls than this proves nothing either way.
    min_calls_per_step: int = Field(default=20, ge=1, le=100_000)
    # Phase 6 (docs/online.md): a step also needs this many calls of the canary
    # and of the baseline graded by ``gateway.online``'s judge, and a canary
    # shown worse is withdrawn. None: online quality is not checked.
    online_min_scored: int | None = Field(default=None, ge=10, le=100_000)
    online_tolerance: float = Field(default=0.0, ge=0, le=1)


class BudgetRules(BaseModel):
    """What one route may spend in a period, in UTC."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_usd: float | None = Field(default=None, gt=0)  # None: no budget
    period: Literal["day", "week", "month"] = "day"


class GuardrailPattern(BaseModel):
    """One pattern: a built-in one by its name, or a regex of the policy's own."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=GUARDRAIL_NAME)
    regex: str | None = Field(default=None, min_length=1, max_length=MAX_GUARDRAIL_REGEX_CHARS)
    action: Literal["mask", "block"]
    # Where it applies: the rendered prompt (input), the answer (output), or
    # both. Not ``on``: YAML 1.1 reads a bare ``on`` key as the boolean true.
    applies_to: tuple[Literal["input", "output"], ...] = ("input",)

    @field_validator("applies_to", mode="before")
    @classmethod
    def _sides(cls, value: Any) -> Any:
        return (value,) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _known(self) -> GuardrailPattern:
        if not self.applies_to or len(set(self.applies_to)) != len(self.applies_to):
            raise ValueError("applies_to names input, output or both, each once")
        if self.regex is None:
            if self.name not in BUILTIN_PATTERNS:
                raise ValueError(
                    f"{self.name!r} is not a built-in pattern "
                    f"({', '.join(sorted(BUILTIN_PATTERNS))}); give a regex to add one"
                )
            return self
        if self.name in BUILTIN_PATTERNS:
            raise ValueError(
                f"{self.name!r} is a built-in pattern; give your own pattern another name"
            )
        try:
            compiled = re.compile(self.regex)
        except re.error as exc:
            raise ValueError(f"the regex does not compile: {exc}") from None
        if any(
            hit.end() == hit.start()
            for probe in _EMPTY_MATCH_PROBES
            for hit in compiled.finditer(probe)
        ):
            raise ValueError("the regex matches an empty string, so it would match everywhere")
        return self


class GuardrailRules(BaseModel):
    """The patterns calls are screened with, and words that block a call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    patterns: tuple[GuardrailPattern, ...] = Field(default=(), max_length=50)
    blocked_words: tuple[str, ...] = Field(default=(), max_length=200)

    @model_validator(mode="after")
    def _unique(self) -> GuardrailRules:
        names = [pattern.name for pattern in self.patterns]
        if len(set(names)) != len(names):
            raise ValueError("each pattern is named once")
        for word in self.blocked_words:
            if not 1 <= len(word) <= 100 or word != word.strip():
                raise ValueError(
                    "a blocked word is 1 to 100 characters, with no spaces around it"
                )
        return self


class OnlineRules(BaseModel):
    """Which judge grades live calls, and how many of them (docs/online.md)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # A registered ``judge`` artifact; None: live calls are not graded.
    judge: str | None = Field(default=None, min_length=1, max_length=200)
    sample_rate: float = Field(default=0.1, gt=0, le=1)
    # The agreement with people a judge needs, as the lower bound of its kappa.
    min_kappa: float = Field(default=0.6, ge=0, le=1)


class GatewayRules(BaseModel):
    """How calls through prompt routes are run (Phase 3, docs/gateway.md,
    Policy): the SLOs a canary must hold, a budget per route, a cap on every
    call's ``max_tokens``, and guardrails. It governs calls, not decisions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slo: SloRules = Field(default_factory=SloRules)
    budget: BudgetRules = Field(default_factory=BudgetRules)
    max_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    guardrails: GuardrailRules = Field(default_factory=GuardrailRules)
    online: OnlineRules = Field(default_factory=OnlineRules)

    @model_validator(mode="after")
    def _graded(self) -> GatewayRules:
        if self.slo.online_min_scored is not None and self.online.judge is None:
            raise ValueError(
                "slo.online_min_scored needs online.judge: with no judge no call is "
                "graded, so no canary could ever advance"
            )
        return self

    def at_defaults(self) -> bool:
        return self.model_dump(mode="json") == _DEFAULT_GATEWAY


_DEFAULT_GATEWAY = GatewayRules().model_dump(mode="json")


class Policy(BaseModel):
    """One policy version's content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thresholds: Thresholds = Field(default_factory=Thresholds)
    comparison: Comparison = Field(default_factory=Comparison)
    approval: ApprovalRules = Field(default_factory=ApprovalRules)
    release: ReleaseRules = Field(default_factory=ReleaseRules)
    prompts: PromptRules = Field(default_factory=PromptRules)
    gateway: GatewayRules = Field(default_factory=GatewayRules)

    def _dump(self) -> dict[str, Any]:
        """Every field, without ``prompts.evaluation`` while it is unset: the
        policies written before it existed keep their digests."""
        content = self.model_dump(mode="json")
        if self.prompts.evaluation is None:
            del content["prompts"]["evaluation"]
        return content

    def content(self) -> dict[str, Any]:
        """The content its digest covers: every field, defaults filled in --
        except the ``gateway`` section while all of it holds its defaults, so a
        policy written before the section existed keeps its digest. The fields
        Phase 6 added to the section are left out at their defaults too."""
        content = self._dump()
        if self.gateway.at_defaults():
            del content["gateway"]
            return content
        gateway = content["gateway"]
        if self.gateway.online == OnlineRules():
            del gateway["online"]
        for name in ("online_min_scored", "online_tolerance"):
            if getattr(self.gateway.slo, name) == SloRules.model_fields[name].default:
                del gateway["slo"][name]
        return content

    def decision_content(self) -> dict[str, Any]:
        """The rules a release decision is held to: the content without the
        ``gateway`` section. A hallmark binds the policy in force by these
        (:func:`assay.release.dependencies.check_policy`), so changing a budget
        or a guardrail applies from the next call and re-decides nothing."""
        content = self._dump()
        del content["gateway"]
        return content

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
