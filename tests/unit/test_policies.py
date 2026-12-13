"""Policies: validated, versioned, digested -- and the gate decides under them.

The Phase 1 promise: replacing the global threshold block with a policy
changes nothing until a policy is registered. Every profile's derived policy
decides exactly as the profile's ``approval:`` block did; a registered
``default`` policy then sets the bar; and every result names the policy it was
decided under.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import yaml

from assay.core.config import CONFIG_DIR, ApprovalConfig
from assay.core.digest import digest_json
from assay.core.exceptions import ArtifactConflictError, ConfigurationError, PolicyError
from assay.policy.active import GATE_POLICY, ActivePolicy, active_policy
from assay.policy.spec import (
    ApprovalRules,
    Comparison,
    Policy,
    Thresholds,
    parse_policy,
    policy_from_yaml,
)
from assay.registry.artifacts import ArtifactKind, ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.schemas.model import Metrics
from assay.training.approval import compare_to_production, evaluate_approval

PROFILES = ("development", "test", "staging", "production")
EXAMPLE = Path(__file__).resolve().parents[2] / "examples/policies/strict.yaml"


def _profile(name: str) -> ApprovalConfig:
    """A profile's ``approval:`` block, as the settings loader builds it."""
    loaded = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return ApprovalConfig(**loaded["approval"])


@pytest.fixture
def repo(db):
    return ArtifactRepository(db)


# --------------------------------------------------------------------------- #
# The policy document
# --------------------------------------------------------------------------- #
def test_policy_defaults_are_the_approval_defaults():
    assert Policy().approval_config() == ApprovalConfig()


def test_each_policy_field_sets_the_gate_field_of_the_same_meaning():
    # Every value distinct, so no two fields can be swapped unnoticed.
    policy = parse_policy(
        {
            "thresholds": {
                "min_f1": 0.11,
                "min_roc_auc": 0.12,
                "min_precision": 0.13,
                "min_recall": 0.14,
                "max_inference_latency_ms": 15,
                "max_drift_score": 0.16,
            },
            "comparison": {"metric": "pr_auc", "min_improvement": 0.017},
            "approval": {
                "gate_enabled": False,
                "require_clean_validation": False,
                "require_manual_approval": True,
            },
        }
    )
    config = ApprovalConfig(
        enabled=False,
        min_f1=0.11,
        min_roc_auc=0.12,
        min_precision=0.13,
        min_recall=0.14,
        max_inference_latency_ms=15,
        require_clean_validation=False,
        max_drift_score=0.16,
        comparison_metric="pr_auc",
        min_improvement=0.017,
        require_manual_approval=True,
    )

    assert policy.approval_config() == config
    assert Policy.from_approval_config(config) == policy


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_round_trips_through_its_policy(profile):
    config = _profile(profile)
    assert Policy.from_approval_config(config).approval_config() == config


def test_the_content_fills_in_every_default():
    policy = parse_policy({"thresholds": {"min_f1": 0.7}})

    content = policy.content()

    assert content["thresholds"]["min_f1"] == 0.7
    assert content["thresholds"]["min_roc_auc"] == 0.70
    assert set(content) == {"thresholds", "comparison", "approval", "release", "prompts"}
    assert content["approval"] == {
        "gate_enabled": True,
        "require_clean_validation": True,
        "require_manual_approval": False,
    }
    # Phase 2's sections (docs/hallmarks.md), with their defaults.
    assert content["release"] == {"on_stale": "fallback", "max_age_days": None}
    assert content["prompts"] == {"require_golden_set": True, "require_output_schema": True}


def test_a_policy_registered_before_phase_2_keeps_its_digest(db, clean_singletons):
    """Its record is read with the new sections' defaults; the digest covers
    the stored record, so it does not change."""
    from assay.registry.artifacts import ArtifactRepository

    repo = ArtifactRepository(db)
    old = {
        "thresholds": Thresholds().model_dump(),
        "comparison": Comparison().model_dump(),
        "approval": ApprovalRules().model_dump(),
    }
    record, _ = repo.register("policy", GATE_POLICY, old)  # as Phase 1 stored it
    active = active_policy(repository=repo)
    assert active.reference.digest == record.digest
    assert active.policy.release.on_stale == "fallback"
    assert active.policy.prompts.require_golden_set is True


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ({"thresholds": {"min_f1": 1.5}}, "thresholds.min_f1"),
        ({"thresholds": {"min_f1": -0.1}}, "thresholds.min_f1"),
        (
            {"thresholds": {"max_inference_latency_ms": 0}},
            "thresholds.max_inference_latency_ms",
        ),
        ({"thresholds": {"min_f2": 0.5}}, "thresholds.min_f2: Extra inputs"),
        ({"comparison": {"metric": "log_loss"}}, "comparison.metric"),
        ({"comparison": {"min_improvement": -0.01}}, "comparison.min_improvement"),
        ({"approval": {"gate_enabled": "sometimes"}}, "approval.gate_enabled"),
        ({"staleness": {"on_stale": "refuse"}}, "staleness: Extra inputs"),
        ({}, "the policy is empty"),
    ],
)
def test_a_malformed_policy_is_refused_with_its_reason(content, reason):
    with pytest.raises(PolicyError) as caught:
        parse_policy(content)
    assert reason in caught.value.message


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "the policy is empty"),
        ("thresholds: [unclosed", "not valid YAML"),
        ("- a list", "must be an object"),
        ("x" * 70_000, "the limit is"),
    ],
    ids=["empty", "malformed", "list", "too-long"],
)
def test_policy_yaml_that_is_not_a_policy_is_refused(text, reason):
    with pytest.raises(PolicyError, match=reason):
        policy_from_yaml(text)


def test_yaml_and_json_of_one_policy_are_one_digest():
    from_yaml = policy_from_yaml("comparison:\n  metric: f1\n  min_improvement: 0.02\n")
    from_json = policy_from_yaml('{"comparison": {"min_improvement": 0.02, "metric": "f1"}}')

    assert digest_json("policy", from_yaml.content()) == digest_json(
        "policy", from_json.content()
    )


def test_the_example_policy_is_the_production_profile():
    policy = policy_from_yaml(EXAMPLE.read_text(encoding="utf-8"))
    assert policy.approval_config() == _profile("production")


# --------------------------------------------------------------------------- #
# Every profile decides as before
# --------------------------------------------------------------------------- #
def _candidates():
    """Metric sets around every profile's thresholds, passing and failing."""
    levels = {
        "f1": (0.29, 0.31, 0.61, 0.63, 0.66),
        "roc_auc": (0.54, 0.71, 0.73, 0.76, 0.9),
        "precision": (0.5, 0.56),
        "recall": (0.5, 0.56),
        "inference_latency_p95_ms": (20.0, 149.0, 201.0, 260.0),
    }
    for f1, auc, precision, recall, latency in itertools.product(*levels.values()):
        yield Metrics(
            f1=f1,
            roc_auc=auc,
            precision=precision,
            recall=recall,
            inference_latency_p95_ms=latency,
        )


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_decides_as_before_under_its_derived_policy(profile):
    config = _profile(profile)
    derived = ActivePolicy.derived(config)
    decided = 0
    for metrics, validation, drift in itertools.product(
        _candidates(), (True, False), (None, 0.1, 0.25)
    ):
        before = evaluate_approval(
            metrics, "m", 1, validation_passed=validation, drift_score=drift, config=config
        )
        after = evaluate_approval(
            metrics, "m", 1, validation_passed=validation, drift_score=drift, policy=derived
        )
        assert (after.decision, after.reason, after.checks) == (
            before.decision,
            before.reason,
            before.checks,
        )
        decided += 1
    for candidate, baseline in itertools.product((0.70, 0.75, 0.80), (None, 0.70, 0.745)):
        incumbent = None if baseline is None else {"roc_auc": baseline}
        before = compare_to_production({"roc_auc": candidate}, incumbent, config=config)
        after = compare_to_production({"roc_auc": candidate}, incumbent, policy=derived)
        same = {"policy", "created_at"}  # what it was decided under, and when
        assert after.model_dump(exclude=same) == before.model_dump(exclude=same)
    assert decided == 5 * 5 * 2 * 2 * 4 * 2 * 3


@pytest.mark.parametrize("profile", PROFILES)
def test_with_nothing_registered_the_gate_uses_the_profile(repo, settings, profile):
    profiled = settings.model_copy(update={"approval": _profile(profile)})

    active = active_policy(profiled, repo)

    assert active.config == _profile(profile)
    assert active.reference.source == "profile"
    assert (active.reference.name, active.reference.version) == (GATE_POLICY, None)
    assert active.reference.digest == digest_json("policy", active.policy.content())


# --------------------------------------------------------------------------- #
# A registered policy sets the bar
# --------------------------------------------------------------------------- #
STRICT = {"thresholds": {"min_f1": 0.95}}


def test_a_registered_default_policy_sets_the_bar(repo, settings):
    metrics = Metrics(f1=0.70, roc_auc=0.90, inference_latency_p95_ms=10.0)
    assert evaluate_approval(metrics, "m", 1, settings=settings).approved

    record, _ = register_artifact(repo, "policy", GATE_POLICY, STRICT, author="carol")
    result = evaluate_approval(metrics, "m", 1, settings=settings)

    assert not result.approved
    assert "f1" in result.reason
    assert result.policy.model_dump() == {
        "name": "default",
        "version": 1,
        "digest": record.digest,
        "source": "registered",
    }
    assert result.thresholds["min_f1"] == 0.95


def test_the_newest_version_of_default_is_the_one_in_force(repo, settings):
    register_artifact(repo, "policy", GATE_POLICY, STRICT)
    second, _ = register_artifact(repo, "policy", GATE_POLICY, {"thresholds": {"min_f1": 0.5}})

    active = active_policy(settings, repo)

    assert (active.reference.version, active.reference.digest) == (2, second.digest)
    assert active.config.min_f1 == 0.5


def test_a_policy_under_another_name_gates_nothing(repo, settings):
    register_artifact(repo, "policy", "strict", STRICT)

    assert active_policy(settings, repo).reference.source == "profile"


def test_registering_the_profiles_policy_gives_the_digest_decisions_named(repo, settings):
    before = active_policy(settings, repo)

    record, _ = register_artifact(repo, "policy", GATE_POLICY, before.policy.content())

    assert record.digest == before.reference.digest
    assert active_policy(settings, repo).reference.source == "registered"


def test_unchanged_policy_content_is_the_same_version(repo):
    first, _ = register_artifact(repo, "policy", "strict", {"comparison": {"metric": "f1"}})
    again, created = register_artifact(
        repo, "policy", "strict", Policy(**{"comparison": {"metric": "f1"}}).content()
    )
    assert not created
    assert again.version == first.version == 1


def test_a_policy_that_turns_the_gate_off_is_named_in_the_decision(repo, settings):
    metrics = Metrics(f1=0.1, roc_auc=0.5)  # fails every automated check
    off = {"approval": {"gate_enabled": False}}
    profile_off = settings.model_copy(
        update={"approval": settings.approval.model_copy(update={"enabled": False})}
    )

    by_profile = evaluate_approval(metrics, "m", 1, settings=profile_off)
    register_artifact(repo, "policy", GATE_POLICY, off)
    by_policy = evaluate_approval(metrics, "m", 1, settings=settings)

    assert by_profile.approved and by_policy.approved
    assert by_profile.reason == "approval gate disabled by configuration"
    assert by_policy.reason == "approval gate disabled by policy default v1"
    assert by_policy.policy.source == "registered"


def test_a_tampered_policy_record_stops_the_gate(repo, settings, db):
    register_artifact(repo, "policy", GATE_POLICY, STRICT)
    loosened = '{"approval":{"gate_enabled":false}}'
    db.execute("UPDATE artifacts SET content = ? WHERE kind = 'policy'", (loosened,))

    with pytest.raises(ArtifactConflictError, match="will not decide under it"):
        active_policy(settings, repo)
    with pytest.raises(ArtifactConflictError):
        evaluate_approval(Metrics(f1=0.9, roc_auc=0.9), "m", 1, settings=settings)


def test_a_profile_that_is_not_a_valid_policy_is_a_configuration_error(settings, repo):
    broken = settings.model_copy(
        update={
            "approval": settings.approval.model_copy(update={"comparison_metric": "log_loss"})
        }
    )
    with pytest.raises(ConfigurationError, match="profile approval thresholds"):
        active_policy(broken, repo)


def test_explicit_thresholds_are_named_as_explicit():
    result = evaluate_approval(Metrics(f1=0.9, roc_auc=0.9), "m", 1, config=ApprovalConfig())
    assert result.policy.source == "explicit"
    assert result.policy.name is None
    assert result.thresholds == ApprovalConfig().model_dump(mode="json")


def test_a_comparison_names_its_policy(settings, repo):
    register_artifact(repo, "policy", GATE_POLICY, {"comparison": {"min_improvement": 0.2}})

    comparison = compare_to_production({"roc_auc": 0.9}, {"roc_auc": 0.8}, settings=settings)

    assert not comparison.candidate_is_better  # 0.1 short of the registered margin
    assert (comparison.policy.source, comparison.policy.version) == ("registered", 1)
    assert comparison.min_improvement == 0.2


def test_policy_registrations_are_audited(repo, clean_singletons):
    from assay.core.audit import get_audit_log

    record, _ = register_artifact(repo, ArtifactKind.POLICY, "strict", STRICT, author="carol")

    [entry] = get_audit_log().recent(action="artifact.register")
    assert (entry["resource_type"], entry["resource_id"]) == ("policy", "strict:1")
    assert entry["detail"]["digest"] == record.digest
