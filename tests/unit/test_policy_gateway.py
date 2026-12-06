"""The policy's gateway section (Phase 3, docs/gateway.md, Policy).

It governs calls through prompt routes -- the SLOs a canary must hold, a
budget per route, a cap on ``max_tokens``, guardrails -- not release
decisions. It is left out of a policy's content while it holds its defaults,
so no digest from before it existed moves, and a hallmark binds the policy in
force by its decision rules alone.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from assay.core.config import CONFIG_DIR, ApprovalConfig
from assay.core.digest import digest_json
from assay.core.exceptions import PolicyError
from assay.policy.active import GATE_POLICY, decision_digest
from assay.policy.spec import GatewayRules, Policy, parse_policy, policy_from_yaml
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact

ROOT = Path(__file__).resolve().parents[2]

# Every profile's derived policy, the example policy and the defaults, as
# their digests stood at the end of Phase 2 (9871907). A change here re-decides
# every hallmark issued under them: it must never happen by accident.
PINNED = {
    "development": "sha256:11ec8f5d9d0e89d0eafe41d031906e932c5bcdba98a4c6fee08663699eb07078",
    "test": "sha256:1a5eca427e5311ac69ca206b8a47bc87ca519a0f7a83b39ded9c03f14bcffa8a",
    "staging": "sha256:acc74cafd0e6d6f00f3695beaa2564afd526f4273de740d509fab6f5810dd217",
    "production": "sha256:2e60bf67f6057603f23e3fa71f03a1413ff0d7931b967d7ef6d37b350568485d",
}
STRICT_DIGEST = "sha256:7cc90bbdca945f66b6969db2debb56098ac1cb55b507b9ce27fd6db870a8a960"
DEFAULTS_DIGEST = PINNED["development"]


def _digest(policy: Policy) -> str:
    return digest_json("policy", policy.content())


def _profile(name: str) -> ApprovalConfig:
    loaded = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return ApprovalConfig(**loaded["approval"])


def _documented_section() -> str:
    """The ``gateway:`` YAML block of docs/gateway.md's Policy section."""
    text = (ROOT / "docs/gateway.md").read_text(encoding="utf-8")
    section = text.split("## Policy: SLOs, budgets and guardrails", 1)[1]
    found = re.search(r"```yaml\n(.*?)```", section, re.S)
    assert found is not None, "the Policy section shows the gateway section as YAML"
    return found.group(1)


# --------------------------------------------------------------------------- #
# Digests do not move
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("profile", sorted(PINNED))
def test_every_profiles_derived_policy_keeps_its_phase_2_digest(profile):
    policy = Policy.from_approval_config(_profile(profile))
    assert _digest(policy) == PINNED[profile]
    # Nothing in it governs calls, so its decision digest is its digest.
    assert decision_digest(policy) == PINNED[profile]


def test_the_example_policy_and_the_defaults_keep_their_digests():
    strict = policy_from_yaml((ROOT / "examples/policies/strict.yaml").read_text("utf-8"))
    assert _digest(strict) == STRICT_DIGEST
    assert _digest(Policy.from_approval_config(ApprovalConfig())) == DEFAULTS_DIGEST


def test_a_gateway_section_at_its_defaults_is_left_out_of_the_content():
    spelled_out = parse_policy(
        {
            "thresholds": {"min_f1": 0.7},
            "gateway": {
                "slo": {"max_error_rate": 0.05, "min_calls_per_step": 20},
                "budget": {"max_usd": None, "period": "day"},
                "max_tokens": None,
                "guardrails": {"patterns": [], "blocked_words": []},
            },
        }
    )
    bare = parse_policy({"thresholds": {"min_f1": 0.7}})

    assert "gateway" not in spelled_out.content()
    assert spelled_out.content() == bare.content()
    assert _digest(spelled_out) == _digest(bare)
    assert spelled_out.gateway == GatewayRules()


def test_a_gateway_change_moves_the_digest_but_not_the_decision_digest():
    bare = parse_policy({"thresholds": {"min_f1": 0.7}})
    budgeted = parse_policy(
        {"thresholds": {"min_f1": 0.7}, "gateway": {"budget": {"max_usd": 5}}}
    )

    assert budgeted.content()["gateway"]["budget"] == {"max_usd": 5.0, "period": "day"}
    # Every field of the section is recorded once any one differs.
    assert set(budgeted.content()["gateway"]) == {"slo", "budget", "max_tokens", "guardrails"}
    assert _digest(budgeted) != _digest(bare)
    assert decision_digest(budgeted) == decision_digest(bare) == _digest(bare)
    # A decision rule is a decision rule, whatever the gateway section says.
    tighter = parse_policy(
        {"thresholds": {"min_f1": 0.8}, "gateway": {"budget": {"max_usd": 5}}}
    )
    assert decision_digest(tighter) != decision_digest(budgeted)


def test_a_registered_policy_with_a_gateway_section_records_it(db, clean_singletons):
    repo = ArtifactRepository(db)
    content = {"gateway": {"max_tokens": 256, "budget": {"max_usd": 2, "period": "week"}}}
    record, created = register_artifact(repo, "policy", GATE_POLICY, content, author="pat")

    assert created
    assert record.content["gateway"]["max_tokens"] == 256
    assert record.digest == _digest(parse_policy(content))
    assert record.verify()


# --------------------------------------------------------------------------- #
# The section as written
# --------------------------------------------------------------------------- #
def test_the_documented_gateway_section_is_a_valid_policy():
    policy = policy_from_yaml(_documented_section())

    patterns = {p.name: p for p in policy.gateway.guardrails.patterns}
    assert set(patterns) == {"email", "aws_access_key", "employee_id"}
    assert patterns["aws_access_key"].applies_to == ("input", "output")
    assert patterns["employee_id"].regex == "EMP-[0-9]{6}"
    assert policy.gateway.slo.min_calls_per_step == 20
    # As documented, every value is a default except the patterns.
    assert policy.gateway.model_copy(update={"guardrails": GatewayRules().guardrails}) == (
        GatewayRules()
    )


def test_a_policy_with_a_gateway_section_round_trips_through_yaml():
    policy = parse_policy(
        {
            "gateway": {
                "max_tokens": 300,
                "guardrails": {
                    "patterns": [{"name": "email", "action": "mask", "applies_to": "output"}],
                    "blocked_words": ["confidential"],
                },
            }
        }
    )
    [pattern] = policy.content()["gateway"]["guardrails"]["patterns"]
    assert pattern == {
        "name": "email",
        "regex": None,
        "action": "mask",
        "applies_to": ["output"],
    }

    again = policy_from_yaml(policy.to_yaml())

    assert _digest(again) == _digest(policy)


def test_a_pattern_is_screened_on_the_input_unless_it_says_otherwise():
    policy = parse_policy(
        {"gateway": {"guardrails": {"patterns": [{"name": "email", "action": "mask"}]}}}
    )
    assert policy.gateway.guardrails.patterns[0].applies_to == ("input",)


@pytest.mark.parametrize(
    ("gateway", "reason"),
    [
        ({"budget": {"max_usd": 0}}, "gateway.budget.max_usd"),
        ({"budget": {"period": "year"}}, "gateway.budget.period"),
        ({"max_tokens": 0}, "gateway.max_tokens"),
        ({"slo": {"max_error_rate": 1.5}}, "gateway.slo.max_error_rate"),
        ({"slo": {"min_calls_per_step": 0}}, "gateway.slo.min_calls_per_step"),
        ({"retries": 3}, "gateway.retries: Extra inputs"),
        (
            {"guardrails": {"patterns": [{"name": "passport", "action": "mask"}]}},
            "'passport' is not a built-in pattern",
        ),
        (
            {"guardrails": {"patterns": [{"name": "email", "regex": "x+", "action": "mask"}]}},
            "'email' is a built-in pattern",
        ),
        (
            {"guardrails": {"patterns": [{"name": "broken", "regex": "(", "action": "mask"}]}},
            "the regex does not compile",
        ),
        (
            {"guardrails": {"patterns": [{"name": "stars", "regex": "a*", "action": "mask"}]}},
            "matches an empty string",
        ),
        (
            {"guardrails": {"patterns": [{"name": "edge", "regex": r"\b", "action": "mask"}]}},
            "matches an empty string",
        ),
        (
            {"guardrails": {"patterns": [{"name": "email", "action": "redact"}]}},
            "gateway.guardrails.patterns.0.action",
        ),
        (
            {
                "guardrails": {
                    "patterns": [{"name": "email", "action": "mask", "applies_to": []}]
                }
            },
            "applies_to names input, output or both, each once",
        ),
        (
            {
                "guardrails": {
                    "patterns": [
                        {"name": "email", "action": "mask", "applies_to": ["input", "input"]}
                    ]
                }
            },
            "applies_to names input, output or both, each once",
        ),
        (
            {
                "guardrails": {
                    "patterns": [{"name": "Bad-Name", "regex": "x", "action": "mask"}]
                }
            },
            "gateway.guardrails.patterns.0.name",
        ),
        (
            {
                "guardrails": {
                    "patterns": [
                        {"name": "email", "action": "mask"},
                        {"name": "email", "action": "block"},
                    ]
                }
            },
            "each pattern is named once",
        ),
        ({"guardrails": {"blocked_words": [" padded "]}}, "a blocked word is 1 to 100"),
        ({"guardrails": {"blocked_words": [""]}}, "a blocked word is 1 to 100"),
    ],
)
def test_a_malformed_gateway_section_is_refused_with_its_reason(gateway, reason):
    with pytest.raises(PolicyError) as caught:
        parse_policy({"gateway": gateway})
    assert reason in caught.value.message
