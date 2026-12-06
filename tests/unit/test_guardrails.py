"""Guardrails: the policy's patterns applied to a call (Phase 3, docs/gateway.md).

Key-shaped values are assembled at run time, so no file in the repository
holds a string a secret scanner would rightly flag.
"""

from __future__ import annotations

import pytest

from assay.gateway.guardrails import (
    BLOCKED_WORDS,
    BUILTIN_PATTERNS,
    compiled,
    screen,
    verdict,
)
from assay.policy.spec import GuardrailRules

AWS_KEY = "AKIA" + "Q7" * 8
AWS_SECRET = "aws_secret_access_key = " + "Ab9/" * 10
GITHUB_TOKEN = "ghp_" + "a1B2" * 9


def _rules(*patterns: dict, words: tuple[str, ...] = ()) -> GuardrailRules:
    return GuardrailRules.model_validate(
        {"patterns": list(patterns), "blocked_words": list(words)}
    )


def _found(name: str, text: str) -> bool:
    rules = _rules({"name": name, "action": "mask", "applies_to": ["input", "output"]})
    return screen(text, rules, "input").masked == (name,)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("email", "write to jane.doe+tag@example.co.uk today"),
        ("us_phone", "call (415) 555-2671"),
        ("us_phone", "call 415-555-2671"),
        ("us_phone", "call +1 415 555 2671"),
        ("us_phone", "call 415.555.2671"),
        ("us_ssn", "ssn 123-45-6789"),
        ("visa", "card 4111 1111 1111 1111"),
        ("visa", "card 4111-1111-1111-1111"),
        ("visa", "card 4111111111111111"),
        ("mastercard", "card 5555 5555 5555 4444"),
        ("mastercard", "card 2223 0031 2200 3222"),
        ("amex", "card 3782 822463 10005"),
        ("amex", "card 378282246310005"),
        ("aws_access_key", f"key {AWS_KEY}"),
        ("aws_secret_key", AWS_SECRET),
        ("github_token", f"token {GITHUB_TOKEN}"),
    ],
)
def test_each_built_in_pattern_finds_what_it_names(name, text):
    assert _found(name, text)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("email", "user at example dot com"),
        ("email", "a@b"),
        ("us_phone", "order 12345"),
        ("us_phone", "serial 4155552671000"),
        ("us_ssn", "000-12-3456"),
        ("us_ssn", "666-12-3456"),
        ("us_ssn", "900-12-3456"),
        ("us_ssn", "123-00-4567"),
        ("us_ssn", "123-45-0000"),
        ("us_ssn", "123456789"),
        # The right shape, but not a card number: the Luhn check fails.
        ("visa", "order 4111 1111 1111 1112"),
        ("mastercard", "order 5555 5555 5555 4445"),
        ("amex", "order 3782 822463 10006"),
        ("aws_access_key", "X" + AWS_KEY),
        ("aws_access_key", AWS_KEY[:-1]),
        ("aws_secret_key", "aws_secret_access_key = short"),
        ("github_token", "ghp_tooshort"),
    ],
)
def test_each_built_in_pattern_leaves_what_it_does_not_name(name, text):
    assert not _found(name, text)


def test_every_built_in_pattern_compiles_and_matches_no_empty_string():
    for name, regex in BUILTIN_PATTERNS.items():
        pattern = compiled(regex)
        assert all(hit.end() > hit.start() for hit in pattern.finditer("a b 0")), name


def test_a_mask_replaces_every_match_with_the_patterns_name():
    rules = _rules({"name": "email", "action": "mask"})

    result = screen("cc a@example.com and b@example.org, thanks", rules, "input")

    assert result.text == "cc [EMAIL_REDACTED] and [EMAIL_REDACTED], thanks"
    assert (result.masked, result.blocked) == (("email",), None)


def test_masks_apply_in_the_policys_order_and_name_each_pattern_once():
    rules = _rules(
        {"name": "us_phone", "action": "mask"},
        {"name": "email", "action": "mask"},
        {"name": "employee_id", "regex": "EMP-[0-9]{6}", "action": "mask"},
    )

    result = screen("EMP-123456 at x@example.com, 415-555-2671", rules, "input")

    assert result.text == "[EMPLOYEE_ID_REDACTED] at [EMAIL_REDACTED], [US_PHONE_REDACTED]"
    assert result.masked == ("us_phone", "email", "employee_id")


def test_a_block_wins_over_a_mask_and_the_text_is_not_masked_first():
    rules = _rules(
        {"name": "email", "action": "mask"},
        {"name": "aws_access_key", "action": "block"},
    )

    result = screen(f"a@example.com {AWS_KEY}", rules, "input")

    assert result.blocked == "aws_access_key"
    assert result.masked == ()


def test_a_pattern_applies_only_on_the_sides_it_names():
    rules = _rules({"name": "email", "action": "mask", "applies_to": "output"})

    assert screen("a@example.com", rules, "input").masked == ()
    assert screen("a@example.com", rules, "output").masked == ("email",)


def test_a_blocked_word_blocks_whole_words_in_any_case_on_either_side():
    rules = _rules(words=("project falcon",))

    for side in ("input", "output"):
        assert screen("About PROJECT Falcon: ship it", rules, side).blocked == BLOCKED_WORDS
    assert screen("project falconry is a hobby", rules, "input").blocked is None


def test_nothing_in_the_rules_changes_nothing():
    result = screen("a@example.com", GuardrailRules(), "input")
    assert (result.text, result.masked, result.blocked) == ("a@example.com", (), None)


def test_the_verdict_names_what_the_guardrails_did():
    assert verdict((), None) is None
    assert verdict(["email", "us_phone", "email"], None) == "masked:email,us_phone"
    assert verdict((), "github_token") == "blocked:github_token"
    assert verdict(["email"], "github_token") == "blocked:github_token"
