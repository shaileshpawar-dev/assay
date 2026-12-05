"""Prompt versions: the sandboxed template language, schemas and rendering.

The security property under test: a registered template cannot reach Python
internals, change its inputs or read anything but its declared variables, and
the same variables always render the same text (docs/artifacts.md).
"""

from __future__ import annotations

import unicodedata

import pytest

from assay.core.digest import digest_json
from assay.core.exceptions import PromptOutputError, PromptRenderError, PromptSpecError
from assay.llmops.prompts.spec import (
    MAX_LOOP_ITEMS,
    MAX_RENDERED_CHARS,
    MAX_VARIABLE_REFERENCES,
    MAX_VARIABLES_BYTES,
    PromptSpec,
    parse_prompt,
    render,
    validate_output,
)

TICKET = {
    "type": "object",
    "properties": {
        "ticket": {"type": "string", "maxLength": 2000},
        "customer": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["ticket"],
    "additionalProperties": False,
}


def spec(template: str = "Summarise: {{ ticket }}", **fields) -> dict:
    return {
        "template": template,
        "variables": TICKET,
        "target_route": "support/summary",
        **fields,
    }


def refused(template: str, variables: dict | None = None) -> str:
    with pytest.raises(PromptSpecError) as caught:
        parse_prompt(spec(template, variables=variables or TICKET))
    return caught.value.message


def render_text(template: str, variables: dict, schema: dict | None = None) -> str:
    prompt = parse_prompt(
        spec(
            template,
            variables=schema or {"type": "object", "properties": {k: {} for k in variables}},
        )
    )
    return render(prompt, variables).prompt


# --------------------------------------------------------------------------- #
# The content and its digest
# --------------------------------------------------------------------------- #
def test_a_valid_prompt_keeps_its_schemas_and_drops_unset_options():
    prompt = parse_prompt(
        spec(
            system="You triage tickets for {{ customer|default('a customer') }}.",
            parameters={"temperature": 0, "max_tokens": 200},
            output_schema={
                "type": "object",
                "properties": {"priority": {"enum": ["p1", "p2"]}},
            },
        )
    )
    content = prompt.content()
    assert content["parameters"] == {"temperature": 0.0, "max_tokens": 200}
    assert content["variables"] == TICKET
    assert "seed" not in content["parameters"]
    assert set(content) == {
        "template", "system", "variables", "output_schema", "parameters", "target_route",
    }  # fmt: skip


def test_equal_prompts_have_equal_digests_however_they_are_written():
    a = parse_prompt(spec(parameters={"temperature": 0}))
    b = parse_prompt(dict(reversed(list(spec(parameters={"temperature": 0.0}).items()))))
    assert digest_json("prompt", a.content()) == digest_json("prompt", b.content())


def test_one_changed_character_or_parameter_is_different_content():
    base = digest_json("prompt", parse_prompt(spec()).content())
    assert (
        digest_json("prompt", parse_prompt(spec("Summarize: {{ ticket }}")).content()) != base
    )
    tuned = parse_prompt(spec(parameters={"temperature": 0.1})).content()
    assert digest_json("prompt", tuned) != base


# --------------------------------------------------------------------------- #
# The sandbox: refused when registered
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("template", "reason"),
    [
        ("{{ ticket.__class__ }}", "attributes starting with '_'"),
        ("{{ ticket['__class__'] }}", "keys starting with '_'"),
        ("{{ ticket.upper() }}", "a call is not allowed"),
        ("{{ tags.append('x') }}", "a call is not allowed"),
        ("{% set x = ticket %}{{ x }}", "{% set %} is not allowed"),
        ("{% with x = ticket %}{{ x }}{% endwith %}", "{% with %} is not allowed"),
        ("{% macro m() %}x{% endmacro %}", "{% macro %} is not allowed"),
        ("{% include 'other' %}", "{% include %} is not allowed"),
        ("{% import 'other' as o %}", "{% import %} is not allowed"),
        ("{% extends 'base' %}", "{% extends %} is not allowed"),
        ("{{ ticket * 3 }}", "the * operator is not allowed"),
        ("{{ 9 ** 9 }}", "the ** operator is not allowed"),
        ("{{ '%s' % ticket }}", "the % operator is not allowed"),
        ("{{ self }}", "'self' is reserved"),
        ("{{ ticket|random }}", "'random' is not available"),
        ("{{ ticket|attr('upper') }}", "'attr' is not available"),
        ("{{ ticket|center(80) }}", "'center' is not available"),
        ("{{ ticket|format(1) }}", "'format' is not available"),
        ("{% if ticket is nonsense %}x{% endif %}", "no test named 'nonsense'"),
    ],
)
def test_templates_outside_the_prompt_language_are_refused(template, reason):
    assert reason in refused(template)


def test_globals_do_not_exist_so_reading_one_is_an_undeclared_variable():
    for name in ("range", "lipsum", "cycler", "joiner", "namespace", "dict", "config"):
        assert f"does not declare: {name}" in refused("{{ " + name + " }}")


def test_every_variable_a_template_reads_must_be_declared():
    message = refused("{{ ticket }} for {{ account_id }}")
    assert (
        "template reads variables the variables schema does not declare: account_id" in message
    )


def test_loops_nest_at_most_two_deep():
    two = "{% for a in tags %}{% for b in tags %}{{ a }}{{ b }}{% endfor %}{% endfor %}"
    parse_prompt(spec(two))
    three = (
        "{% for a in tags %}{% for b in tags %}{% for c in tags %}x"
        "{% endfor %}{% endfor %}{% endfor %}"
    )
    assert "loops nest at most 2 deep" in refused(three)


def test_a_template_reads_variables_a_bounded_number_of_times():
    template = " ".join(["{{ ticket }}"] * (MAX_VARIABLE_REFERENCES + 1))
    assert f"at most {MAX_VARIABLE_REFERENCES} times" in refused(template)


def test_a_syntax_error_names_its_line():
    assert "line 2" in refused("ok\n{% if ticket %}unclosed")


def test_the_system_message_follows_the_same_rules():
    with pytest.raises(PromptSpecError, match="system: line 1: a call"):
        parse_prompt(spec(system="{{ ticket.lower() }}"))


# --------------------------------------------------------------------------- #
# The sandbox: refused while rendering
# --------------------------------------------------------------------------- #
def test_a_key_chosen_at_render_time_cannot_reach_internals():
    schema = {"type": "object", "properties": {"data": {}, "key": {"type": "string"}}}
    prompt = parse_prompt(spec("{{ data[key] }}", variables=schema))
    with pytest.raises(PromptRenderError, match="unsafe"):
        render(prompt, {"data": {"a": 1}, "key": "__class__"})
    assert render(prompt, {"data": {"a": 1}, "key": "a"}).prompt == "1"


def test_a_missing_variable_is_an_error_never_an_empty_string():
    prompt = parse_prompt(spec("{{ ticket }} for {{ customer }}"))
    with pytest.raises(PromptRenderError, match="customer"):
        render(prompt, {"ticket": "printer on fire"})


def test_an_optional_variable_can_have_a_default():
    prompt = parse_prompt(spec("{{ ticket }} for {{ customer|default('someone') }}"))
    assert render(prompt, {"ticket": "t"}).prompt == "t for someone"


def test_a_loop_never_runs_over_a_string():
    with pytest.raises(PromptRenderError, match="never over a string"):
        render_text("{% for c in text %}{{ c }}{% endfor %}", {"text": "abc"})


def test_a_loop_runs_over_a_bounded_number_of_items():
    items = list(range(MAX_LOOP_ITEMS + 1))
    with pytest.raises(PromptRenderError, match=f"at most {MAX_LOOP_ITEMS} items"):
        render_text("{% for i in items %}.{% endfor %}", {"items": items})
    assert render_text("{% for i in items %}.{% endfor %}", {"items": items[:-1]}) == (
        "." * MAX_LOOP_ITEMS
    )


def test_the_rendered_text_is_capped():
    # A small input (2 KB) that a nested loop turns into 180,000 characters.
    variables = {"rows": ["ab"] * 300}
    template = "{% for a in rows %}{% for b in rows %}{{ b }}{% endfor %}{% endfor %}"
    with pytest.raises(PromptRenderError, match=f"at most {MAX_RENDERED_CHARS}"):
        render_text(template, variables)


@pytest.mark.parametrize(
    ("template", "variables"),
    [
        ("{{ items|join(sep) }}", {"items": ["a"] * 900, "sep": "-" * 200}),
        ("{{ text|replace('', filler) }}", {"text": "a" * 1000, "filler": "b" * 200}),
        ("{{ items|tojson(indent=64) }}", {"items": [1, 2]}),
    ],
)
def test_filters_that_can_grow_text_are_bounded(template, variables):
    with pytest.raises(PromptRenderError, match="refused while rendering"):
        render_text(template, variables)


# --------------------------------------------------------------------------- #
# Variables
# --------------------------------------------------------------------------- #
def test_variables_are_checked_against_the_schema_first():
    prompt = parse_prompt(spec())
    with pytest.raises(PromptRenderError, match="ticket: 5 is not of type 'string'"):
        render(prompt, {"ticket": 5})
    with pytest.raises(PromptRenderError, match="Additional properties"):
        render(prompt, {"ticket": "t", "extra": 1})


def test_variables_must_be_plain_json_and_bounded():
    prompt = parse_prompt(
        spec("{{ ticket }}", variables={"type": "object", "properties": {"ticket": {}}})
    )
    with pytest.raises(PromptRenderError, match="plain JSON"):
        render(prompt, {"ticket": {1, 2}})
    with pytest.raises(PromptRenderError, match=f"limit is {MAX_VARIABLES_BYTES}"):
        render(prompt, {"ticket": "x" * MAX_VARIABLES_BYTES})


def test_rendering_is_deterministic_and_unicode_form_independent():
    prompt = parse_prompt(
        spec(
            "{{ ticket|upper }} ({{ tags|sort|join(', ') }})",
            system="Customer: {{ customer }}",
        )
    )
    composed = {"ticket": "café", "customer": "Ōta", "tags": ["b", "a"]}
    decomposed = {
        k: unicodedata.normalize("NFD", v) if isinstance(v, str) else v
        for k, v in composed.items()
    }
    first = render(prompt, composed)
    assert first == render(prompt, composed) == render(prompt, decomposed)
    assert first.prompt == "CAFÉ (a, b)"
    assert first.system == "Customer: Ōta"


# --------------------------------------------------------------------------- #
# Schemas, routes and parameters
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"variables": {"type": "objekt"}}, "variables is not a valid JSON Schema"),
        ({"variables": {"type": "string"}}, 'must describe an object ("type": "object")'),
        ({"output_schema": {"type": 5}}, "output_schema is not a valid JSON Schema"),
        (
            {"output_schema": {"$ref": "https://example.com/schema.json"}},
            "points outside the schema",
        ),
        (
            {"output_schema": {"$schema": "https://example.com/dialect"}},
            "unknown JSON Schema dialect",
        ),
        ({"target_route": "Support Summary"}, "target_route must be lower-case segments"),
        ({"parameters": {"temperature": 3}}, "temperature"),
        ({"parameters": {"temprature": 0.2}}, "Extra inputs are not permitted"),
        ({"extra_field": 1}, "Extra inputs are not permitted"),
    ],
)
def test_malformed_prompts_are_refused_with_the_reason(fields, reason):
    with pytest.raises(PromptSpecError) as caught:
        parse_prompt(spec(**fields))
    assert reason in caught.value.message


def test_local_references_and_older_dialects_are_accepted():
    output = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "definitions": {"p": {"enum": ["p1", "p2"]}},
        "type": "object",
        "properties": {"priority": {"$ref": "#/definitions/p"}},
    }
    prompt = parse_prompt(spec(output_schema=output))
    assert validate_output(prompt, '{"priority": "p1"}') == {"priority": "p1"}
    with pytest.raises(PromptOutputError, match="priority"):
        validate_output(prompt, {"priority": "p9"})


def test_output_is_checked_against_the_output_schema():
    prompt = parse_prompt(spec(output_schema={"type": "object", "required": ["summary"]}))
    assert validate_output(prompt, {"summary": "ok"}) == {"summary": "ok"}
    with pytest.raises(PromptOutputError, match="not JSON"):
        validate_output(prompt, "plain words")
    with pytest.raises(PromptOutputError, match="'summary' is a required property"):
        validate_output(prompt, "{}")
    free_text = parse_prompt(spec())
    assert validate_output(free_text, "plain words") == "plain words"


def test_the_spec_is_frozen():
    prompt = PromptSpec.model_validate(spec())
    with pytest.raises(Exception):  # noqa: B017 - pydantic raises ValidationError
        prompt.template = "changed"  # type: ignore[misc]


def test_the_example_prompt_is_a_valid_prompt_that_renders():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[2]
    content = yaml.safe_load(
        (root / "examples/prompts/support-summary.yaml").read_text("utf-8")
    )
    prompt = parse_prompt(content)

    rendered = render(prompt, {"ticket_text": "Printer on fire", "customer_tier": "pro"})
    assert "Customer tier: pro" in rendered.prompt
    assert rendered.prompt.endswith("Printer on fire")
    assert "Customer tier" not in render(prompt, {"ticket_text": "Printer on fire"}).prompt
    assert validate_output(prompt, {"summary": "Printer fire", "priority": "p1"})


def test_a_variable_named_like_a_jinja_global_never_falls_back_to_it():
    schema = {"type": "object", "properties": {"lipsum": {"type": "string"}}}
    prompt = parse_prompt(spec("{{ lipsum }}", variables=schema))
    with pytest.raises(PromptRenderError, match="lipsum"):
        render(prompt, {})  # omitted: an error, never Jinja2's lorem-ipsum generator
