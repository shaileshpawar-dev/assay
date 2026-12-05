"""Prompt templates under generated input (Hypothesis).

Whatever a template says, registration either refuses it with a reason or the
template renders -- or fails with a render error that names the problem. No
template gets past registration and then crashes the renderer some other way.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from assay.core.exceptions import PromptRenderError, PromptSpecError
from assay.llmops.prompts.spec import parse_prompt, render

EXACT = settings(max_examples=300, deadline=None, database=None)

VARIABLES = {"x": "café", "xs": ["b", "a", "c"], "n": 3, "obj": {"k": "v"}}
SCHEMA = {
    "type": "object",
    "properties": {
        "x": {"type": "string"},
        "xs": {"type": "array", "items": {"type": "string"}},
        "n": {"type": "integer"},
        "obj": {"type": "object"},
    },
}

# Pieces of the template language, legal and illegal, to be strung together.
TOKENS = [
    "{{ ", " }}", "{% ", " %}", "{#", "#}", "for ", " in ", "if ", "elif ", "else",
    "endif", "endfor", "set ", "with ", "macro ", "x", "xs", "n", "obj", "obj.k",
    "loop.index", "loop.cycle('a')", "|upper", "|join(', ')", "|length", "|sort",
    "|default('d')", "|tojson", "|random", " is defined", " is string", "not ",
    " and ", " or ", " ~ ", " + ", " * ", " ** ", " % ", "[0]", "['k']", ".__class__",
    "()", "'a'", "1", "range(3)", "self", "\n", " ", "text ", "{{ x }}",
    "{% for i in xs %}", "{% endfor %}", "{% if n > 1 %}", "{% endif %}",
]  # fmt: skip
templates = st.lists(st.sampled_from(TOKENS), min_size=1, max_size=25).map("".join)


@EXACT
@given(templates)
def test_a_template_is_refused_rendered_or_fails_with_a_render_error(template):
    try:
        prompt = parse_prompt(
            {"template": template, "variables": SCHEMA, "target_route": "fuzz"}
        )
    except PromptSpecError:
        return
    try:
        first = render(prompt, VARIABLES)
    except PromptRenderError:
        return
    assert render(prompt, VARIABLES) == first  # and it renders the same every time
