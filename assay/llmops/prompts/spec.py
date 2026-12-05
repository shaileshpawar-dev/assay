"""Prompt versions as artifacts: typed, sandboxed, content-addressed.

A prompt version is content: a template and an optional system message (both
Jinja2), a JSON Schema its variables must satisfy, an optional JSON Schema its
output must satisfy, generation parameters, and the route it is meant for. Its
digest covers all of it, so one changed character in a template, a schema or a
parameter is a new version. Design: ``docs/artifacts.md``.

Templates are written in a deliberately small language, and every template is
checked when it is registered, so one that could not render is refused before
it gets a version:

* An immutable Jinja2 sandbox with strict undefined variables: a template
  cannot reach Python internals such as ``__class__``, cannot change its
  inputs, and a missing variable is an error, never an empty string.
* No globals, calls, macros, assignments, includes or imports, and no ``*``,
  ``**`` or ``%`` operators. Filters are limited to deterministic ones, so the
  same variables always render the same text.
* Bounded work: loops nest at most two deep and run over at most
  ``MAX_LOOP_ITEMS`` items each, never over a string. Templates, variables and
  the rendered text are size-capped, and so are the filters that can grow text.

The sandbox is the security boundary. The size and loop limits bound the work
of a render; they are not a wall-clock limit, which arrives when rendering
moves out of the API process with the invoke path (Phase 3).

The YAML prompt library (:mod:`assay.llmops.prompts.registry`) is unchanged and
still drives the LLM evaluation path.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Annotated, Any

from jinja2 import StrictUndefined, TemplateError, meta, nodes, pass_eval_context
from jinja2.environment import Template
from jinja2.filters import FILTERS
from jinja2.sandbox import ImmutableSandboxedEnvironment, SecurityError
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from assay.core.digest import CanonicalFormError, canonical_json
from assay.core.exceptions import PromptOutputError, PromptRenderError, PromptSpecError

MAX_TEMPLATE_CHARS = 32_000
MAX_VARIABLES_BYTES = 64 * 1024
MAX_RENDERED_CHARS = 100_000
MAX_LOOP_ITEMS = 1_000
MAX_LOOP_DEPTH = 2
MAX_VARIABLE_REFERENCES = 200
MAX_JSON_INDENT = 8

# A route the prompt is meant for: lower-case segments separated by "/".
ROUTE_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,62}(/[a-z0-9][a-z0-9_-]{0,62}){0,3}$")


# --------------------------------------------------------------------------- #
# The template language
# --------------------------------------------------------------------------- #
# Deterministic filters whose output grows at most linearly with their input.
_PLAIN_FILTERS = frozenset(
    {
        "abs", "capitalize", "count", "d", "default", "dictsort", "e", "escape",
        "first", "float", "forceescape", "groupby", "int", "items", "last",
        "length", "list", "lower", "map", "max", "min", "reject", "rejectattr",
        "reverse", "round", "safe", "select", "selectattr", "sort", "string",
        "striptags", "sum", "title", "trim", "truncate", "unique", "upper",
        "urlencode", "wordcount",
    }
)  # fmt: skip
_join, _replace, _tojson = FILTERS["join"], FILTERS["replace"], FILTERS["tojson"]


def _too_long(what: str, size: int) -> SecurityError:
    return SecurityError(
        f"{what} would produce {size} characters; a prompt renders at most {MAX_RENDERED_CHARS}"
    )


@pass_eval_context
def _guarded_join(eval_ctx: Any, value: Any, d: str = "", attribute: Any = None) -> str:
    items = list(value)
    size = len(str(d)) * max(len(items) - 1, 0)
    if size > MAX_RENDERED_CHARS:
        raise _too_long("join", size)
    return str(_join(eval_ctx, items, d, attribute))


@pass_eval_context
def _guarded_replace(
    eval_ctx: Any, s: Any, old: Any, new: Any, count: int | None = None
) -> str:
    text, old_text, new_text = str(s), str(old), str(new)
    hits = text.count(old_text)
    if count is not None:
        hits = min(hits, max(int(count), 0))
    size = len(text) + hits * (len(new_text) - len(old_text))
    if size > MAX_RENDERED_CHARS:
        raise _too_long("replace", size)
    return str(_replace(eval_ctx, s, old, new, count))


@pass_eval_context
def _guarded_tojson(eval_ctx: Any, value: Any, indent: int | None = None) -> Any:
    if indent is not None and (
        not isinstance(indent, int) or not 0 <= indent <= MAX_JSON_INDENT
    ):
        raise SecurityError(f"tojson indents by at most {MAX_JSON_INDENT}")
    return _tojson(eval_ctx, value, indent)


def _loop_items(value: Any) -> list[Any]:
    """What a ``for`` loop runs over: a list or an object's keys, bounded."""
    if isinstance(value, str | bytes):
        raise SecurityError("a loop runs over a list or an object, never over a string")
    items = list(value)
    if len(items) > MAX_LOOP_ITEMS:
        raise SecurityError(
            f"a loop runs over at most {MAX_LOOP_ITEMS} items, not {len(items)}"
        )
    return items


# Applied to every loop by rewriting the template, never written by an author.
_LOOP_GUARD = "_assay_loop_items"


def _environment() -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment(
        undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True
    )
    env.globals.clear()  # no range, lipsum, cycler, joiner, namespace, dict
    env.filters = {name: FILTERS[name] for name in _PLAIN_FILTERS}
    env.filters.update(join=_guarded_join, replace=_guarded_replace, tojson=_guarded_tojson)
    env.filters[_LOOP_GUARD] = _loop_items
    return env


_ENV = _environment()
AUTHOR_FILTERS = frozenset(name for name in _ENV.filters if name != _LOOP_GUARD)

_ALLOWED_NODES: tuple[type[nodes.Node], ...] = (
    nodes.Template, nodes.Output, nodes.TemplateData, nodes.Const, nodes.Name,
    nodes.Getattr, nodes.Getitem, nodes.Slice, nodes.Filter, nodes.Test,
    nodes.Compare, nodes.Operand, nodes.And, nodes.Or, nodes.Not, nodes.Neg,
    nodes.Pos, nodes.CondExpr, nodes.Concat, nodes.Add, nodes.Sub, nodes.Div,
    nodes.FloorDiv, nodes.List, nodes.Tuple, nodes.Dict, nodes.Pair,
    nodes.Keyword, nodes.If, nodes.For,
)  # fmt: skip

_NODE_NAMES = {
    nodes.Call: "a call",
    nodes.Assign: "{% set %}",
    nodes.AssignBlock: "{% set %}",
    nodes.With: "{% with %}",
    nodes.Macro: "{% macro %}",
    nodes.CallBlock: "{% call %}",
    nodes.FilterBlock: "{% filter %}",
    nodes.Block: "{% block %}",
    nodes.Extends: "{% extends %}",
    nodes.Include: "{% include %}",
    nodes.Import: "{% import %}",
    nodes.FromImport: "{% import %}",
    nodes.Mul: "the * operator",
    nodes.Pow: "the ** operator",
    nodes.Mod: "the % operator",
}

# Names Jinja2 defines itself; a prompt reads only its own variables.
_RESERVED_NAMES = frozenset({"self", "super", "caller", "varargs", "kwargs"})


def _loop_depth(node: nodes.Node, depth: int = 0) -> int:
    deepest = depth
    for child in node.iter_child_nodes():
        deepest = max(deepest, _loop_depth(child, depth + isinstance(child, nodes.For)))
    return deepest


def _problems(ast: nodes.Template) -> list[str]:
    problems: set[str] = set()
    references = 0
    for node in ast.find_all(nodes.Node):
        where = f"line {node.lineno}: "
        if not isinstance(node, _ALLOWED_NODES):
            name = _NODE_NAMES.get(type(node), type(node).__name__)
            problems.add(f"{where}{name} is not allowed in a prompt template")
        elif isinstance(node, nodes.Name) and node.ctx == "load":
            references += 1
            if node.name in _RESERVED_NAMES:
                problems.add(f"{where}{node.name!r} is reserved")
        elif isinstance(node, nodes.Getattr) and node.attr.startswith("_"):
            problems.add(f"{where}attributes starting with '_' are not allowed")
        elif (
            isinstance(node, nodes.Getitem)
            and isinstance(node.arg, nodes.Const)
            and isinstance(node.arg.value, str)
            and node.arg.value.startswith("_")
        ):
            problems.add(f"{where}keys starting with '_' are not allowed")
        elif isinstance(node, nodes.Filter) and node.name not in AUTHOR_FILTERS:
            problems.add(f"{where}the filter {node.name!r} is not available in prompts")
        elif isinstance(node, nodes.Test) and node.name not in _ENV.tests:
            problems.add(f"{where}there is no test named {node.name!r}")
    if _loop_depth(ast) > MAX_LOOP_DEPTH:
        problems.add(f"loops nest at most {MAX_LOOP_DEPTH} deep")
    if references > MAX_VARIABLE_REFERENCES:
        problems.add(f"a template reads variables at most {MAX_VARIABLE_REFERENCES} times")
    return sorted(problems)


def _parse(source: str) -> nodes.Template:
    try:
        return _ENV.parse(source)
    except TemplateError as exc:
        line = getattr(exc, "lineno", None)
        raise ValueError(f"line {line}: {exc}" if line else str(exc)) from None


def template_variables(source: str) -> set[str]:
    """The variables a template reads, after checking it is a legal prompt.

    Raises ValueError naming every problem, which the prompt model reports.
    """
    ast = _parse(source)
    problems = _problems(ast)
    if problems:
        raise ValueError("; ".join(problems))
    return set(meta.find_undeclared_variables(ast))


@lru_cache(maxsize=256)
def _compiled(source: str) -> Template:
    """The template, with every loop rewritten to run through the loop guard."""
    ast = _parse(source)
    if _problems(ast):  # registration refuses these; never compile one anyway
        raise SecurityError("template is not a legal prompt template")
    for loop in ast.find_all(nodes.For):
        loop.iter = nodes.Filter(
            loop.iter, _LOOP_GUARD, [], [], None, None, lineno=loop.lineno
        )
    code = _ENV.compile(ast)
    return _ENV.template_class.from_code(_ENV, code, _ENV.make_globals(None), None)


# --------------------------------------------------------------------------- #
# JSON Schemas
# --------------------------------------------------------------------------- #
_UNKNOWN_DIALECT = object()


def _validator_class(schema: Mapping[str, Any]) -> Any:
    """The validator for ``schema``'s declared dialect, 2020-12 when undeclared.

    An unknown ``$schema`` is refused rather than read as some other dialect.
    """
    cls = validator_for(schema, default=_UNKNOWN_DIALECT)
    if cls is _UNKNOWN_DIALECT:
        if "$schema" in schema:
            raise ValueError(f"unknown JSON Schema dialect {schema['$schema']!r}")
        return Draft202012Validator
    return cls


def _validator(schema: Mapping[str, Any]) -> Any:
    return _validator_class(schema)(schema)


def _check_schema(schema: Mapping[str, Any], field: str) -> None:
    try:
        cls = _validator_class(schema)
    except ValueError as exc:
        raise ValueError(f"{field}: {exc}") from None
    try:
        cls.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"{field} is not a valid JSON Schema: {exc.message}") from None
    # A remote $ref could change what the schema means without changing its
    # digest; a digest must cover everything the schema means.
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, Mapping):
            for key in ("$ref", "$dynamicRef"):
                ref = node.get(key)
                if isinstance(ref, str) and not ref.startswith("#"):
                    raise ValueError(
                        f"{field}: {key} {ref!r} points outside the schema; only "
                        "references within it ('#/...') are allowed"
                    )
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def _errors(validator: Any, value: Any) -> list[str]:
    found = sorted(validator.iter_errors(value), key=lambda e: [str(p) for p in e.path])
    return [
        f"{'/'.join(str(p) for p in error.path) or '(root)'}: {error.message}"
        for error in found[:5]
    ]


# --------------------------------------------------------------------------- #
# The prompt version
# --------------------------------------------------------------------------- #
StopSequence = Annotated[str, Field(min_length=1, max_length=100)]


class GenerationParameters(BaseModel):
    """Sampling parameters, in the names LiteLLM and most providers accept."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1, le=1_000_000)
    stop: list[StopSequence] | None = Field(default=None, max_length=8)
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)


class PromptSpec(BaseModel):
    """One prompt version's content: everything its digest covers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    template: str = Field(min_length=1, max_length=MAX_TEMPLATE_CHARS)
    system: str | None = Field(default=None, min_length=1, max_length=MAX_TEMPLATE_CHARS)
    variables: dict[str, Any] = Field(default_factory=lambda: {"type": "object"})
    output_schema: dict[str, Any] | None = None
    parameters: GenerationParameters = Field(default_factory=GenerationParameters)
    target_route: str

    @field_validator("target_route")
    @classmethod
    def _route(cls, value: str) -> str:
        if not ROUTE_PATTERN.match(value):
            raise ValueError(
                "target_route must be lower-case segments separated by '/', "
                "e.g. 'support/summary'"
            )
        return value

    @field_validator("variables")
    @classmethod
    def _variables_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_schema(value, "variables")
        if value.get("type") != "object":
            raise ValueError('the variables schema must describe an object ("type": "object")')
        return value

    @field_validator("output_schema")
    @classmethod
    def _output_schema(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            _check_schema(value, "output_schema")
        return value

    @model_validator(mode="after")
    def _templates_read_declared_variables(self) -> PromptSpec:
        properties = self.variables.get("properties")
        declared = set(properties) if isinstance(properties, Mapping) else set()
        for field in ("system", "template"):
            source = getattr(self, field)
            if source is None:
                continue
            try:
                used = template_variables(source)
            except ValueError as exc:
                raise ValueError(f"{field}: {exc}") from None
            undeclared = sorted(used - declared)
            if undeclared:
                raise ValueError(
                    f"{field} reads variables the variables schema does not declare: "
                    f"{', '.join(undeclared)}"
                )
        return self

    def content(self) -> dict[str, Any]:
        """The canonical content: the spec, with unset optional fields left out.

        Leaving them out (rather than writing null) keeps today's digests when
        an optional field is added later. Schemas are kept exactly as given.
        """
        data = self.model_dump(mode="json")
        data["parameters"] = {k: v for k, v in data["parameters"].items() if v is not None}
        return {k: v for k, v in data.items() if v is not None}


def parse_prompt(content: Mapping[str, Any]) -> PromptSpec:
    """Validate a prompt version's content, or explain every problem with it."""
    try:
        return PromptSpec.model_validate(dict(content))
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in error['loc']) or 'prompt'}: {error['msg']}"
            for error in exc.errors()
        ]
        raise PromptSpecError(
            "the prompt is not valid: " + "; ".join(problems), problems=problems
        ) from None


class RenderedPrompt(BaseModel):
    system: str | None = None
    prompt: str


def _checked_variables(spec: PromptSpec, variables: Any) -> dict[str, Any]:
    if not isinstance(variables, Mapping):
        raise PromptRenderError("variables must be an object")
    try:
        payload = canonical_json(variables)
    except CanonicalFormError as exc:
        raise PromptRenderError(f"variables must be plain JSON: {exc}") from None
    if len(payload) > MAX_VARIABLES_BYTES:
        raise PromptRenderError(
            f"variables are {len(payload)} bytes as JSON; the limit is {MAX_VARIABLES_BYTES}"
        )
    # The canonical copy: NFC text, so either Unicode form renders the same.
    data: dict[str, Any] = json.loads(payload)
    problems = _errors(_validator(spec.variables), data)
    if problems:
        raise PromptRenderError(
            "variables do not match the prompt's schema: " + "; ".join(problems),
            problems=problems,
        )
    return data


def _render_source(source: str, variables: dict[str, Any]) -> str:
    try:
        template = _compiled(source)
        parts: list[str] = []
        size = 0
        for chunk in template.generate(variables):
            size += len(chunk)
            if size > MAX_RENDERED_CHARS:
                raise _too_long("the template", size)
            parts.append(chunk)
    except SecurityError as exc:
        raise PromptRenderError(f"refused while rendering: {exc}") from None
    except TemplateError as exc:  # UndefinedError: a variable the input lacks
        raise PromptRenderError(f"could not render: {exc}") from None
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise PromptRenderError(f"could not render: {exc}") from None
    return "".join(parts)


def render(spec: PromptSpec, variables: Any) -> RenderedPrompt:
    """Render a prompt version with ``variables``, checked against its schema."""
    data = _checked_variables(spec, variables)
    system = _render_source(spec.system, data) if spec.system is not None else None
    return RenderedPrompt(system=system, prompt=_render_source(spec.template, data))


def validate_output(spec: PromptSpec, output: Any) -> Any:
    """``output`` checked against the version's output schema.

    A string is parsed as JSON first. Without an output schema any text is
    accepted unchanged. The invoke path applies this from Phase 3.
    """
    if spec.output_schema is None:
        return output
    value = output
    if isinstance(output, str):
        try:
            value = json.loads(output)
        except ValueError as exc:
            raise PromptOutputError(f"the output is not JSON: {exc}") from None
    problems = _errors(_validator(spec.output_schema), value)
    if problems:
        raise PromptOutputError(
            "the output does not match the prompt's output schema: " + "; ".join(problems),
            problems=problems,
        )
    return value
