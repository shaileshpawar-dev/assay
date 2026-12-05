"""JSON Schema checks shared by artifact kinds (prompts, golden sets).

A schema inside an artifact is part of its content, so it must mean the same
thing wherever and whenever it is read: its dialect is the one it declares (or
2020-12), an unknown dialect is refused rather than guessed, and a ``$ref``
must stay inside the schema -- a remote reference could change what the schema
means without changing the artifact's digest.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for

_UNKNOWN_DIALECT = object()


def validator_class(schema: Mapping[str, Any]) -> Any:
    """The validator for ``schema``'s declared dialect, 2020-12 when undeclared."""
    cls = validator_for(schema, default=_UNKNOWN_DIALECT)
    if cls is _UNKNOWN_DIALECT:
        if "$schema" in schema:
            raise ValueError(f"unknown JSON Schema dialect {schema['$schema']!r}")
        return Draft202012Validator
    return cls


def validator(schema: Mapping[str, Any]) -> Any:
    return validator_class(schema)(schema)


def check_schema(schema: Mapping[str, Any], field: str) -> None:
    """Raise ValueError, naming ``field``, unless ``schema`` is a usable schema."""
    try:
        cls = validator_class(schema)
    except ValueError as exc:
        raise ValueError(f"{field}: {exc}") from None
    try:
        cls.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"{field} is not a valid JSON Schema: {exc.message}") from None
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


def schema_errors(checker: Any, value: Any, limit: int = 5) -> list[str]:
    """Up to ``limit`` readable violations of ``value``, ordered by path."""
    found = sorted(checker.iter_errors(value), key=lambda e: [str(p) for p in e.path])
    return [
        f"{'/'.join(str(p) for p in error.path) or '(root)'}: {error.message}"
        for error in found[:limit]
    ]
