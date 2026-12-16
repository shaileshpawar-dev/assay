"""Canonical forms and content digests.

A digest names content, not a file or a database row: the same content always
gives the same digest, and any change to it gives a different one. Release
decisions (Phase 2) bind to digests, so these rules are part of the platform's
contract. See ``docs/artifacts.md``.

    digest = "sha256:" + hex(SHA-256("assay/<domain>/v1\\n" + canonical bytes))

The ``assay/<domain>/v1`` header separates domains -- a policy and a prompt
with identical JSON never share a digest -- and versions the canonical form
itself, so a future change to these rules can use ``v2`` while every existing
digest stays verifiable.

Canonical JSON: keys sorted, no insignificant whitespace, UTF-8, every string
(keys included) in Unicode NFC, integral floats written as integers, and no
NaN or infinities.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

CANONICAL_VERSION = "v1"
DIGEST_PREFIX = "sha256:"

# Every domain a digest may be computed in: artifact kinds, the parts of an
# artifact that carry a digest of their own, and the audit chain's events.
DOMAINS = frozenset(
    {
        "model",
        "prompt",
        "golden_set",
        "golden_split",
        "policy",
        "endpoint_config",
        "judge",
        "audit",
        "gateway_deployment",
        "prompt_evaluation",
        "hub_import",
    }
)

# Floats at or beyond 2**53 are not all exact integers, so they keep float form.
_EXACT_INTEGER_LIMIT = 2**53


class CanonicalFormError(ValueError):
    """The value has no canonical form (NaN, a non-string key, an unknown type)."""


def canonicalize(value: Any) -> Any:
    """A JSON-ready copy of ``value`` in canonical form.

    Strings and keys become NFC, integral floats become integers, tuples become
    lists. Anything that is not already a JSON type is refused rather than
    guessed at: a date or a byte string has several plausible encodings, and a
    digest must not depend on which one a caller happened to get.
    """
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalFormError("NaN and infinities have no canonical form")
        if value.is_integer() and abs(value) < _EXACT_INTEGER_LIMIT:
            return int(value)
        return value
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalFormError(
                    f"object keys must be strings, not {type(key).__name__}"
                )
            normalized = unicodedata.normalize("NFC", key)
            if normalized in result:
                raise CanonicalFormError(
                    f"two keys become {normalized!r} after Unicode normalisation"
                )
            result[normalized] = canonicalize(item)
        return result
    if isinstance(value, list | tuple):
        return [canonicalize(item) for item in value]
    raise CanonicalFormError(
        f"{type(value).__name__} has no canonical JSON form; convert it explicitly"
    )


def canonical_json(value: Any) -> bytes:
    """The canonical JSON encoding of ``value``, as UTF-8 bytes."""
    return json.dumps(
        canonicalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_jsonl(items: Iterable[Mapping[str, Any]]) -> bytes:
    """Canonical JSON Lines: one canonical object per line, lines sorted.

    Sorting makes the encoding independent of item order -- a golden set is a
    collection, and shuffling it changes nothing a decision depends on -- while
    any change inside an item still changes the bytes. Duplicates are kept.
    """
    lines = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise CanonicalFormError(
                f"item {index} is a {type(item).__name__}; every line must be a JSON object"
            )
        lines.append(canonical_json(item))
    lines.sort()
    return b"".join(line + b"\n" for line in lines)


def digest_bytes(domain: str, payload: bytes) -> str:
    """The digest of canonical ``payload`` in ``domain``."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown digest domain {domain!r}; known: {sorted(DOMAINS)}")
    digest = hashlib.sha256()
    digest.update(f"assay/{domain}/{CANONICAL_VERSION}\n".encode("ascii"))
    digest.update(payload)
    return DIGEST_PREFIX + digest.hexdigest()


def digest_json(domain: str, value: Any) -> str:
    """The digest of ``value``'s canonical JSON in ``domain``."""
    return digest_bytes(domain, canonical_json(value))


def file_sha256(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Hex SHA-256 of a file's raw bytes, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def model_digest(artifact_sha256: str, signature: Mapping[str, Any] | None) -> str:
    """A model version's digest: its file's bytes plus its input signature.

    The file is hashed separately (see :func:`file_sha256`) so a large model is
    streamed once; any changed byte changes ``artifact_sha256`` and therefore
    the digest.
    """
    if len(artifact_sha256) != 64 or any(c not in "0123456789abcdef" for c in artifact_sha256):
        raise ValueError("artifact_sha256 must be a lowercase hex SHA-256")
    return digest_json("model", {"artifact_sha256": artifact_sha256, "signature": signature})


def is_digest(value: str) -> bool:
    """Whether ``value`` looks like a digest this module produces."""
    hexpart = value[len(DIGEST_PREFIX) :]
    return (
        value.startswith(DIGEST_PREFIX)
        and len(hexpart) == 64
        and all(c in "0123456789abcdef" for c in hexpart)
    )


def short(digest: str, length: int = 12) -> str:
    """A digest shortened for display: ``sha256:3f2a9c01b7d4``."""
    return digest[: len(DIGEST_PREFIX) + length]
