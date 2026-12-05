# Artifacts, digests and policies

Phase 1 of the [roadmap](ROADMAP.md). This page is the design; the README
describes a capability as working only once its gate item is ticked.

## Why

A release decision is only as good as its link to the exact thing it approved.
Phase 2 binds every decision to content digests, so Phase 1 first gives every
releasable thing an immutable record and a digest that changes when, and only
when, its content changes. It also moves the approval thresholds out of a
single global settings block into versioned, digested policies. Nothing in
Phase 1 changes what may serve traffic.

## Kinds

| Kind | Content | Canonical form |
|---|---|---|
| `model` | the trained artifact file and its input signature | `{"artifact_sha256": <SHA-256 of the file bytes>, "signature": <signature>}` |
| `prompt` | template (sandboxed Jinja2), system message, variables JSON Schema, output JSON Schema, generation parameters, target route | those fields as canonical JSON |
| `golden_set` | items in three splits (calibration, anchor, eval), label schema, provenance, licence | per split: its items as sorted canonical JSON lines; per set: the split digests plus metadata |
| `policy` | thresholds, comparison margin, approval rules | the validated policy, every default filled in, as canonical JSON |
| `endpoint_config` | serve flags and a weights manifest | canonical JSON; the schema stays minimal until Phase 7 |
| `judge` | judge route, judge prompt digest, rubric, scale, mode | canonical JSON; the schema stays minimal until Phase 5 |

Name, version, description and author are not part of a digest: they identify
or describe content; they are not content.

## Canonical JSON

- keys sorted, no insignificant whitespace, UTF-8
- every string, keys included, in Unicode NFC (Japanese text otherwise hashes
  differently for identical content)
- integral floats written as integers (`1.0` becomes `1`); NaN and infinities
  are refused
- only JSON types; callers convert dates and bytes explicitly

## Digest

`sha256:` followed by the hex SHA-256 of `assay/<kind>/v1` and a newline,
then the canonical bytes. The prefix separates kinds (a policy and a prompt
with the same JSON never share a digest) and versions the canonical form
itself: if its rules ever change, new digests use `v2` and old ones stay
verifiable.

## Storage

One table, `artifacts`: id, kind, name, version, digest, content, metadata,
storage URI, parent digests, author, created. `content` is the exact canonical
JSON the digest covers, kept as text: a JSON column type may reorder keys or
reformat numbers. `(kind, name, version)` is unique and the digest is indexed.

Rows are immutable: the repository (`assay/registry/artifacts.py`) can insert
and read, nothing else. Registering content whose digest equals the newest
version of the same name returns that version instead of creating a duplicate;
metadata, author and parents are not content, so changing only them changes
nothing. Content equal to an older version becomes a new version: going back
is itself an event.

Content too large for a row lives in the artifact store, and the row records
its URI: a model file where training or upload stored it, golden-set items
under a content-addressed key.

SQL added from Phase 1 on is dialect-neutral, ready for Postgres in Phase 8:
standard types, `?` placeholders that the database layer can translate, and no
`AUTOINCREMENT`, `INSERT OR ...`, `PRAGMA` or SQLite date functions. A unit
test enforces this on the new statements.

## Models: the compatibility view

The model registry (local and MLflow backends, stages, approvals) keeps its API
and stays the compatibility view over model versions. Every model version
registered from Phase 1 on also gets a `model` artifact with its digest,
recorded under the registry's own version number as soon as training or upload
registers it. If recording fails, the registration stands, the failure is
logged, and the registry view lists the version as `pending`.

`assay artifacts backfill` digests earlier versions whose files are still
readable, and reports the ones it cannot. `--dry-run` hashes without recording;
`--verify` also re-hashes versions that already have a digest and reports any
whose file or signature has changed since. Such a conflict is never
overwritten, and the command exits non-zero. The backfill only hashes model
files; it never deserialises them.

## Prompts

A prompt version is registered with `POST /api/v1/artifacts/prompt`, or
`assay artifacts register prompt <name> <file>` from YAML or JSON (see
[examples/prompts](../examples/prompts/support-summary.yaml)). Its content:

| Field | Meaning |
|---|---|
| `template`, `system` | Jinja2, in the restricted language below; `system` is optional |
| `variables` | JSON Schema of an object: the variables a render must supply |
| `output_schema` | optional JSON Schema the model's output must satisfy |
| `parameters` | `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`; nothing else |
| `target_route` | the route the prompt is meant for, e.g. `support/summary` |

The digest covers the validated content, with unset options left out so that
adding an optional field later keeps today's digests.

Templates are checked when they are registered, so a template that could not
render never gets a version:

- **Sandbox.** An immutable Jinja2 sandbox with strict undefined variables: a
  template cannot reach Python internals such as `__class__`, cannot change its
  inputs, and a missing variable is an error, never an empty string. Every
  variable a template reads must be declared in its variables schema.
- **A small language.** No globals, calls, macros, `set`, `with`, `include`,
  `import` or `extends`; no `*`, `**` or `%`; no attribute or key starting
  with `_`. Filters are the deterministic ones whose output grows at most
  linearly (`random`, `format`, `center`, `indent`, `wordwrap`, `batch`,
  `slice` and `attr` are not available), so the same variables always render
  the same text.
- **Bounded work.** Loops nest at most two deep and run over at most 1,000
  items, never over a string. A template is at most 32,000 characters and
  reads variables at most 200 times; variables are at most 64 KiB as JSON; the
  rendered text is at most 100,000 characters; `join`, `replace` and `tojson`
  are bounded too.
- **Schemas.** Any JSON Schema dialect `jsonschema` knows, named by `$schema`,
  2020-12 when unnamed; an unknown dialect is refused. `$ref` must stay inside
  the schema: a remote reference could change what the schema means without
  changing its digest.

Rendering (`POST /api/v1/artifacts/prompt/{name}/versions/{version}/render`)
validates the variables against the schema first, in NFC, so either Unicode
form renders the same text. Outputs are checked against the output schema by
`validate_output`; the invoke path applies it from Phase 3.

The sandbox is the security boundary. The limits bound how much work a render
can do, but they are not a wall-clock limit: that arrives in Phase 3, when
rendering moves out of the API process with the invoke path. The YAML prompt
library keeps working, unchanged, for the existing LLM evaluation path.

## Golden sets

Items arrive as JSONL, one split at a time. Strings are NFC-normalised, and a
split's digest covers its sorted canonical lines, so item order does not change
the digest but any changed item does. Provenance and an SPDX licence are
required. Items are stored in the artifact store under
`golden_sets/<name>/<split digest>.jsonl`.

## Policies

A policy is YAML validated by pydantic (`assay/policy/`). The approval gate
reads its thresholds from the active policy instead of the `approval:` settings
block. When no policy has been registered, the gate uses the policy derived
from the profile's `approval:` block, so every existing configuration decides
exactly as before; a test checks that for all four profiles. Every gate
decision records the policy's name, version and digest. Registering a policy
needs the approver role, and every registration is audited.

## API

| Endpoint | Role | Purpose |
|---|---|---|
| `GET /api/v1/artifacts?kind=` | viewer | The newest version of every artifact, every kind side by side; a model version without a digest is listed as `pending` |
| `GET /api/v1/artifacts/{kind}/{name}/versions` | viewer | Versions with digests and parents |
| `GET /api/v1/artifacts/{kind}/{name}/versions/{version}` | viewer | One version, with its canonical content |
| `POST /api/v1/artifacts/{kind}` | engineer (policy: approver) | Register; 201 for a new version, 200 when the content is unchanged; returns the digest. Prompts now; golden sets and policies as they land; judges and endpoint configs with Phases 5 and 7 |
| `POST /api/v1/artifacts/prompt/{name}/versions/{version}/render` | engineer | Render a prompt version without invoking a model |
| `POST /api/v1/policies`, `GET /api/v1/policies/{name}` | approver, viewer | Policies as YAML |

Models are not registered here: training and upload register them, and the
registry view reads them from the model registry. On the command line,
`assay artifacts list [--kind ...]` prints the same view.

## Tests

- Property (Hypothesis): identical content gives the same digest, whatever the
  key order, Unicode normal form or golden-set item order; one changed byte
  gives a different digest, for every kind.
- Unit: canonical JSON rules, repository immutability and idempotency, sandbox
  escapes refused, schema validation, policy defaults preserved for every
  profile, and the dialect guard.
- Integration: endpoints, roles, audit records, and one registry view that
  lists a model version and a prompt version together.

## Deferred

Hallmarks, staleness and routes (Phase 2); output-schema enforcement on invoke
(Phase 3); golden-set leakage checks and holdout rotation (Phase 4); judge
calibration (Phase 5); weights manifests from real endpoint weights (Phase 7);
Postgres (Phase 8).
