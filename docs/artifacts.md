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
| `golden_set` | items in up to three splits (calibration, anchor, eval), item schema, provenance, licence, languages | per split: its items as sorted canonical JSON lines; per set: the split digests and item counts with the item schema, provenance, licence and languages |
| `policy` | thresholds, comparison margin, approval rules | the validated policy, every default filled in, as canonical JSON (YAML in, canonical JSON stored) |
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

A golden set is the labelled data releases are measured on: items, each a JSON
object holding an input and its labels, in up to three splits.

| Split | Used for |
|---|---|
| `calibration` | calibrating judges against human labels (Phase 5) |
| `anchor` | fixed items that stay the same from release to release |
| `eval` | comparing a candidate with the incumbent (Phase 4) |

| Field | Meaning |
|---|---|
| `item_schema` | JSON Schema of one item (`"type": "object"`); every item is checked against it, under the same rules as a prompt's schemas |
| `provenance` | `source` (required), `method`, `collected`, `notes`: where the items came from and how they were labelled |
| `licence` | an SPDX expression: `MIT`, `CC-BY-4.0`, `MIT OR Apache-2.0`. `NOASSERTION` and `NONE` are refused; data under your own terms is `LicenseRef-<name>` |
| `languages` | optional BCP 47 tags (`en`, `ja`, `pt-BR`), sorted and de-duplicated |
| `splits` | the items of each split present; none may be empty |

A split's digest covers its items as sorted canonical JSON lines (digest
domain `golden_split`), so item order does not change it, while an edited,
added, removed or duplicated item does. The items go to the artifact store at
`golden_sets/<name>/<split digest>.jsonl`, a location the digest determines;
the record holds the split digests and item counts with the fields above, so
the set's digest covers all of them. Every split is checked before any is
stored, and one item that does not fit the schema stops the whole set.

Reading a split re-hashes it, and refuses (409) a split file or a record that
no longer matches its digest. Registering the same set again rewrites its
split files, which repairs a damaged copy.

An item repeated within a split, or shared between two splits, is noted in the
version's metadata (`repeated_items`, `shared_items`) rather than refused:
Phase 4 decides what leakage blocks.

On the command line, a YAML manifest holds the fields above and names one JSON
Lines file per split, relative to the manifest and inside its directory (see
`examples/golden_sets/support-triage/`):

    assay artifacts register golden_set support-triage examples/golden_sets/support-triage/manifest.yaml

Over HTTP, `POST /api/v1/artifacts/golden_set` takes the same fields with the
items inline. A split holds at most 100,000 items and 64 MiB of canonical JSON
lines.

## Policies

A policy is YAML validated by pydantic (`assay/policy/spec.py`), in three
sections -- the blueprint's thresholds, margins and approval rules:

```yaml
thresholds:                  # the absolute bar every candidate must clear
  min_f1: 0.65
  min_roc_auc: 0.75
  min_precision: 0.55        # 0 skips the check
  min_recall: 0.55           # 0 skips the check
  max_inference_latency_ms: 150
  max_drift_score: 0.20
comparison:                  # the margin by which it must beat production
  metric: roc_auc            # higher is better: roc_auc, pr_auc, f1, precision, recall, accuracy
  min_improvement: 0.01
approval:                    # whether the gate runs, and what it needs besides metrics
  gate_enabled: true
  require_clean_validation: true
  require_manual_approval: true
```

Unknown fields and out-of-range values are refused, and so is an empty
policy: omitted fields take their defaults, but a document that states
nothing would let every default stand in for whatever the author meant. The
record holds every field, so its digest says exactly what was meant; the same
policy written as YAML or JSON, in any order, is one version.

**The gate's policy.** In Phase 1 the approval gate decides under the newest
version of the policy named `default` (`assay/policy/active.py`). Until one is
registered it decides under the policy derived from the profile's `approval:`
block, so registering nothing changes nothing: for all four profiles the
derived policy reproduces the block exactly, and a test runs the gate over a
grid of candidates under both and finds every decision, reason and check
identical. The derived policy's digest is the one registering it would give.
Policies under other names can be registered and read, and gate nothing until
Phase 2 resolves a policy per route and stage.

**Every decision names its policy.** Each approval result and comparison
carries a reference to the policy it was decided under -- name, version,
digest, and whether it was `registered`, derived from the `profile`, or given
`explicit`ly by a caller -- and the thresholds it applied. A decision flow
(training, retraining, a manual approval, the gate preview) resolves the
policy once, so its two bars can never come from different versions, and each
gate decision row (schema v4) records the reference and thresholds. A
registered policy whose record no longer matches its digest stops the gate
(409) rather than letting it decide under rules nobody registered.

Registering a policy needs the approver role -- it sets the bar every later
decision is held to -- and every registration is audited. To change the gate,
start from the policy in force:

    assay policies show > default.yaml      # edit, then:
    assay artifacts register policy default default.yaml

`examples/policies/strict.yaml` is the production profile's bar written out.

## API

| Endpoint | Role | Purpose |
|---|---|---|
| `GET /api/v1/artifacts?kind=` | viewer | The newest version of every artifact, every kind side by side; a model version without a digest is listed as `pending` |
| `GET /api/v1/artifacts/{kind}/{name}/versions` | viewer | Versions with digests and parents |
| `GET /api/v1/artifacts/{kind}/{name}/versions/{version}` | viewer | One version, with its canonical content |
| `POST /api/v1/artifacts/{kind}` | engineer (policy: approver) | Register; 201 for a new version, 200 when the content is unchanged; returns the digest. Prompts, golden sets and policies now; judges and endpoint configs with Phases 5 and 7 |
| `POST /api/v1/artifacts/prompt/{name}/versions/{version}/render` | engineer | Render a prompt version without invoking a model |
| `GET /api/v1/artifacts/golden_set/{name}/versions/{version}/splits/{split}?offset=&limit=` | viewer | A split's items, checked against its digest, a page at a time (at most 1,000 items) |
| `GET /api/v1/policies` | viewer | The gate's policy now (registered or derived from the profile), with its thresholds, and the newest version of every policy |
| `GET /api/v1/policies/{name}?version=` | viewer | A policy version with its YAML, and whether the gate decides under it now |
| `POST /api/v1/policies` | approver | Register a policy from YAML; 201 new, 200 unchanged |

Models are not registered here: training and upload register them, and the
registry view reads them from the model registry. On the command line,
`assay artifacts list [--kind ...]` prints the same view; in the console,
**Artifact Registry** (`#/registry`) shows it, with each version's digest,
content and history, a golden set's first items checked against their split
digests, and a policy's YAML with whether the gate decides under it.
**Approvals & Gates** reads its thresholds from `GET /api/v1/policies` -- the
policy in force -- and names the policy of every decision it lists.

## Tests

- Property (Hypothesis): identical content gives the same digest, whatever the
  key order, Unicode normal form or golden-set item order; one changed byte
  gives a different digest, for every kind. A golden set's items in any order
  are the same version, any changed item is a new one, every split reads back
  as the items registered, and a stored split with any byte changed is refused.
- Unit: canonical JSON rules, repository immutability and idempotency, sandbox
  escapes refused, schema validation, policy defaults preserved for every
  profile (the same decision, reason and checks over a grid of candidates),
  each policy field mapped to the gate field of the same meaning, and the
  dialect guard.
- Integration: endpoints, roles, audit records, and one registry view that
  lists a model version and a prompt version together; the console's registry
  page reads `/api/v1/artifacts`, and its Gates page reads the policy in force
  rather than the profile.

## Deferred

Hallmarks, staleness and routes (Phase 2); output-schema enforcement on invoke
(Phase 3); golden-set leakage checks and holdout rotation (Phase 4); judge
calibration (Phase 5); weights manifests from real endpoint weights (Phase 7);
Postgres (Phase 8).
