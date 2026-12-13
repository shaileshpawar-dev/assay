# Hallmarks and enforcement

Phase 2 of the [roadmap](ROADMAP.md). This page is the design; the README
describes a capability as working only once its gate item is ticked.

## Why

Until Phase 2, what may serve is decided by a version's registry stage. A
stage is a label: anything that can write the registry -- the MLflow UI, a
script, a restored backup -- can move it, and nothing ties it to the evidence
that justified it. Phase 2 replaces the label with a **hallmark**: a signed
decision that one exact artifact, named by its digest, may serve one route at
one stage, under a named policy and named evidence. Routes point at hallmarks,
every serving path checks the hallmark it serves under, and a hallmark stops
counting the moment anything it names changes.

The rule is invariant I1: no hallmark, no traffic. Classic models first, then
prompts.

## Hallmarks

### The record

| Field | Meaning |
|---|---|
| `id` | `hm_` and 32 hex characters |
| `artifact` | kind, name, version and digest of the one artifact it covers |
| `scope` | `route` and `stage`: `staging` or `production` |
| `policy` | name, version, digest and source of the policy it was decided under |
| `evidence` | kind, name, version and digest of every evidence record it relied on |
| `upstream` | prompts only: the endpoint and model the route calls |
| `checks` | every check that ran: name, passed, observed value, threshold, detail |
| `decision` | `granted`, or `forced` for an operator override |
| `requested_by`, `approved_by` | who asked, and the human who approved where the policy required one |
| `issued_at`, `expires_at` | when it was signed, and when it lapses if the policy sets a maximum age |
| `key_id` | the key that signed it |

These fields are the hallmark's body. The signature covers the body; the
status does not, because a status changes and a body never does.

### Statuses

Every request leaves one record, whatever the outcome.

| Status | Meaning | Serves |
|---|---|---|
| `pending` | the checks passed and the policy needs a human, who has not decided yet | no |
| `valid` | signed, and everything it names is unchanged | yes, within its scope |
| `refused` | a check failed, a human rejected it, or the checks failed when re-run at approval | no |
| `stale` | something it names changed after it was issued | no |
| `revoked` | an approver withdrew it | no |
| `superseded` | it was re-issued, and its successor serves in its place | no |

A hallmark moves from `pending` to `valid` or `refused`, and from `valid` to
`stale`, `revoked` or `superseded`; nothing else moves. Every move is an audit
event.

### Signing

- **Algorithm.** Ed25519, from `cryptography`. The signed message is
  `assay/hallmark/v1`, a newline, then the canonical JSON of the body (the
  Phase 1 rules). The prefix keeps a hallmark signature from meaning anything
  else signed with the same key, and versions the format.
- **Key id.** `ed25519:` and the first 16 hex characters of the SHA-256 of the
  raw public key.
- **Private key.** From `ASSAY_RELEASE__SIGNING_KEY` (PKCS#8 PEM, from a secret
  store), else the file at `release.signing_key_path` (default
  `<state_dir>/keys/hallmark-ed25519.pem`), which is generated on first use
  and readable by its owner only, where the operating system supports that.
  It is never printed, logged or returned.
- **Public keys.** Every key that signs writes its public half to the key
  directory's `public/` folder, so any process can verify any hallmark. A key
  from a secret store is trusted the same way, and so is each public key in
  `release.trusted_public_keys`. Verification never trusts a key from the
  database: someone who can write the database must not be able to vouch for
  a key of their own there. `assay keys show` lists the trusted public keys.
  `assay keys rotate` starts signing with a new key, overwrites the old
  private key and keeps its public half trusted, and records a
  `signing_key.rotate` audit event. A key from a secret store is rotated in
  the secret store instead.

A signature proves that a hallmark's body has not changed since a holder of
the key issued it. It is no defence against someone who holds the key -- the
secret store and rotation are -- and it says nothing about whether the
hallmark is still current. That is the dependency check.

### Verification

`GET /api/v1/hallmarks/{id}/verify` and `assay hallmarks verify <id>` check
three things:

1. the signature over the stored body, with the public key its key id names;
2. that the record's columns -- artifact, digest, route, stage -- say what the
   signed body says, so a row edited to point at something else fails;
3. that every dependency still holds (see [Staleness](#staleness)).

A hallmark serves only when all three pass and its status is `valid`.

## Decisions

One decision service (`assay/release/`) issues every hallmark, whatever the
kind:

1. Resolve the policy for the scope. In Phase 2 that is the gate's policy:
   the newest `default`, else the one derived from the profile.
2. Collect the evidence the request names. If the policy requires a kind the
   request did not name, refuse with `evidence_missing` (422).
3. Confirm every evidence record still matches its digest.
4. Run the checks for the artifact's kind and the stage.
5. If the policy needs a human for the stage, store the hallmark as
   `pending`. Approval re-runs steps 1 to 4 (I5).
6. Otherwise sign the hallmark, store it as valid and write its audit event,
   in one transaction.

### Checks

**Models** keep the Phase 1 gate, now reported check by check:

- `staging`: the policy's absolute thresholds on the version's recorded test
  metrics, and clean validation where the policy requires it. Training records
  the validation result on the version (the `validation` tag). A version
  registered before that shows `not recorded`, and is treated as passed: it
  was registered after training, which validates first.
- `production`: the same, plus the comparison with the incumbent on the shared
  holdout (the incumbent named by digest), and a human where
  `approval.require_manual_approval` is set.

**Prompts** get structural checks in Phase 2. Measured quality -- outputs
scored against labels, paired with the incumbent -- is Phase 4.

- `target_route`: the prompt was written for the route it is hallmarked for.
- `golden_set_renders`: every item of the named golden set's `eval` split
  renders inside the Phase 1 sandbox and limits, with the item's `input` as
  the variables.
- `output_schema`: the prompt declares one, where the policy requires it.
- `upstream`: the route's endpoint is configured and names a model. The
  endpoint comes from `invoke.routes`, else `invoke.default_endpoint`.

Every request names its artifact version; the route defaults to the model's
endpoint or the prompt's target route. A model is hallmarked only for its own
endpoint. The checks are recorded in the signed body as they came out, with
what was observed and the threshold.

The policy gains two sections:

```yaml
release:
  on_stale: fallback         # or refuse: what a route does when its hallmark goes stale
  max_age_days: null         # a hallmark lapses this many days after issue; null: never
prompts:
  require_golden_set: true   # a prompt hallmark must name a golden set
  require_output_schema: true
  # evaluation: measured quality against the serving version (docs/evaluation.md)
```

Policies registered in Phase 1 are read with these defaults. Their digests do
not change, since a digest covers the stored record. The profile-derived
policy's digest does change, because its content gains two sections. It is
still the digest that registering the same policy would give.

### Separation of duties (I5)

Where the policy needs a human, the approver must hold the approver role and
must not be the artifact's author: the principal that trained, uploaded or
registered it. A training run records who asked for it as the version's
author; a version whose author is unknown (`system`) has none to exclude. An author approving their own release is refused with
`approver_is_author` (403). Approval re-runs every check, and a check that now
fails refuses the hallmark.

With authentication off, every caller is the same `anonymous` principal, so
nobody can be told apart from the author. A required human approval is then
refused with `approver_unidentified` (403): a policy that needs a human needs
API keys. The development profile's policy needs no human.

### Forced hallmarks

`assay hallmarks force <kind> <name> <version> --reason ...` issues a hallmark
whose decision is `forced`. It is available only from the CLI; there is no API
route. The checks still run and
are recorded as they came out. A reason is required, and the hallmark is
signed, audited and flagged wherever it is shown. This is the blueprint's
"operator force from the CLI", and it replaces `deploy --force`.

## Routes

A route is the name callers use, and it points at hallmarks, never at
artifacts.

| Field | Meaning |
|---|---|
| `name` | for a model, its endpoint (`assay-loan-default`); for a prompt, its target route (`support/summary`) |
| `kind` | `model` or `prompt` |
| `current`, `previous` | the serving hallmark, and the one before it (I9) |
| `traffic` | hallmark and weight pairs that sum to 100 |
| `shadow` | hallmarks scored on mirrored requests, serving nothing |
| `revision` | goes up on every change, so a process can tell its copy is out of date |

Routes move only through promote and rollback. Each move happens in one
transaction with its audit event, which records the actor, the route before
and after, and the hallmark.

- **Promote** moves a route to a valid hallmark whose scope covers it. Live
  strategies (direct, blue-green, canary) need a `production` hallmark;
  `shadow` also accepts a `staging` one (I6).
- **Rollback** returns the route to its previous hallmark if that is still
  valid. Otherwise it uses the newest valid `production` hallmark that was
  once the route's `current`, and if there is none it refuses rather than
  guess. A hallmark that only ever held a canary's share was never trusted
  with all of the traffic, so a rollback never hands it all of it.

**Model routes** keep the deployment manager, with its strategies, jobs and
health gates. A deployment now names the hallmark it rolls out. Every traffic
change a strategy makes is written to the route first, and is refused if any
version in it has no hallmark. The provider that applies the change is wrapped
(`assay/deployment/governed.py`), so no strategy step, rollback or restore can
reach it any other way. Each version in a change is carried by, in order: the
deployment's own hallmark, for its candidate; a hallmark the route already
names for that version; the newest valid hallmark for it. If the provider then
fails to apply the change, the route is written back, with a reason that says
so. A deployment that succeeds settles the route: its hallmark becomes
`current`, and the one before it `previous`.

**Prompt routes** have nothing to load, so each move is one route write,
atomic by construction (`assay/release/promotion.py`):

- `direct` (and `blue_green`, which is the same thing here): all traffic to the
  hallmark; the one it replaces becomes `previous`.
- `canary`: `weight` percent of the traffic to the hallmark (by default the
  first of `deployment.canary_steps`), the rest staying on `current`. Promote
  again with a larger weight, or `direct`, to finish. A weight of 100 is
  `direct`.
- `shadow`: the hallmark receives a copy of every call. It needs live traffic
  to copy, and accepts a `staging` hallmark.

Besides being valid for the route and stage, the hallmark's dependencies must
all still hold when it is promoted -- policy, golden sets, upstream -- so a
route never starts serving under a hallmark the next sweep would find stale.
A refusal is `promotion_refused` (409). A promotion made from an out-of-date
read of the route is `route_conflict` (409). Stepped canaries that advance on
their own arrive with the gateway in Phase 3.

The registry's stages stay as the compatibility view, which the release
controller moves to match. Moving a version up a stage directly is refused
with `alias_direct_move`. A stage moved outside Assay, in the MLflow UI for
example, changes nothing, because nothing serves by stage.

## Enforcement at the serving boundary

Every serving path resolves through the route:

- **Prediction** (`POST /api/v1/models/{name}/predict`, the batch endpoint and
  the legacy `/predict`): the version the router picks must be covered by a
  valid hallmark in the route's traffic. A shadow version must be covered by
  one in the route's shadow set.
- **Pins.** A request pinned to a version (`model_version`) needs a valid
  `production` hallmark for that version on the route. Pins resolve only
  within hallmarks.
- **Registry fallback.** With nothing deployed, the route still falls back to
  the registry's Production version, but only under a valid `production`
  hallmark for the route.
- **Model files.** A model file is loaded only if its bytes hash to the SHA-256
  in its artifact record. A file swapped behind a hallmark is refused before
  it is deserialised.
- **Prompts.** `POST /api/v1/invoke/{route}` and `GET /api/v1/resolve/{route}`;
  see [Invoke](#invoke).

While a rollout moves, the route's `current` hallmark keeps serving: its
traffic is written before the provider applies it, so for a moment the
provider still routes the split it had.

A route with no traffic -- nothing has been deployed under a hallmark yet --
serves only what a valid `production` hallmark covers. A fresh install serves,
because training asks for production hallmarks; a deployment made before
routes existed refuses until it is adopted (see [Upgrading](#upgrading)).

Answers name the hallmark they were served under (`hallmark_id`), and report
its stage as `model_stage`. The registry's stage follows the hallmark, but a
model loaded before a deployment moved its stage would still carry the old
one.

A version with no artifact record still loads, for the holdout comparison.
Nothing serves it: a hallmark needs the record.

Each request checks validity against a cache that holds an answer for at most
`release.cache_seconds` (default 2). The cache is cleared by every change this
process makes, and the route's revision tells other processes to reload.

Refusals:

- `no_valid_hallmark` (409): nothing covers the request.
- `hallmark_stale` (409): the hallmark that covered it went stale, and the
  policy says refuse.

## Staleness

Each hallmark records what it was decided on:

| Dependency | Holds while |
|---|---|
| the artifact | its record still hashes to its digest, and a model's file still hashes to its recorded SHA-256 |
| the policy | the policy in force for the scope has the decision rules of the one the hallmark names |
| each golden set | the newest version of that name is the one the hallmark names |
| the upstream (prompts) | the route still calls the endpoint the hallmark names, and that endpoint still names the same model |
| its age | it is younger than the policy's `max_age_days`, if set |
| judges, load profiles | Phases 5 and 7 |

Golden sets and policies are bound by name: a golden set re-versioned after
evaluation, or a new policy version, means the hallmark's evidence is no
longer the current measure. A policy version that changes only its `gateway`
section (Phase 3: budgets, guardrails, SLOs and the `max_tokens` cap) is not
a new measure: that section governs calls, not decisions, so the hallmark
holds ([gateway.md](gateway.md#policy-slos-budgets-and-guardrails)). The
artifact is bound to its exact version:
registering a new version under a served name changes nothing, because routes
point at hallmarks, not names.

Prompt versions cannot be edited through Assay: an edit is a new version. An
edit made behind Assay's back, to the stored record, breaks the record's
digest, and the hallmark that names it goes stale.

Staleness is detected three ways:

1. Every registration looks up the hallmarks that depend on that name, right
   after the write, in the same process. If that check fails, the
   registration still stands and the sweep repeats it.
2. The serving path re-checks the hallmarks it serves under, within the cache
   window: status, signature, record, expiry and the artifact's digest. A
   record edited behind Assay's back is refused at once.
3. A sweep (`assay release sweep`, and the job runner's heartbeat every
   `release.sweep_seconds`, 60 by default) re-checks every valid hallmark. It
   catches changes made by another process or directly in the database.
   `--dry-run` reports what would change; `--deep` also re-hashes each
   model's file.

What happens next is the `on_stale` setting of the policy in force:

- `fallback`: the route returns to its previous valid hallmark (I9), as a
  rollback by `system`, and that rollback is audited. If no previous hallmark
  is valid, the route refuses. A model route falls back through the
  deployment manager, so the provider routes the restored version too. A
  stale **canary** is withdrawn instead: its share goes back to the route's
  `current` hallmark while that one still serves, and `current` and
  `previous` stay as they were. What the route served before the canary is
  its current hallmark, so it does not roll back past it.
- `refuse`: requests on the route get `hallmark_stale` (409) until a new
  hallmark is promoted.

A refusing route writes a `route.refuse` audit event that says why. A revoked
hallmark's routes react the same way, at once. A stale shadow serves nothing,
so its route does not move; it is just no longer scored.

**A new policy version re-decides before it stales anything.** Every valid
hallmark that names an older version of the policy is decided again under the
new one, from the observations its checks recorded; structural checks are
re-run. There are three outcomes:

- **Re-issued.** Every check passes, and the new policy needs no human approval
  the old hallmark lacked. A successor is signed under the new policy, the old
  hallmark becomes `superseded`, and its routes move to the successor in the
  same transaction.
- **Pending.** The checks pass, but the new policy needs a human the old
  hallmark did not have. A pending successor is opened for an approver,
  meanwhile the old hallmark goes stale and `on_stale` applies.
- **Stale.** A check fails. The old hallmark goes stale and `on_stale` applies.

So tightening the bar stops whatever no longer clears it. Loosening it never
promotes anything, because only hallmarks that were already valid are
re-decided. And no route goes dark just because the policy was edited.
Registering a policy needs the approver role and is audited (Phase 1).

"From the observations its checks recorded" means nothing is measured again. A
model's thresholds are held against the metrics its version recorded. Its
holdout comparison keeps the improvement it showed over the incumbent it was
compared with then, held to the margin the new policy asks for. A policy that
compares on another metric asks a question the record cannot answer, so the
hallmark goes stale and a new one must be requested. A forced hallmark gets no
special treatment: one that fails the new policy goes stale like any other. A
re-issued hallmark lapses `max_age_days` after the original was issued, since
re-issuing does not make its evidence younger.

## Invoke

`POST /api/v1/invoke/{route}`, with `{"variables": {...}}` and an optional
`key` (`assay/release/invoke.py`):

1. Place the call on the route's traffic. The split key -- `key`, else the
   request id (`X-Request-ID`) -- is hashed with the route name to a point in
   [0, 100), and the hallmarks, ordered by id, take consecutive shares of that
   range by weight. One key always lands on the same hallmark while the
   traffic is unchanged, so a user or session id holds one caller on one
   variant; and a canary that grows keeps every caller it already had.
2. Check the hallmark with the release guard, as above.
3. Check that the route still calls the endpoint the hallmark names, serving
   the model it names; if configuration changed, the call is refused with
   `hallmark_stale` rather than sent to an upstream the decision was not made
   on. Check that the prompt version's record still bears the hallmark's
   digest -- the guard's answer may be a couple of seconds old, this is not.
4. Validate the variables and render the version inside the Phase 1 sandbox:
   `prompt_render_failed` (422) before anything is called.
5. Call the endpoint, an OpenAI-compatible `/chat/completions` from
   configuration (`invoke.endpoints`; Ollama or vLLM locally), with the
   version's system prompt and generation parameters. No retries and no
   redirects; a failure is `upstream_failed` (502), naming the endpoint but not
   its URL.
6. Check the output against the version's output schema. Phase 2 reports the
   result -- `valid`, and the `problems` when it is not -- and returns the
   output either way; Phase 3's guardrails act on it.
7. Trace the call (`llm_traces`) with the hallmark, route, variant, digest,
   endpoint and split key, and count it in the LLM metrics.
8. After the answer is sent, mirror the variables to the route's shadow
   hallmarks. Their answers are traced as `shadow`, never returned; a shadow
   that is refused or fails changes nothing for the caller.

The response names the hallmark, its stage, the prompt's name, version and
digest, the endpoint and model, the variant (`primary` or `canary`), the
split point, the output, the token usage (marked `estimated` when the endpoint
reported none), the latency, the cost and the trace id. Endpoints come only
from configuration, never from a request, so the API cannot be pointed at an
arbitrary URL.

`GET /api/v1/resolve/{route}?key=` answers where a key lands and whether that
hallmark would answer now (`serves`, else the refusal's `code` and
`problem`), without rendering or calling anything.

For local runs and tests, `python -m assay.llmops.stub_upstream --port 18089`
serves a stub of the endpoint -- it is not a language model. It answers the
example prompt's schema with a summary cut from the request, echoes plain
text for the model name `stub-text`, and fails with HTTP 500 for `stub-error`.
The test profile points its `stub` endpoint at it. Since Phase 3 it also
streams, and injects faults on purpose ([gateway.md](gateway.md#usage-per-hallmark)).

## Audit chain (I10)

Every audit event now carries `seq`, `prev_hash` and `hash`. The hash is the
SHA-256 of `assay/audit/v1`, a newline, then the canonical JSON of the event's
stored fields, `prev_hash` included. An append holds the database's write
lock, so the sequence has no gaps and no forks.

Release-control events -- hallmarks, routes and policies -- are written in the
same transaction as the change they record, with the state before and after
and the hallmark. If the event cannot be written, the change does not happen.
Other events keep Phase 0's rule that auditing never breaks the caller.

`GET /api/v1/audit/verify` and `assay audit verify` walk the chain and report
the first event that does not match. An edited, deleted or reordered event
breaks the chain. A truncated tail does not, so the chain's head (sequence
and hash) is also written to the structured log, where a log store keeps it
out of the database's reach.

Events written before Phase 2 are chained once, in order, when the database is
upgraded. They are tamper-evident from that moment on, not before.

## Console

The console reads what may serve from hallmarks, as the release guard does.
The registry stage is shown beside them, but decides nothing.

- **Hallmarks** (Govern) lists every hallmark, filtered by status and kind.
  A hallmark's page shows the API's own verification: whether it serves, its
  signature, its record against the signed body, and each dependency as
  decided and as it is now. It also shows the checks and the signed body,
  with approve and reject for a pending hallmark and revoke for a valid one.
  These are the same endpoints and roles as for any caller: approving needs an
  approver who is not the author.
- **Routes** (Serve) shows each route's traffic split and shadows, the
  hallmarks it names and why any of them would not serve, and its history.
  Every route can be rolled back. A prompt route can also be promoted
  (direct, canary at a share, or shadow), and has an invoke playground that
  calls the route as a caller would. "Where does this key land?" asks
  `GET /api/v1/resolve`.
- **Audit** shows the hash chain's verdict and its head hash, whole on copy,
  to compare with the copy the log store kept.
- The Command Center's lifecycle rail, the guided workflow's approval and
  deploy steps, and the model pages' Deploy and Shadow buttons all ask which
  hallmarks a version holds (`GET /api/v1/hallmarks?kind=model&name=…&version=…&status=valid`;
  the dashboard's model section carries the serving version's). A version
  archived in the registry whose production hallmark is still valid can be
  redeployed, since the API accepts it. A Production version with no hallmark
  is not offered.

## Running it locally

`scripts/release_smoke.py` (`make release-smoke`) runs release control
through the documented CLI once a model is deployed, for example after
`make demo-fast`:

1. The model's hallmark verifies.
2. The example prompt and golden set are registered, the prompt gets its
   production hallmark, and its route is promoted.
3. The route is invoked through the stub upstream, and the answer holds to
   the prompt's output schema.
4. An edited prompt gets its own hallmark and goes live as a 20% canary. A
   split key that lands on it is answered by the edited version.
5. The canary's hallmark is revoked. The same key is answered by the first
   version again, and the route's `current` and `previous` are unchanged.
6. The audit chain verifies, and a staleness sweep finds nothing to change.

CI's smoke job runs it after training and deploying. The stub is an echo, not
a language model. For a route that calls a real one, point `invoke.endpoints`
at any OpenAI-compatible server (Ollama, vLLM, LiteLLM).

## API

| Endpoint | Role | Purpose |
|---|---|---|
| `POST /api/v1/hallmarks` | engineer | Request a hallmark for an artifact, route, stage and evidence: 201 valid, 202 pending, 409 `hallmark_refused` with every failed check, 422 `evidence_missing` |
| `GET /api/v1/hallmarks?route=&status=&kind=&name=` | viewer | Hallmarks, newest first |
| `GET /api/v1/hallmarks/{id}` | viewer | One hallmark: its body, signature, status and dependencies |
| `GET /api/v1/hallmarks/{id}/verify` | viewer | Signature, record and every dependency, each with its result |
| `POST /api/v1/hallmarks/{id}/approve`, `.../reject` | approver | A human decision, with a comment; approval re-runs the checks |
| `POST /api/v1/hallmarks/{id}/revoke` | approver | Withdraw a valid hallmark; its routes react as `on_stale` says |
| `GET /api/v1/hallmarks/keys` | viewer | The public keys, for verifying hallmarks outside Assay |
| `GET /api/v1/routes`, `GET /api/v1/routes/{route}` | viewer | Routes, with their hallmarks and history |
| `POST /api/v1/routes/{route}/promote` | engineer | Move a route to a hallmark. A model route: a deployment job (202). A prompt route: `direct`, `canary` with `weight`, or `shadow`, moved at once (200) |
| `POST /api/v1/routes/{route}/rollback` | engineer | Return the route to its previous valid hallmark |
| `GET /api/v1/routes/{route}/usage`, `GET /api/v1/hallmarks/{id}/usage` | viewer | Phase 3: calls, errors, invalid outputs, cost per 1,000 calls and latency per hallmark, over a `window` ([gateway.md](gateway.md#usage-per-hallmark)) |
| `POST /api/v1/routes/{route}/canary`, `.../canary/cancel` | engineer | Phase 3: run a prompt canary in steps held to the policy's SLOs, or stop it ([gateway.md](gateway.md#the-release-controller)): 201; 409 `canary_running` or `promotion_refused`; 404 `canary_not_found` |
| `GET /api/v1/routes/{route}/canaries` | viewer | Phase 3: the release controller's runs on a route, newest first, with the SLOs the running one is judged by |
| `POST /api/v1/invoke/{route}` | engineer | Render the hallmarked prompt and call its upstream: 200 with `valid`; 404 `route_not_found`; 409 `no_valid_hallmark` or `hallmark_stale`; 422 `prompt_render_failed`, or `guardrail_blocked` (Phase 3); 429 `budget_exceeded` with `Retry-After` (Phase 3); 502 `upstream_failed` |
| `GET /api/v1/resolve/{route}?key=` | viewer | Where a split key lands, and whether it would be served |
| `GET /api/v1/audit/verify` | viewer | Verify the audit hash chain |

On the command line: `assay hallmarks list|show|verify|request|revoke`,
`assay hallmarks force` (CLI only), `assay keys show|rotate`,
`assay routes list|show <route> [--history N]`,
`assay routes promote <route> <hallmark> [--strategy] [--weight]` (prompt
routes), `assay routes rollback <route>`, `assay routes invoke <route>
[--vars JSON] [--var name=value] [--key]`, `assay routes resolve <route> <key>`,
`assay routes canary <route> <hallmark> [--steps] [--step-seconds]
[--detach]`, `assay routes canaries <route>` and `assay routes canary-cancel
<route>` (Phase 3), `assay release adopt`,
`assay release sweep [--deep] [--dry-run]` and `assay audit verify`. `assay deploy` takes `--hallmark`; `--force` is gone, and
says how to issue a forced hallmark and deploy under it instead.

Kept, now pointed at hallmarks:

- `POST /api/v1/models/{name}/versions/{v}/approve` requests the hallmark for
  the model's route, or approves the pending one: 200 with a valid hallmark
  (the stage follows it), 202 while it waits for an approver, 409
  `gate_refused` with every failed check.
- `POST /api/v1/models/{name}/versions/{v}/stage` still archives, demotes and
  restores; a move up is `alias_direct_move` and points at `/approve`.
- `POST /api/v1/deployments` promotes under a hallmark: `hallmark_id`, or the
  newest valid one for the version, route and strategy.
- `POST /api/v1/deployments/rollback` is the model route's rollback.

## Upgrading

Deployments made before Phase 2 have no hallmarks, so their endpoints refuse
until they get one. `assay release adopt` decides each serving version under
the policy in force:

- a version that passes gets its hallmark, and its route is written;
- a version that needs a human is left pending for an approver;
- a version that fails is reported, for an operator to retrain or force;
- a version with no artifact record is reported as `no_record`:
  `assay artifacts backfill` adds the records first.

What is serving is the active deployment's traffic and shadow, or, with
nothing deployed, the registry's Production version. A route is written only
once every live version of the model is covered, and a route that is already
written is left alone. `--dry-run` decides without storing or writing
anything, and `--model` limits it to one model. Nothing is forced and nothing
is approved on anyone's behalf; the command exits 1 while anything is left
unresolved.

## Bypass matrix

Every known path to live traffic, and what closes it. Each closed row names
the test in `tests/bypass/test_bypass_matrix.py` that tries the path and shows
it led nowhere; a row still open names the phase that closes it.
`tests/bypass/test_matrix_table.py` checks that this table and those tests
agree: every named test exists, every bypass test is named here, and no row of
a finished phase is left open. CI runs them as their own lane.

| Row | Path to live traffic | Closed by | Phase | Test |
|---|---|---|---|---|
| B01 | Move an alias directly | `alias_direct_move`; nothing serves by stage | 2 | `test_b01_moving_an_alias_directly_is_refused_and_serves_nothing` |
| B02 | Register a new version under a served name | Routes point at hallmarks, not at names | 2 | `test_b02_a_new_version_under_a_served_name_changes_nothing` |
| B03 | Edit the prompt after its hallmark | The record no longer matches its digest, so the hallmark goes stale | 2 | `test_b03_a_prompt_edited_after_its_hallmark_is_refused_and_goes_stale` |
| B04 | Re-version the golden set after evaluation | Golden sets are bound by name, so the hallmark goes stale | 2 | `test_b04_a_golden_set_re_versioned_after_evaluation_stales_the_hallmark` |
| B05 | Swap or update the judge | Judges are bound by name, model and prompt; recalibration is required (I3) | 5 | `test_b05_swapping_the_judges_model_needs_a_new_calibration` |
| B06 | Loosen the policy after the decision | Re-decision under the new policy; policy edits need an approver and are audited | 2 | `test_b06_a_looser_policy_needs_an_approver_and_decides_again` |
| B07 | Call the governed model on the gateway directly | Key scoping | 3 | open |
| B08 | Pin a request to an unhallmarked version | Pins resolve only within hallmarks | 2 | `test_b08_a_pin_to_an_unhallmarked_version_is_refused` |
| B09 | Send live traffic to a staging hallmark | I6 | 2 | `test_b09_a_staging_hallmark_takes_no_live_traffic` |
| B10 | Approve your own release | I5 | 2 | `test_b10_the_author_cannot_approve_their_own_release` |
| B11 | Promote on online evidence alone | I8 | 6 | open |
| B12 | Retraining auto-deploy | Needs a hallmark like any candidate | 2 | `test_b12_retraining_deploys_only_under_a_hallmark` |
| B13 | Operator force from the CLI | Only as an audited forced hallmark, flagged in the console | 2 | `test_b13_an_operator_override_is_only_a_forced_hallmark` |
| B14 | Registry fallback when nothing is deployed | Production-only fallback, under a hallmark | 2 | `test_b14_the_registry_fallback_serves_only_under_a_production_hallmark` |
| B15 | Swap the model file behind a hallmark | The file's hash is checked before it is loaded | 2 | `test_b15_a_model_file_swapped_behind_its_hallmark_is_never_loaded` |
| B16 | Edit a hallmark's record to cover another artifact | Verification compares the record with the signed body | 2 | `test_b16_a_hallmark_record_edited_to_cover_another_artifact_fails` |
| B17 | Add or edit a gateway deployment behind Assay's back | Reconcile restores it, and audits the repair | 3 | `test_b17_a_gateway_deployment_edited_behind_assays_back_is_restored_and_audited` |
| B18 | Grant a key access to governed model groups outside Assay | The scoping check reports it (`gateway.scope_breach`) | 3 | `test_b18_a_key_granted_governed_models_outside_assay_is_reported` |
| B19 | Spend past a route's budget | Refused with `budget_exceeded` until the period resets | 3 | `test_b19_a_route_past_its_budget_is_refused_until_the_period_resets` |
| B20 | Let a canary that breaks its SLOs reach 100% | Withdrawn by the release controller at the step that broke them | 3 | `test_b20_a_canary_that_breaks_its_slos_is_withdrawn_at_the_step_that_broke_them` |
| B21 | Send a secret or a card number upstream in a call | Blocked or masked by the policy's guardrails, and never stored | 3 | `test_b21_a_secret_in_a_call_is_blocked_before_it_is_sent_and_never_stored` |

B15 and B16 are additions to the blueprint's matrix. B17 to B21 are Phase 3's
([gateway.md](gateway.md#bypass-matrix-additions)): paths around the rules a
call is held to, rather than to live traffic itself.

## Tests

- **Unit**: signing (a changed byte, a wrong key, rotation), status moves,
  checks per kind, staleness rules, route resolution, the audit chain (edit,
  delete, reorder).
- **Property**: any change to a signed body fails verification; the split
  serves each hallmark close to its weight, one key always lands on one
  hallmark whatever order the weights are in, and a growing canary keeps every
  caller it had.
- **Integration**: every endpoint above, and every refusal code reachable;
  invoke against a local stub of an OpenAI-compatible server.
- **Bypass matrix**: one named test per closed row, and the table check.
- **End to end**: train, hallmark, promote, predict, tamper, and watch the
  route fall back or refuse.
- **Console**: the release pages read hallmarks, routes and the chain from the
  API, and nothing decides deployability from a registry stage.
- **Smoke**: `scripts/release_smoke.py`, through the CLI, in CI.

## Not in Phase 2

- the LiteLLM gateway: key scoping, stepped canaries for prompts, guardrails
  that act on outputs, and wall-clock limits on rendering (Phase 3)
- paired evaluation and measured prompt quality (Phase 4)
- judges (Phase 5)
- online evidence (Phase 6)
- endpoint configs and performance evidence (Phase 7)
- policies per route: every route decides under the gate's policy until then
