# Governed gateway

Phase 3 of the [roadmap](ROADMAP.md). This page is the design; the README
describes a capability as working only once its gate item is ticked.

## Why

Phase 2 made every prompt call answerable to a hallmark, but three things are
still missing:

- A canary moves only when someone promotes it again. Nothing watches the
  canary's own calls, and nothing takes it out when they go wrong.
- Nothing caps what a route spends, and nothing stops a call carrying a
  secret or a card number to the upstream.
- The upstream is a plain OpenAI-compatible URL. Anyone who can reach it can
  call the model with their own prompt, and Assay never sees the call.

Phase 3 puts a **gateway** between Assay and the upstream models and lets
Assay drive it. LiteLLM is the production data plane. A local adapter does
the same job without it, so the phase runs and is tested on one machine.

## The shape

```
caller ──► Assay invoke ──► gateway adapter ──► upstream model
            │  split, guard,      │  direct: Assay enforces
            │  render, check      │  litellm: LiteLLM enforces,
            │                     │  under deployments Assay writes
            ▼                     ▼
         trace per call ◄─── cost, latency, TTFT, guardrail verdict
            │
            ▼
   release controller: canary steps, SLO checks, withdraw or settle
```

Assay stays the control plane. Routes, hallmarks and policies decide what
serves; the gateway carries calls and enforces limits. Nothing the gateway
holds is ever read back as a decision.

### The split stays in Assay

A prompt canary is two prompt *versions*, and each renders different
messages. LiteLLM's weighted routing picks a deployment after the messages
are written, so it cannot choose between versions. Assay therefore keeps
placing each call by its split key, as in Phase 2: one key lands on one
hallmark for as long as the traffic stays the same, and the release guard
authorises that hallmark before anything is rendered.

The gateway carries **one deployment per hallmark** a route names, in a
model group of its own (`assay/<route>/<hallmark id>`). The route's weight is
recorded on it (`model_info.assay_weight`), so the gateway's own views show
the split, but the gateway does not apply it. This refines the blueprint's
"weighted deployments for canaries": weights that LiteLLM applied would pick
an upstream for messages already rendered from one version, and the other
version's callers would get the wrong prompt.

For the same reason a prompt **shadow** stays in Assay. LiteLLM's
`silent_model` mirrors the same messages to another model; a shadow prompt
version has different messages. Assay renders and sends them itself after the
caller has its answer, as in Phase 2, through the shadow hallmark's own
deployment, so the shadow's spend is recorded under its own hallmark.
`silent_model` becomes the shadow mechanism when endpoint configurations get
their own routes (Phase 7), where only the model changes.

## Adapters

`gateway.adapter` chooses one:

| | `direct` (default) | `litellm` |
|---|---|---|
| Calls | The endpoint in `invoke.endpoints`, as in Phase 2 | The LiteLLM proxy, with Assay's service key, to the hallmark's own model group |
| Deployments | None | One per hallmark a route names, written and removed by the controller |
| Budgets | Assay sums the route's cost per window and refuses | Assay's own check first, then a tag budget per route, rendered from the policy |
| Guardrails | Assay's built-in checks, in process | Assay's own checks first, then LiteLLM's built-in content filter, rendered from the policy |
| Key scoping | The upstream should be reachable only from Assay (network placement) | Governed groups only with Assay's service key; other keys are checked |
| Cost | Assay's price table | LiteLLM's `x-litellm-response-cost` when present, else Assay's table |

Both adapters answer the same contract, and the gate items for the
canary and for cost per 1,000 calls hold on both. The key-scoping gate item is
a `litellm` item: it is about keys the gateway issues.

**The contract** (`assay/gateway/contract.py`). Invoke hands the adapter a
call it has already decided: the endpoint the hallmark names, the prompt as
it is sent (masked where the guardrails mask), the version's generation
parameters with `max_tokens` held to the cap, the hallmark's id, the route,
the variant and the prompt digest. The adapter answers with the whole reply:
its text, its usage (as reported, or estimated and marked as such), the
model, the latency and, where the answer streamed, the time to its first
token -- and, where the gateway says, the call's cost, the deployment that
answered and the gateway's id for the call. An adapter decides nothing:
placement, the release guard, the budget, the guardrails, the output check
and the trace all stay in invoke, and the trace names the adapter's provider.
Both adapters speak the OpenAI chat-completions wire format
(`assay/gateway/wire.py`), so they send the same request and read the same
answer. `gateway.adapter` (`ASSAY_GATEWAY__ADAPTER`) picks the adapter.

Under `direct`, Assay checks the budget and guardrails at its own invoke
boundary, as the release guard checks hallmarks. It routes nothing, balances
nothing and issues no keys, so it is not a second gateway: the roadmap leaves
a home-grown gateway out of scope, and LiteLLM is the gateway.

**The `litellm` adapter** (`assay/gateway/litellm.py`) is configured under
`gateway.litellm`: the proxy's `base_url`, Assay's `service_key` and the
`master_key` (both only from the environment, as
`ASSAY_GATEWAY__LITELLM__SERVICE_KEY` and `..._MASTER_KEY`), the
`access_group`, and the `guardrail_name` the proxy's content filter is
installed under. Without a service key it refuses to start
(`configuration_error`). A call's timeout and whether it streams stay the
hallmark's endpoint's. Assay's own budget and guardrail checks still run
first, so the gateway's limits are a second line; its refusals mean what
Assay's own do:

| The gateway answers | Assay raises |
|---|---|
| A spent tag budget (`budget_exceeded`) | `budget_exceeded` (429), `Retry-After` as the gateway gives it, else 60 s; not traced, like Assay's own |
| A content-filter block (`Content blocked: ...`) | `guardrail_blocked` (422), naming the pattern only, traced as blocked on side `gateway` |
| 403 for the hallmark's group | `upstream_failed`: no deployment for the hallmark, or the service key cannot reach the group |
| 401 | `upstream_failed`: the service key is not accepted |
| Not reachable at all | `upstream_unavailable` (502) |

The gateway's own error message is never passed on: it can name the key,
and a block's can carry the text it matched. A trace of a call through the
gateway records `gateway_deployment` and `gateway_call_id`, and
`cost_source: gateway` when the cost is the gateway's
(`x-litellm-response-cost`, which a streamed answer does not carry).

## Usage per hallmark

Every call is already traced with its hallmark, route, prompt digest,
latency, tokens and cost (Phase 2). Phase 3 aggregates the traces per
hallmark over a window:

| Figure | From |
|---|---|
| calls, errors, error rate | trace status; shadows are counted apart |
| invalid outputs | the output-schema check |
| cost, **cost per 1,000 calls** | per-call cost |
| latency p50 and p95 | per-call latency |
| TTFT p50 and p95 | time to the first streamed token, when the call streams |
| guardrail blocks and masks | the guardrail verdict on the call |

`GET /api/v1/hallmarks/{id}/usage?window=…` and
`GET /api/v1/routes/{route}/usage?window=…` serve them; `assay hallmarks
usage <id>` and `assay routes usage <route>` print them; the Hallmarks and
Routes pages show them for prompts. Under `litellm`, the trace also records
the deployment that served the call (`x-litellm-model-id`) and LiteLLM's call
id, so a trace can be matched with LiteLLM's spend log.

- **The window** is a count of minutes, hours or days (`30m`, `24h`, `7d`),
  from one minute to 90 days; `24h` by default. Anything else is refused with
  `invalid_window`.
- **The rates.** The error rate is over every live call; the invalid-output
  rate is over the answers that were checked, since a failed call has no
  output to check and a blocked one is never checked. Cost per 1,000 calls
  counts failed and blocked calls too. A hallmark with no calls has no
  rates, rather than rates of zero.
- **Guardrails.** `blocked` counts the calls the policy's guardrails blocked,
  and `masked` those they masked part of. A blocked call is not an error: it
  is counted apart (see [Policy](#policy-slos-budgets-and-guardrails)).
- **Percentiles** are by nearest rank, over the calls that answered.
- **A route's usage** covers every hallmark the route names, and every one
  that served on it in the window but is no longer named (`former`): a
  withdrawn canary's calls still count on the route. All rows share one
  window.
- **Older traces.** Phase 2 kept the hallmark, route, variant and output
  check in each trace's metadata. They are now columns, indexed by hallmark
  and by route, and the schema migration fills them from the metadata of the
  traces already written.

**TTFT.** Invoke streams from the upstream (`stream: true`, with
`stream_options.include_usage` for the token counts) and records the time to
the first content chunk, then assembles the whole answer before the output
check. The caller still gets one answer; streaming to the caller is not in
this phase. An upstream that does not stream is set `stream: false` in
`invoke.endpoints` and called without it, and TTFT is then not recorded
rather than guessed; so is an upstream that answers in one piece although
asked to stream. The setting is not part of what a hallmark binds: it
changes how an answer arrives, not which model gives it.

- An answer is complete only once the stream says so, with a finish reason
  or `[DONE]`. A stream cut short, an event that is not JSON, or an error
  sent mid-stream is `upstream_failed`, never half an answer.
- The endpoint's `timeout_seconds` bounds the whole answer, not only each
  read, so a stream that trickles cannot hold a call open.
- Usage comes from the stream's usage chunk. Without one, the tokens are
  estimated and marked `estimated`, as in Phase 2.
- TTFT is also exported as `assay_llm_time_to_first_token_seconds`.

Every call names its hallmark to the upstream in an `X-Assay-Hallmark`
header, so the upstream's own logs can tell one hallmark's calls from
another's.

**The stub upstream** (`python -m assay.llmops.stub_upstream`) streams the
way OpenAI-compatible servers do, and injects faults into the calls it
matches, by hallmark (the header) or by text in the messages: errors at a set
rate, deterministically (0.5 fails every second call), a delay before the
answer or between chunks, token counts scaled up (so cost rises), or an
answer that misses the output schema. Tests set them in-process
(`stub.inject(...)`); a running stub takes them over HTTP:
`PUT /stub/faults` with a list, `GET` to list them, `DELETE` to clear them.
This is how a canary is made to breach its SLOs on purpose. The stub is not
a language model.

## The release controller

A prompt canary can now be run by Assay, in steps, each held to the policy's
SLOs:

```
assay routes canary support/summary hm_… --steps 10,50,100 --step-seconds 300
```

**It runs on a tick, not as a job.** Each API process has one job worker,
and `jobs.max_running` is 1 by default: a canary that slept through its steps
as a job would hold that slot for its whole length, and no training or
deployment could start meanwhile. A run is a row instead (`canary_runs`), and
the job runner's heartbeat (every `jobs.heartbeat_seconds`, 10 s by default)
advances every running run by one short judgement. Each judgement is one
database transaction, so the ticks of two processes take turns; and at most
one run per route can be running, which a partial unique index enforces, not
just the code. The CLI's foreground mode judges too, as it waits; the ticks
and the CLI take turns the same way.

A run starts only on a route that a current hallmark serves, and that no
other hallmark shares (the canary itself may hold a share already, from a run
stopped where it stood); the canary must be able to take live traffic there
(a valid production hallmark for the route, whose dependencies hold). The
shares rise, end at 100% (added when they stop short of it), and number at
most ten, 100% included. At each step the controller:

1. writes the route's traffic (`{current: 100 - share, canary: share}`) as an
   ordinary audited route write, with the revision it last wrote as the
   expected one. A route moved by anyone else -- a promote, a rollback, the
   stale sweep -- ends the run **interrupted**, and the route is left as that
   move left it: the controller never overwrites someone else's write;
2. collects the canary's own live calls since the step started (shadow calls
   answer nobody, and do not count);
3. holds them to the policy's `gateway.slo` (below), read again at every
   judgement, so a change to the policy applies from the next tick. Once the
   step has `min_calls_per_step` calls, a breach **withdraws** the canary at
   once, even before the step's time is up: its share goes back to the
   current hallmark, and the SLO that broke is recorded with the figures, in
   the route's history and the audit log;
4. when the step's time is up and it held, asks the promotion check again --
   the canary may have been revoked, or a dependency may have changed -- and
   moves to the next share. After the last step the canary becomes the
   route's `current` hallmark, and the one before it `previous`: the run has
   **settled**.

Fewer calls than `min_calls_per_step` cannot prove anything either way. The
step waits up to its time again for them, then the run ends **inconclusive**,
and the route keeps the canary's share: the run says how many calls came, so
the operator can promote, roll back or run again with longer steps.

| Run status | What happened | The route |
|---|---|---|
| `running` | A step is in progress | The step's split |
| `settled` | Every step held | The canary is `current` |
| `withdrawn` | A step broke the SLOs, or the canary can no longer serve | The current hallmark takes all of it again |
| `inconclusive` | Too few calls in twice a step's time | As the step left it |
| `interrupted` | Someone else moved the route | As they left it |
| `cancelled` | An operator stopped the run | As the step left it |
| `failed` | An unexpected error | Left as it stood |

Every route write names the run (`controller` in the audit detail) and is
made in the name of whoever started it; the run's own events are audited as
`canary.started` and `canary.<status>`. Each step keeps its figures -- calls,
errors, invalid outputs, cost per 1,000 calls, p95 latency -- and its
breaches, so a finished run shows what each step saw.

- **API**: `POST /api/v1/routes/{route}/canary` starts a run (201;
  `hallmark_id`, optional `steps`, `step_seconds` and `reason`; the
  deployment settings' `canary_steps` and `canary_step_seconds` by default)
  and writes its first step at once. `POST /api/v1/routes/{route}/canary/cancel`
  stops it. `GET /api/v1/routes/{route}/canaries` lists the runs, newest
  first, with `slo`: what the running canary is judged by now. A second run
  on the same route is refused with `canary_running` (409); a cancel with
  nothing running with `canary_not_found` (404). A model route's canary is a
  deployment, with its own steps and health gates (`promote` with strategy
  `canary`), and is refused here.
- **CLI**: `assay routes canary <route> <hallmark>` starts a run and follows
  it, printing each step's judgement, and exits 0 when it settles, 3
  otherwise; Ctrl-C cancels it. `--detach` leaves it to the API's heartbeat.
  `assay routes canaries <route>` lists the runs; `assay routes
  canary-cancel <route>` stops one.
- **Console**: a prompt route's page has a Release controller card: the step,
  its share, the calls it has against the calls a judgement needs, the time
  left and the SLOs, the steps so far, every earlier run, and Run and Stop
  buttons.

An **injected breach** is how the gate is tested: the stub upstream can fail
a share of calls, slow them, inflate their token counts, or break their
output, for the calls of one hallmark (named in the `X-Assay-Hallmark`
header) or of a prompt whose text carries a marker. Only the canary's calls
match, so only the canary breaks.

## Policy: SLOs, budgets and guardrails

The policy gains a `gateway` section:

```yaml
gateway:
  slo:                       # what a canary's calls must hold at every step
    max_error_rate: 0.05
    max_invalid_output_rate: 0.10
    max_cost_per_1k_usd: null   # null: not checked
    max_p95_latency_ms: null
    min_calls_per_step: 20
  budget:                    # per route
    max_usd: null            # null: no budget
    period: day              # day, week or month, in UTC
  max_tokens: null           # a cap on every call's max_tokens
  guardrails:
    patterns:                # built in, no external service
      - {name: email, action: mask, applies_to: input}
      - {name: aws_access_key, action: block, applies_to: [input, output]}
      - {regex: "EMP-[0-9]{6}", name: employee_id, action: mask, applies_to: input}
    blocked_words: []
```

**A section added later does not move existing digests.** A policy's digest
covers its content with defaults filled in. The `gateway` section is left out
of that content while every field in it holds its default, so every Phase 2
policy keeps its digest and no hallmark is decided again on upgrade. A test
pins the digest of every profile's derived policy, and of the example policy.

**It governs calls, not decisions.** A hallmark is bound to the policy in
force (Phase 2), so without more, any new policy version would decide every
hallmark again: a budget edit would supersede every hallmark on every route,
and restart their usage under new ids. A hallmark is therefore bound to the
policy's *decision digest*: the digest of its content without the `gateway`
section. The policy check holds when the full digests match, or when the
decision digests do. For a registered policy, the hallmark's decision digest
is read back from the record it names, which must still bear the digest the
hallmark recorded; a policy derived from a profile has no gateway section,
so its digest is its decision digest. The section in force is read on every
call, so a change applies from the next call, and stales nothing.
`GET /api/v1/policies` shows the section in force, defaults filled in, with
the decision digest; so does the Gates page.

**Budgets.** Under `direct`, a call is refused with `budget_exceeded` (429,
with `Retry-After` until the period resets) once the route's cost in the
current period reaches `max_usd`. The period is in UTC: a day from midnight,
a week from Monday, a month from the 1st. Shadows count against the route's
budget, since they cost the same, and a shadow past it is not called. A
refused call is not traced: nothing was called. The budget is checked before
each call, not reserved, so calls that start together can each start under
it, and a route can end over it by what those calls cost. A route's usage
(`GET /api/v1/routes/{route}/usage`, `assay routes usage`, the Routes page)
shows what it has spent of its budget and when the period resets. Under
`litellm`, the route's budget is a LiteLLM tag budget
(`assay-route:<route>`, `max_budget`, `budget_duration`), and LiteLLM's 422
`budget_exceeded` is reported the same way.

**`max_tokens`.** Every call's `max_tokens` is held to the cap: the cap where
the prompt version asks for none or for more, else the version's own. The
prompt's digest does not change, since the cap is applied per call, and the
trace records the value sent.

**Guardrails.** The built-in patterns are the ones LiteLLM's content filter
ships (`email`, `us_phone`, `us_ssn`, `visa`, `mastercard`, `amex`,
`aws_access_key`, `aws_secret_key`, `github_token`) plus regexes. `mask`
replaces a match with `[NAME_REDACTED]` before the call (input) or before
the output check (output); `block` refuses the call with `guardrail_blocked`
(422) and names the pattern, never the matched text. Under `litellm`, the
same rules are rendered as a `litellm_content_filter` guardrail. A pure
function renders them, and its output is checked against a fixture.

- Each pattern says what it `applies_to`: `input`, `output` or both;
  `input` by default. (Not `on`: YAML reads a bare `on` key as `true`.)
- Blocks are looked for first, so a blocked text is never half masked; masks
  then apply in the policy's order. A card pattern's match must also pass
  the Luhn checksum, so an order number of the right length is not taken for
  a card. `blocked_words` block on either side: whole words, in any case.
- The input is the rendered prompt, system prompt included, screened before
  anything is sent. The output is screened before the output check, so the
  schema check and the caller both see the masked answer. A call blocked on
  its input was never sent; one blocked on its output was, and its cost
  counts.
- A blocked call is traced with status `blocked`, the pattern's name
  (`guardrail`: `blocked:<name>`) and no prompt or answer text; a masked one
  stores only the masked text (`masked:<name>,...`).
- A policy's own regex must compile, and is refused if it can match an empty
  string, which would match between every two characters. Policies are
  registered by approvers, and every registration is audited.

## Under LiteLLM

### What the controller writes

For every hallmark a prompt route names (current, canary and shadow):

```json
{
  "model_name": "assay/support/summary/hm_…",
  "litellm_params": {"model": "<upstream model>", "api_base": "<upstream>",
                     "api_key": "os.environ/<name>"},
  "model_info": {"id": "hm_…", "access_groups": ["assay-governed"],
                 "assay_managed": true, "assay_route": "support/summary",
                 "assay_weight": 20.0, "assay_spec": "sha256:…"}
}
```

`assay_spec` is the digest of everything above it, so a deployment edited in
the gateway is told from one Assay wrote. Upstream secrets are named by
environment variable, never written into the gateway's database.

**Order.** A hallmark's deployment is written before any traffic reaches it,
and removed only after its traffic has gone: promote writes the deployment,
then the route; rollback and withdrawal write the route, then remove the
deployment. A call can therefore never land on a missing deployment.

**Reconciling.** After every route move, and in the release sweep, the
controller compares what the routes need with what the gateway holds
(`GET /model/info`, entries with `assay_managed`). It creates what is
missing, removes what no route names, and restores what was edited, and each
repair is an audit event (`gateway.reconcile`). A governed group the gateway
holds but no route needs is removed, not adopted.

### Keys

- Assay's **service key** is a virtual key whose models are the
  `assay-governed` access group. It is the only key Assay uses for calls.
- `assay gateway keys create --team …` issues team keys that never name a
  governed group or the access group.
- The **scoping check** (in the sweep, and `assay gateway check`) lists the
  gateway's keys and reports any key other than the service key that could
  reach a governed group, including a key with no model list at all, which
  LiteLLM reads as "every model". It is reported, with the key's alias and
  never the key, as `gateway.scope_breach`.
- The gate test calls a governed group with a team key and expects LiteLLM's
  refusal (403, `key_model_access_denied`).

The master key is used only for admin calls, comes from the environment, and
is never logged. Every call carries the hallmark id, route, variant and
prompt digest in `metadata`, and the tags `assay`, `assay-route:<route>` and
`assay-hallmark:<id>` in `metadata.tags`, so LiteLLM's spend log and metrics
can be cut by hallmark too. LiteLLM does not pass a caller's headers on to
the upstream, so each deployment carries the hallmark header in
`litellm_params.extra_headers`, and the upstream's logs -- and the stub's
faults -- still tell one hallmark's calls from another's.

### Running it

`docker-compose.gateway.yml` is a Compose project of its own, so it never
touches another stack: LiteLLM v1.112.3 and PostgreSQL, each pinned by image
digest and published on loopback only. The version was checked against the
advisories for LiteLLM and its
[March 2026 security update](https://docs.litellm.ai/blog/security-update-march-2026):
1.82.7 and 1.82.8 were malicious uploads and are never used. (The image's
cosign signature was not checked.) LiteLLM runs with
`STORE_MODEL_IN_DB=True` so the controller can write deployments. There is
no Redis: one LiteLLM instance shares its state with nobody.

    python -m scripts.gateway_live

starts it with one-off keys, runs Assay against it and stops it. It checks
that a promote writes the deployment, that invoke streams through it with the
hallmark header, B07, B17 and B18, and that a reconcile and a budget are
written once and then left alone. It needs about 1.5 GB of memory, so CI does
not run it.

The test suite uses a **fake** (`assay/gateway/fake_litellm.py`): the subset
of LiteLLM's admin and proxy API that Assay uses, with key scoping, tag
budgets, the content filter and the response headers. It is labelled a fake
everywhere it appears (each answer carries `x-assay-fake: litellm`), and a
test that passes against it is not evidence about LiteLLM itself. The first
live run showed why: Assay passed every test against the fake and failed
against LiteLLM in six ways, all fixed, and the fake now behaves as LiteLLM
does in each.

| What LiteLLM does | What it broke |
|---|---|
| Lists keys in pages of 10 | The scope check read the first page: a key past it was never checked |
| A key can take its models from its team (`all-team-models`) | The scope check took such a key for harmless |
| Answers 500, not an empty list, when it holds no deployment | The first promote failed |
| Refuses to call an upstream without a key, even one that takes none | Every call to a keyless endpoint failed |
| Adds switches that are off to a deployment it reads back | Every reconcile "restored" every deployment, and audited an edit nobody made |
| Lists tags that calls carried beside those with a budget, and holds the budget in a table of its own | Writing a route's budget failed |

Not checked live: the content filter's patterns, and a budget refusing a
call. B19 and B21 are closed by Assay's own checks, not the gateway's.

## Failure

- The gateway unreachable: the call fails with `upstream_unavailable` (502).
  Assay does not fall back to calling the upstream directly: that would skip
  the gateway's budgets and guardrails.
- A reconcile that fails leaves the route as it was written and retries in
  the sweep. A canary whose deployment cannot be written does not start.
- A trace that cannot be written never fails the call (as in Phase 2); a
  canary step with too few traced calls refuses to advance.

## Bypass matrix additions

| Row | Bypass | Closed by |
|---|---|---|
| B17 | A gateway deployment added or edited behind Assay's back | Reconcile restores it, and audits the repair |
| B18 | A key granted access to governed model groups outside Assay | The scoping check reports it (`gateway.scope_breach`) |
| B19 | A route spends past its budget | Refused with `budget_exceeded` |
| B20 | A canary that breaks its SLOs reaches 100% | Withdrawn at the step that broke them |
| B21 | A call carries a secret or a card number upstream | Blocked or masked by the policy's guardrails |

The rows are in [the bypass matrix](hallmarks.md#bypass-matrix) with the
rest, each closed by a named test as its step lands: B19 and B21 in step 4,
B20 in step 5. A team key calling a governed model group directly is B07,
closed by key scoping.

## Steps

Each step is a local commit with its tests.

1. This design, and the Phase 3 gate items in the roadmap.
2. Usage per hallmark: aggregation, API, CLI and console; cost per 1,000
   calls.
3. The stub upstream: fault injection and streaming; invoke streams from the
   upstream and records TTFT.
4. The policy's `gateway` section, digest-neutral at its defaults; budgets
   and guardrails under `direct`.
5. The release controller: stepped canaries on the job runner's heartbeat,
   SLO checks, withdraw or settle; API, CLI and console.
6. The gateway contract, with invoke's call path moved behind it as the
   `direct` adapter.
7. The `litellm` adapter and the fake: deployments per hallmark, metadata and
   tags, header ingestion, tag budgets, the content filter, keys and the
   scoping check, reconcile and its audit.
8. The Compose file pinned by digest, and the live check
   (`scripts/gateway_live.py`).
9. Docs, the README, `scripts/gateway_smoke.py` in CI, and a local run.

## Tests

- **Unit**: usage aggregation, policy digests unchanged, budgets and their
  windows, each guardrail pattern, the rendering to LiteLLM, the
  controller's step logic with a fake clock, reconcile diffs.
- **Integration**: the usage endpoints; a stepped canary through the stub,
  breaking on an injected error rate and on an injected cost; the `litellm`
  adapter against the fake.
- **Bypass**: one named test per new row.
- **Live** (opt-in): the same `litellm` tests against a real proxy.

## Not in Phase 3

- Endpoint configurations as artifacts, with routes of their own and
  LiteLLM-weighted model canaries and `silent_model` shadows (Phase 7).
- Deciding a canary by a paired statistical test rather than by thresholds
  (Phase 4).
- LLM judges (Phase 5).
- Streaming answers to the caller.
- Managing teams, users and their budgets beyond the keys Assay issues.

## What the controller writes, and what it checks

Under the `litellm` adapter Assay needs the gateway's admin key
(`ASSAY_GATEWAY__LITELLM__MASTER_KEY`) and writes the gateway itself:

- **Deployments.** One per hallmark a prompt route sends calls to, written
  before the route names it (a promotion or canary whose deployment cannot be
  written is refused; a rollback always goes ahead). An endpoint's key is named
  by `invoke.endpoints.<name>.gateway_key_env` (`os.environ/<VAR>`), never
  written. `assay gateway reconcile [--route R] [--dry-run]` and the release
  sweep restore edited deployments, remove ones Assay did not write from the
  groups it governs, and audit each repair (`gateway.reconcile`).
- **Key scope.** `assay gateway check` (and the sweep) reports every key other
  than Assay's whose models reach the access group, an `assay/...` group, or
  every model, as `gateway.scope_breach`. Assay reports; it does not delete
  another team's key.
- **Tag budgets.** The policy's route budget is written as the gateway's budget
  for `assay-route:<route>` (a month is 30 days there), a second line behind
  Assay's own check.

Comparing a deployment with what was written leaves out its key (read back
masked) and switches that are off (LiteLLM adds them). Any other key Assay did
not write, or a switch turned on, is an edit.
