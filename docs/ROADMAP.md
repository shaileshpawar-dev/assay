# Roadmap

Assay's core rule — a model reaches live traffic only on recorded evidence —
already holds for classic models. The roadmap extends the same rule to LLM
prompts and inference endpoints, then measures it. Ten phases, about 20 weeks
part-time; phases 0–5 make a complete project on their own.

A phase is done only when every box in its gate is ticked, and a capability is
described as working in the README only after its phase is done. Assay runs
locally until it is deployed to AWS later, so every gate is checked on a local
run.

## Release-safety invariants

Every phase must keep these true.

| # | Invariant |
|---|---|
| I1 | **No hallmark, no traffic.** A route serves an artifact only under a valid, signed decision ("hallmark") whose digest matches it |
| I2 | **Evidence binding.** A hallmark stays valid only while every digest it names — artifact, golden set, judge, policy — is unchanged; a policy is compared by its decision rules, since its gateway section governs calls, not decisions |
| I3 | **Calibrated judges only.** LLM-judge output gates a release only if its measured agreement with human labels clears policy |
| I4 | **No promotion on noise.** A candidate wins only if the lower bound of its paired confidence interval clears the margin |
| I5 | **Separation of duties.** Where a human is required, the approver is not the author, and approval re-runs every check |
| I6 | **Live traffic needs production scope.** A staging approval permits shadow traffic only |
| I7 | **Performance non-regression.** An endpoint stays within its latency, throughput and cost baseline on the same hardware |
| I8 | **Online evidence removes trust, never creates it.** It can stop or roll back a release, never promote one alone |
| I9 | **Rollback is always available,** and every rollback is audited |
| I10 | **Tamper-evident audit.** Every state change is recorded in an append-only hash chain |

## Phases

| Phase | Outcome | Gate | Status |
|---|---|---|---|
| 0 | Stabilise and rename: green CI, honest docs, roles-based auth, the name Assay | 10 CI jobs green; writes need a key | Done |
| 1 | Unified artifacts and policies: one registry for models, prompts, endpoint configs, judges and golden sets, content-addressed; policies as versioned code | Digest property tests pass | Done |
| 2 | Hallmarks and enforcement: signed decisions, routes owned by Assay, staleness, prompt invoke path | Every bypass-matrix row closed by a test | Done |
| 3 | Governed gateway: LiteLLM as the data plane, hallmark-driven canary and shadow, budgets, guardrails | Auto-rollback on an injected breach | Done |
| 4 | Golden sets and paired evaluation: bootstrap intervals, minimum detectable effect, refusal on noise | Type-I ≤ 5% and power ≥ 80% in simulation | Done, on simulated data |
| 5 | Calibrated judges: agreement with human labels (English and Japanese) as a gate precondition | An uncalibrated judge cannot gate | Done; no real judge has passed yet ([judges](judges.md#a-real-judge-on-real-labels)) |
| 6 | Online evaluation and LLM drift, checked against hidden labels | A planted regression is rolled back online | Done; input drift replayed on ESCI's searches ([online](online.md)) |
| 7 | Performance and cost evidence: vLLM endpoint configs, quantization frontier, performance gate | A faster but worse config is refused | Gate done on a CPU; vLLM and the quantization frontier need a GPU |
| 8 | Platform hardening: Postgres, external workers, kind and Helm, OpenTelemetry, chaos tests | Every chaos scenario recovers | Partly: chaos tests done; Postgres, external workers, kind and Helm, and OpenTelemetry are not |
| 9 | Proof and presentation: scenario suite, reports from committed scripts, post-mortems | A fresh clone reaches a refused release within 15 minutes | Done but for the time: a fresh clone reached a refused release in 20 minutes, 19 of them installing packages on a busy laptop |

## Phase 0 gate

- [x] Batch-prediction `NameError` fixed; ruff, black and mypy clean
- [x] CI checks the serving process's uid instead of the image's default user
- [x] Write authentication restored with viewer, engineer and approver roles
- [x] Package, CLI, environment prefix, console and images renamed to Assay, with `FMOPS_*` and `fmops` still accepted for one phase
- [x] README reconciled with the configuration, guarded by a docs-claims test
- [x] All 10 CI jobs green on the default branch
- [x] Repository renamed on GitHub: `shaileshpawar-dev/assay` (the old URL redirects)
- [x] The production image, run locally, serves the console and refuses writes without a key
- [x] The Compose stack runs locally: the bootstrap registers, promotes and deploys a model through the MLflow server, Prometheus scrapes the API, and Grafana loads both dashboards

## Phase 1 gate

Design: [artifacts.md](artifacts.md).

- [x] Artifact registry: kinds, canonical digests and immutable records; every model version digested, with the model registry kept as the compatibility view
- [x] Prompt versions: sandboxed Jinja2, variables and output JSON schemas, generation parameters, target route
- [x] Golden sets: content-addressed JSONL splits with provenance, licence and NFC normalisation
- [x] Policies: pydantic-validated YAML, versioned and digested; the gate reads the active policy, and every profile decides as before
- [x] New SQL is dialect-neutral, guarded by a test
- [x] Property tests: one changed byte gives a new digest; identical content gives the same digest
- [x] A prompt version and a model version list side by side in one registry view

## Phase 2 gate

Design: [hallmarks.md](hallmarks.md).

- [x] Hallmarks signed with Ed25519; verification checks the signature, the record and every dependency
- [x] One decision service issues hallmarks for models and prompts, check by check, with separation of duties where a human is required
- [x] Routes owned by Assay: they move only through promote and rollback, and a direct stage move is refused with `alias_direct_move`
- [x] Every serving path resolves through a valid hallmark: prediction, pins, the registry fallback and invoke
- [x] Staleness engine, with the policy's `on_stale`: fallback or refuse
- [x] `POST /api/v1/invoke/{route}` serves prompt routes from an OpenAI-compatible endpoint
- [x] Hash-chained audit log, with verification
- [x] Every bypass-matrix row closed so far has a passing named test
- [x] Editing a prompt behind a live route triggers fallback or refusal, per policy
- [x] A tampered hallmark or audit event fails verification
- [x] The console decides what may serve from hallmarks, with Hallmarks and Routes pages and the audit chain's verdict
- [x] A local run, end to end: train, hallmark, deploy, a prompt route invoked through the stub, a canary, and a revoked canary withdrawn, its share back on the current hallmark (`scripts/release_smoke.py` in CI)

## Phase 3 gate

Design: [gateway.md](gateway.md).

- [x] Cost per 1,000 calls is visible per hallmark, with error rate, latency and TTFT (API, CLI, console)
- [x] A canary steps 10% → 50% → 100% under Assay's control, and is withdrawn on an injected error-rate breach and on an injected cost breach
- [x] Budgets and guardrails come from the policy, and every policy written before Phase 3 keeps its digest
- [x] The controller writes one gateway deployment per hallmark, removes it after its traffic, and restores one edited behind its back
- [x] A direct call to a governed model group with a team key is refused, against a real LiteLLM proxy and not only the fake (`scripts/gateway_live.py`, LiteLLM v1.112.3)
- [x] Every new bypass-matrix row (B17–B21) has a passing named test
- [x] A local run, end to end, through the stub upstream (`scripts/gateway_smoke.py` in CI)

## Hub phases

Phases 10–14 add a hub: models and datasets found on Hugging Face, Kaggle and
OpenML, brought in safely, trained or fine-tuned, and served or downloaded --
every one still behind a hallmark. Assay indexes these sources and downloads on
demand with each user's own token; it never re-hosts them. Built for a small,
trusted team: no public sign-up. Everything runs free locally; LLM fine-tuning
runs on the user's own free Kaggle GPU quota.

| Hub invariant | Rule |
|---|---|
| H1 | **Provenance.** Every import records its source, exact revision, licence and a digest of every file |
| H2 | **No executable weights.** Only formats that cannot run code on load (safetensors, ONNX, GGUF, CSV, Parquet, JSON) are accepted; pickle-based files are refused |
| H3 | **Licence policy.** A licence outside the allowed classes needs a recorded exception from an approver |
| H4 | **No re-hosting.** Downloads use the user's own credentials; Assay stores copies only for its own use |

| Phase | Outcome | Gate | Status |
|---|---|---|---|
| 10 | Catalogue and safe import: one search over Hugging Face, Kaggle and OpenML; licence classes and exceptions; safe formats only; caps on size, files and archive expansion; tabular imports registered as datasets | A pickle file, a zip bomb, a path-escaping archive and an unlicensed import are all refused by named tests; a live search and import from each keyless source succeed | Done; Kaggle is tested against a fake network only, as it needs the user's own key ([hub](hub.md)) |
| 11 | Assay Zoo: tabular models across 8 domains, built through the public API from a committed manifest | Every zoo model reproduces from a committed script and serves only under a hallmark; the gate's refusals stay visible | Done for tabular models ([zoo](zoo.md), [report](../reports/zoo.json)); ONNX and GGUF entries follow Phase 13 |
| 12 | Train and fine-tune: AutoML on any imported table; LoRA fine-tuning sent to the user's Kaggle GPU, brought back and evaluated | A fine-tune that scores worse than its base model is refused | Not started |
| 13 | Use and download: prediction API for ML and ONNX, gateway to Ollama for GGUF, downloadable packages with a model card, licence and evidence; ONNX text/image models and about 5 small GGUF LLMs join the zoo | A downloaded package verifies against its hallmark | In progress: ONNX text models are imported, evaluated, gated and served, and every version downloads as a package that verifies offline ([zoo](zoo.md)). GGUF through Ollama and image models remain |
| 14 | Monitor anywhere: per-model dashboards, data-quality reports, LLM traces, and a small SDK for models run outside Assay | Drift in a model run outside Assay raises an alert | Not started |

## Out of scope

Domain applications, a home-grown gateway (LiteLLM is reused), a tracing
backend (OpenTelemetry is exported), GPU training on Assay's own servers, a feature store,
an MCP gateway or agent sandbox, multi-cloud, and GPU cluster management.
