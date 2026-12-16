# Assay — release control for ML models and LLM prompts

*Formerly FMOps.* Assay is an MLOps control plane whose core rule is that a model
reaches live traffic only on evidence: a gate decision, recorded with every check,
and a human approval where the environment requires one.

Today it runs that rule for classic models. Upload a CSV, pick the column to
predict, and Assay takes it through the whole operational lifecycle — **validate →
profile → train (as a job) → track → evaluate → register → gate → approve →
deploy → predict → monitor → detect drift → retrain on new labels → compare →
promote or reject → roll back** — with every step persisted, auditable and visible
in a web console. The [roadmap](docs/ROADMAP.md) extends the same gate to LLM
prompts and inference endpoints; nothing on it is claimed here until it ships.

It runs on a laptop with Docker and no cloud account; see [Deployment](#deployment).

```bash
make setup
make serve          # http://localhost:8000/dashboard  →  "New ML Project"
```

---

## What it is — and what it is not

Assay operates **binary classifiers on tabular CSV data**. It is not a general
"any model, any framework" platform, and does not claim to be:

- Models are **scikit-learn pipelines trained inside the platform** (logistic
  regression, random forest, histogram gradient boosting; XGBoost and LightGBM
  when installed).
- **Pretrained upload** (`.pkl` / `.joblib`) exists but is **off by default**:
  loading a pickle executes code, so the server accepts one only from a profile
  that enables uploads or a caller holding the upload token. An uploaded model
  carries no metrics until it is evaluated here, so self-reported numbers can
  never carry it through the gate.
- The target must have **exactly two classes** (`yes`/`no`, `0`/`1`,
  `churned`/`stayed`, …). Regression and multiclass targets are detected and
  refused with the reason, never trained anyway.
- Datasets are **CSV**, versioned by content.

Inside that scope, the lifecycle is real: nothing in the console is a mock-up,
and every number on it is read from an API that computed it.

---

## The lifecycle, on your own dataset

```mermaid
flowchart LR
    CSV[Your CSV] --> V[Validate + profile]
    V --> J[Training / AutoML job]
    J --> R[(Registry: versions + signature)]
    R --> G{Gate: thresholds}
    G -->|fails| X[Rejected, recorded]
    G -->|passes| H{Human approval<br/>where required}
    H -->|Staging| SH[Shadow only]
    H -->|Production:<br/>beats live model on<br/>shared held-out rows| D[Deploy job:<br/>blue/green · canary · direct]
    D --> P[Per-model endpoint<br/>predict + feedback]
    P --> M[Monitoring · drift]
    M --> T{Retrain trigger<br/>needs new labels}
    T --> J
    D -.-> RB[Rollback]
```

1. **Upload** a CSV. It is stored immutably under a content hash (identical
   bytes return the existing version) and validated against its *own* columns.
2. **Profile** it. Every column gets a role and a reason; the target is
   recommended from observable evidence, and you confirm it.
3. **Name the model and train.** AutoML trains several candidates, or you pick
   one algorithm. Training runs as a **job** with a streamed log. The model
   name keeps one target for life.
4. **Registry.** The winner becomes a version with its **signature** — the
   input contract (features, kinds, ranges, categories, class labels) recorded
   at training time.
5. **Gate.** Absolute thresholds (F1, ROC-AUC, latency, clean validation) and,
   for Production, a **champion/challenger comparison on the same held-out
   rows neither model trained on**. Every decision is persisted with every
   check.
6. **Approve.** Where the environment requires a human (`pending_manual`),
   Approve/Reject re-run the gate and record the actor and comment. Approval
   cannot push a failing version through, and there is no `force` in the API.
7. **Deploy** onto the model's **own endpoint** (blue/green, canary, direct,
   shadow) as a job, under the **hallmark** that approval issued: a signed
   release decision bound to the digest of that exact model file. Only a
   production hallmark takes live traffic; a staging hallmark can only be
   shadowed.
8. **Predict** through `POST /api/v1/models/{name}/predict`. The request is
   checked against the signature of the version that actually serves it.
   Unknown or missing fields are refused; unseen categories are scored and
   reported.
9. **Record outcomes** with `POST /api/v1/feedback`. Labels are what make live
   accuracy and retraining possible.
10. **Monitor and detect drift** per model, against that model's own training
    data. Concept drift is reported as unavailable without labels.
11. **Retrain** on the serving version's data **plus every labelled production
    row** (plus an optional new dataset version). No synthetic rows are ever
    added. An automatic trigger never fires without new labels since the last
    attempt; a manual run is the operator's call, and must still win step 12.
12. **Compare, then promote or reject.** The candidate must beat the live
    version on shared held-out rows. A loser leaves production untouched.
13. **Roll back** to the previous version in one call.

The end-to-end acceptance test ([tests/e2e/test_acceptance.py](tests/e2e/test_acceptance.py))
drives exactly this path over HTTP with a churn dataset: the rejected branch
(a retrained candidate that is not better stays out, and cannot be pushed live
through Staging), the promoted branch (a changed relationship in new data
produces a better model that goes live and rolls back), and the automation
pass (drift → retrain, with no retraining loop).

---

## Status

### Implemented

| Area | What works |
|---|---|
| **Datasets** | CSV upload, content-addressed immutable versions, validation against the dataset's own contract, preview, column profile, lineage (which models trained on it, which versions derive from it); derived clean-up versions without duplicate or incomplete rows, linked to their source |
| **Hub** | one search over Hugging Face, Kaggle and OpenML; imports at an exact revision with licence classes, approver exceptions, SHA-256 per file, and no code-carrying formats (pickle, `.bin`, Keras) — see [docs/hub.md](docs/hub.md) |
| **Assay Zoo** | ready-to-use models across nine domains, built through the public API from [`zoo/zoo.yaml`](zoo/zoo.yaml) and serving only under production hallmarks: tabular models trained here, and pretrained ONNX text models (sentiment, prompt injection, toxicity) evaluated here on data they were not trained on; the gate's refusals stay listed — see [docs/zoo.md](docs/zoo.md) |
| **Model packages** | any version downloads as a zip with its model card and signed hallmark, and a `verify.py` that checks file, record, digest and signature offline — see [docs/zoo.md](docs/zoo.md#downloading-a-model) |
| **Profiling / AutoML** | target recommendation with evidence, problem-type detection, candidate selection, ranked leaderboard with a recorded ranking rule |
| **Training** | sklearn pipelines with in-pipeline preprocessing, optional hyperparameter search (local random/grid), threshold selection, measured inference latency, MLflow or local tracking |
| **Named models** | many models side by side, each with its own versions, endpoint, signature and lineage; a name keeps one target and class pair |
| **Registry** | enforced stage machine (Development → Validation → Staging → Production → Archived), transition history, SQLite or MLflow backend |
| **Gate + approvals** | thresholds, shared-holdout champion/challenger, persisted decisions, human approve/reject with comments, pending-approval queue |
| **Jobs** | DB-backed queue, atomic claims, concurrency limit, heartbeats + stale recovery, streamed logs, cancel, retry, idempotency keys — see [docs/jobs.md](docs/jobs.md) |
| **Deployment** | per-model endpoints; blue/green, canary (health-gated steps), shadow, direct; automatic rollback on a failed rollout; manual rollback |
| **Release control** | Ed25519-signed **hallmarks** for model versions and prompts; routes that move only by promote and rollback; staleness with fallback or refusal; prompt routes invoked through any OpenAI-compatible endpoint; a release controller that steps a prompt canary through rising shares, holds its own calls to the policy's SLOs at every step, and withdraws it on a breach ([docs/gateway.md](docs/gateway.md#the-release-controller)); a hash-chained audit log — see [docs/hallmarks.md](docs/hallmarks.md) |
| **Serving** | signature-checked prediction per model, batch prediction, request ids, variant + version in every response, inference log |
| **Feedback** | ground-truth labels per request (upsert), live quality metrics once enough labels exist |
| **Monitoring** | Prometheus metrics, latency/error SLOs with a watchdog, alerts (log/DB/webhook/SNS) |
| **Drift** | per-model data and prediction drift (PSI, Jensen–Shannon, KS/χ²) against the model's own training data; concept drift reported as unavailable without labels |
| **Retraining** | triggers (drift, performance, volume, schedule) with cooldown; honest training data (base + labelled production rows + optional new dataset); shared-holdout decision; auto-deploy only where configured and never past a required human |
| **Automation** | scheduled pass: drift scans, retraining triggers, SLO watchdog — claimed via the DB, idempotent, cannot loop |
| **Console** | Command Center, Models (per-version evaluation, lineage, deployments, observability, audit), Jobs, Routes, Predict, Datasets, Training, AutoML, Deployments, Observability, Drift, Retraining, Artifact Registry, Hallmarks, Approvals & Gates, Audit, Runtime, LLMOps, and a guided **New ML Project** workflow |
| **Security** | API keys with **viewer, engineer and approver** roles (approve, reject and stage moves need an approver); anonymous read-only access for the console; keys compared in constant time, never stored by the browser and redacted from config and logs; the serving process runs as uid 10001 |

### Partially supported

| Area | The honest scope |
|---|---|
| **Job execution** | the worker is a thread in the API process: jobs persist and recover, but training shares the API container's CPU, and a job running during a restart is failed, not resumed |
| **Production storage** | without a mounted volume, SQLite, datasets and artifacts live **inside the container** and are lost on redeploy (see [Limitations](#limitations)) |
| **SageMaker / AWS ML services** | a SageMaker deployment provider, tuning backend and model-registry adapter exist; no current deployment uses them (`deployment.provider=local`, `aws.enabled=false`) |
| **LLMOps** | versioned prompts, an evaluation harness, a heuristic safety screen and token/cost accounting run against a **deterministic mock provider by default**, which is not a language model; real-provider adapters exist but are not exercised here. The [roadmap](docs/ROADMAP.md) replaces this layer with a governed gateway |
| **Explanations** | `explain: true` returns an indicative attribution (recorded global importance, numeric inputs only) — not SHAP, and empty when a version recorded no importances |

### Not implemented (future work)

- Regression, multiclass, time-series, image or text models.
- Formats other than CSV (Parquet, databases, streams).
- A distributed job system (separate workers, a shared queue on Postgres/SQS).
- Shared, durable production storage (RDS/EFS/S3-backed state) and more than
  one API replica.
- TLS on the public endpoint, user identity beyond shared keys (OIDC/SSO),
  per-caller rate limits, artifact signing.

---

## Governance rules the code enforces

- **No version serves without the gate.** Deployment is refused (409, before
  any job is queued) for a version that is not in Staging or Production.
- **Only a production hallmark takes live traffic.** A staging hallmark clears
  the thresholds but is never compared with the live model, so it may only be
  shadowed. Without this rule, deploying a Staging version would walk it into
  Production without a comparison.
- **Nothing serves without a valid hallmark.** Every answer -- routed, pinned
  or the registry fallback -- is checked against one before its model file is
  loaded, and that file must still hash to its record. Revoking a hallmark
  stops its route at once. See [hallmarks.md](docs/hallmarks.md).
- **Prompts serve the same way.** `POST /api/v1/invoke/{route}` renders only
  the prompt version a valid hallmark covers, and calls only the endpoint and
  model the hallmark was issued for. A prompt record edited after its
  decision, or a policy, golden set or endpoint that changed since, makes the
  hallmark stale, and the route falls back or refuses as the policy says.
- **Production means "beat the live version".** Approval into Production
  re-runs the thresholds and requires a margin over the live version on shared
  held-out rows.
- **A human, where required.** With `approval.require_manual_approval` (the
  production profile), passing every check yields `pending_manual`; only a
  recorded Approve promotes. Retraining never deploys past that.
- **No override through the API.** The deployment request has no `force`
  field. An operator can still override the gate from the CLI, but only as a
  forced hallmark (`assay hallmarks force`): signed, audited, and flagged
  wherever it is shown.
- **Pins are bounded.** A prediction pinned to `model_version` must name a
  version with a valid production hallmark.
- **An endpoint belongs to one model.** Deploying another model onto it is
  refused, and canary/shadow are refused when two versions take different
  inputs.

---

## Web console

`GET /dashboard` — plain HTML, CSS and JavaScript modules served by the API. No
build step, no framework, no CDN: the container has no guaranteed egress, and
a test asserts the console references no external resource.

```
CONTROL   Command Center · Models · Deployments · Jobs · Incidents
BUILD     Datasets · Training · AutoML · Experiments
SERVE     Routes · Predict
OPERATE   Observability · Drift · Retraining
GOVERN    Artifact Registry · Hallmarks · Approvals & Gates · Audit · Runtime
LLMOPS    Overview · Prompts · Evaluations · Tokens & Cost · Safety
```

- **New ML Project** walks a CSV to a monitored model in ten steps over the same
  APIs ([docs/workflow.md](docs/workflow.md)).
- **Models** shows every model; each version has Overview, Versions,
  Evaluation (gate decisions, champion/challenger, Approve/Reject), Lineage
  (dataset → job → evaluation → decisions → stages → deployments → serving →
  drift → retraining), Deployments, Observability and Audit.
- **Predict** builds its form from the serving version's signature, so it works
  for any model trained here, and lets you record the true outcome.
- **Jobs** lists every job with its live log, cancel and retry.
- **Artifact Registry** lists models, prompts, golden sets and policies side
  by side, each version with its digest; a model version without one is shown
  as pending. **Approvals & Gates** shows the policy the gate decides under,
  and every decision names the policy it was made under
  ([docs/artifacts.md](docs/artifacts.md)).
- **Hallmarks** verifies each signed decision in place: signature, record and
  every dependency, with approve, reject and revoke. **Routes** shows each
  route's traffic, the hallmarks it names and its history, with rollback, and
  for a prompt route, promotion and an invoke playground. **Audit** shows
  whether the hash chain holds. What may deploy is read from hallmarks, never
  from a registry stage ([docs/hallmarks.md](docs/hallmarks.md#console)).

The visual language is a restrained glass surface system: translucent panels
over a quiet background, AA contrast in light and dark, opaque panels for
anyone who asks the OS for reduced transparency.

Writes ask for an API key in a dialog. It can be kept in the tab's memory until
reload — never in `localStorage`, a cookie or the URL. An engineer key can do
everything except approve, reject or move a version between stages, which needs
an approver key. With `auth_backend: none` (the local default) no key is asked for.

---

## API essentials

Full reference: `/docs` (OpenAPI).

```
POST /api/v1/datasets/upload?filename=…        CSV body → version + validation
GET  /api/v1/datasets/{v}/validation?target=…  validate against a chosen target
GET  /api/v1/automl/profile/{v}?target=…       roles, target, problem type
POST /api/v1/automl/runs                       → 202 {run_id, job_id, model_name}
POST /api/v1/training/runs                     → 202 {run_id, job_id, model_name}

GET  /api/v1/models                            every model: serving version, target, endpoint
GET  /api/v1/models/{name}/signature           input contract + a valid example request
POST /api/v1/models/{name}/predict             score one record against that contract
GET  /api/v1/models/{name}/decisions           gate decisions, newest first
GET  /api/v1/models/pending                    versions waiting for a human
POST /api/v1/models/{name}/versions/{v}/approve   {target_stage, comment}
POST /api/v1/models/{name}/versions/{v}/reject    {comment}
GET  /api/v1/models/{name}/versions/{v}/lineage

POST /api/v1/deployments                       → 202 {job}; 409 if refused
POST /api/v1/deployments/rollback              {model_name}
GET  /api/v1/deployments/current?model=…

POST /api/v1/feedback                          {request_id, actual_label}
GET  /api/v1/monitoring/summary?model=…
POST /api/v1/drift/scan?model=…
GET  /api/v1/retraining/trigger/evaluate?model=…
POST /api/v1/retraining/run                    {model_name, dataset_version?}

POST /api/v1/hallmarks                        {kind, name, version, stage, golden_set?}
GET  /api/v1/routes/{route}                    what a route serves, and its history
POST /api/v1/routes/{route}/promote            {hallmark_id, strategy?, weight?}
POST /api/v1/routes/{route}/rollback           {reason?}
POST /api/v1/invoke/{route}                    {variables, key?} → output, valid, hallmark
GET  /api/v1/resolve/{route}?key=…             where a split key lands; calls nothing

GET  /api/v1/jobs   /api/v1/jobs/{id}   /api/v1/jobs/{id}/logs
POST /api/v1/jobs/{id}/cancel   /api/v1/jobs/{id}/retry
GET  /api/v1/automation          POST /api/v1/automation/run
GET  /health/live   /health/ready   /metrics
```

```bash
curl -s localhost:8000/api/v1/models/churn_risk/signature | jq .example
curl -s -X POST localhost:8000/api/v1/models/churn_risk/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": {"tenure_months": 3, "monthly_spend": 85, "support_tickets": 4, "plan": "basic"}}'
```

The original reference model (loan default, `POST /api/v1/predict` with a typed
schema) is still available and is what `make demo` trains.

---

## Local setup

**Requirements:** Python 3.11+; Docker only for the full stack.

```bash
make setup                       # venv + dependencies
make serve                       # API + console on :8000
make demo                        # optional: the reference loan model, end to end
make release-smoke               # optional, after a demo: a prompt route, hallmarked and invoked
make up                          # optional: + MLflow, Prometheus, Grafana
```

| Service | URL |
|---|---|
| Console | http://localhost:8000/dashboard |
| API docs | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Configuration is `configs/<ASSAY_ENV>.yaml` plus `ASSAY_…` environment
variables (nested with `__`). Development runs without auth and without manual
approval; production requires an API key for every write and a human approval
for every promotion. Keys are a JSON list, each with a role:

```bash
ASSAY_SECURITY__API_KEYS='[{"key":"...","role":"approver","name":"you"},{"key":"...","role":"engineer","name":"ci"}]'
```

The pre-rename `FMOPS_*` variables and the `fmops` command still work for one
phase, with a deprecation warning.

---

## Testing

```bash
make test              # unit + property + integration
make test-bypass       # the bypass matrix (trains a model)
make test-pipeline     # lifecycle pipelines (trains real models)
make test-all
```

| Suite | Tests | Covers |
|---|---|---|
| `tests/unit` | 991 | digests and canonical forms, immutable artifact records, the prompt-template sandbox, golden sets (licences, item schemas, split digests, tamper checks), policies (every profile decides as before under its derived policy; a registered `default` sets the bar; tampered records stop the gate), the dialect guard on new SQL, validation, signatures, serving skew, holdout comparison, jobs, drift statistics, approval, stage machine, deployment strategies, rollback, registry (including registration through an MLflow server), LLMOps, the S3 artifact store (against moto's in-process S3), rename compatibility, README claims against the configuration; hallmark signing, key rotation and verification, decisions, routes, the release guard, staleness, invoke and the audit chain; usage per hallmark from the traces, streamed answers and their first token, the stub upstream's injected faults; the policy's gateway section (every earlier digest unchanged), route budgets and their periods, each guardrail pattern, the max_tokens cap; the release controller's steps, judgements and refusals against a fake clock; the gateway contract and its `direct` adapter (the chat-completions wire format, reported and estimated usage); the `litellm` adapter against a labelled FAKE LiteLLM proxy (model groups per hallmark, metadata and tags, each of the gateway's refusals, no fallback when it is unreachable) and the fake itself |
| `tests/property` | 22 | Hypothesis: identical content always gives the same digest, one changed byte never does; a prompt template is refused at registration or renders deterministically; a golden set's item order never makes a new version, and any changed item or stored byte is caught; any change to a signed hallmark fails verification; a route's split serves each hallmark close to its weight |
| `tests/integration` | 309 | the real FastAPI app on a real database: datasets, training, AutoML, registry, model digests at training and upload, prompt versions, golden sets, policies (YAML registration, decisions that name their policy), approvals, deployment refusals, prediction, feedback, monitoring, console contracts (including the artifact registry page and the Gates page's policy), role-based access, model upload; hallmarks, routes and invoke over HTTP (against a local stub upstream), and the release pages; usage per hallmark and per route over HTTP, the CLI and the console; budgets (429 with Retry-After), guardrails and a gateway-only policy change over HTTP; a stepped canary through the stub, settled at 10% → 50% → 100% and withdrawn on an injected error rate and on an injected cost, with its API, CLI and console card; prompt routes through the FAKE LiteLLM proxy over real sockets, streamed, with the stub's faults still reaching the hallmark |
| `tests/bypass` | 21 | the bypass matrix: one named test per closed row ([docs/hallmarks.md](docs/hallmarks.md#bypass-matrix)), and a check that the table and the tests agree |
| `tests/pipeline` | 18 | invalid data produces no model, drift → trigger → retrain, worse-model rejection, better-model promotion, rollback, shadow |
| `tests/e2e` | 4 | a user's own dataset through the whole lifecycle over HTTP, dataset immutability, promotion on a changed relationship, automation without loops |

The negative tests carry the most weight: an invalid dataset must produce no
model, a worse candidate must not replace production (by any route), clean
traffic must not report drift, and a categorical feature must be scored the
same at serving time as in training.

---

## CI/CD

- **`ci.yml`** (push / PR to `master`, `main`, `develop`) — formatting, lint,
  types, bandit, pip-audit, gitleaks, unit + integration + pipeline + end-to-end
  tests, console syntax checks, a CLI smoke run, three Docker builds with a
  check that the serving process is not root and a health probe, trivy,
  terraform fmt/validate, compose validation.
- **`cd.yml`** — manual dispatch only; it deployed to the decommissioned AWS
  environment (build → ECR → staging → approval → production) and is kept for
  reference.
- **`retraining.yml`** — manual dispatch only. Platform state lives in the
  running service, not in a CI runner, so a scheduled CI retrain would train on
  an empty database; the in-service automation pass is the scheduler.

---

## Deployment

Assay runs locally for now: `make serve` for the API and console on their own,
or `docker compose up -d` for the full stack with MLflow, Prometheus and
Grafana (see [Local setup](#local-setup)). It will be deployed to AWS later; no
other hosting is planned.

The image defaults to the production profile: API-key authentication on every
write, model upload off, and a human approval for every promotion. The Compose
stack runs it with the development profile instead, so nothing asks for a key
locally.

As FMOps, it ran on AWS ECS Fargate in `ap-south-1` from September to October
2026. That deployment has been decommissioned and its URL no longer resolves;
[`terraform/`](terraform/) and `.github/workflows/cd.yml` describe it and are
kept, unapplied, for reference. A deployment's URL and keys belong in its
platform settings, never in this repository.

What the image runs by default, stated plainly:

| Setting | Value | Meaning |
|---|---|---|
| `deployment.provider` | `local` | the model is loaded and scored inside the API process |
| `tracking.backend` | `local` | SQLite in the container |
| `llm.provider` | `mock` | offline stub, not a language model |
| `aws.enabled` | `false` | no boto3 calls on any request path |
| `security.auth_backend` | `api_key` | every write needs `X-API-Key`; reads are public |
| `approval.require_manual_approval` | `true` | every promotion needs a human |

`GET /health` reports the git commit the running image was built from, so a
deployment that lags this repository says so.

---

## Evidence (Phases 4-9)

Every number below is regenerated by `python -m scripts.evidence` into
[reports/EVIDENCE.md](reports/EVIDENCE.md) from seeded synthetic inputs:
the gate's type-I rate and power by simulation, judge calibration with
intervals (English and Japanese), drift on a stable and a locale-shifted
replay, and the judge-vs-hidden-label agreement. The phases behind them:
[evaluation](docs/evaluation.md), [judges](docs/judges.md),
[online evaluation and drift](docs/online.md), [performance](docs/performance.md),
[hardening](docs/hardening.md), and the gateway ([gateway.md](docs/gateway.md),
`python -m scripts.gateway_smoke` for a no-download end-to-end run).

`python -m scripts.release_demo` runs the whole prompt release loop on a real
local server in about half a minute, with nothing downloaded: evaluation, hallmark,
a graded canary that settles, and a worse one withdrawn on its grades. Add
`--serve` to keep its console up. Its upstream and judge are stubs, so it shows
Assay's behaviour and nothing about a model.

With real models and people's grades (ESCI, English and Japanese), a 3B local
judge reached a kappa of 0.23 and 0.27, so Assay does not let it gate, and a
longer prompt was refused for being no better than a short one
([judges](docs/judges.md#a-real-judge-on-real-labels)).
`python -m scripts.gateway_live` checks Assay against a real LiteLLM.

Not yet evidenced: a judge that may gate, MSLR-WEB10K fixtures, GPU
performance frontiers, and Postgres/MinIO/Kubernetes.

## Limitations

| Limitation | Why | What production would need |
|---|---|---|
| **State is ephemeral without a volume** | SQLite, datasets and artifacts are written to the container's filesystem and lost on redeploy | Postgres and object storage (roadmap Phase 8) |
| **One task, no autoscaling** | SQLite and in-process routing are not shared across replicas | shared database, then scale out |
| **Jobs run in the API process** | simplest correct design for one task | separate workers on a shared queue |
| **Shared-secret keys, not identity** | API keys with roles are the whole identity model: no SSO, no per-user accounts, no rate limits | an identity provider (OIDC), per-user audit, quotas |
| **Binary classification on CSV only** | the gate, drift on predictions and live quality are defined over two classes | new estimators, metrics and preprocessing |
| **Pretrained upload executes code** | loading a pickle or joblib file runs arbitrary code, so uploads are off by default and need the upload token | a safe model format (ONNX with validation) |
| **/docs and /metrics are public** | inspectable portfolio deployment; secrets redacted | private listener or auth |

What the platform is careful about: concept drift is never inferred from
unlabelled data; the LLM safety screen is heuristic pattern matching, not a
moderation model; cost figures are estimates from token counts; AutoML
recommendations are deterministic rules, not a model choosing models.

---

## Documentation

| | |
|---|---|
| [`ROADMAP.md`](docs/ROADMAP.md) | the phases from here: evidence-bound release control for prompts and endpoints |
| [`workflow.md`](docs/workflow.md) | the guided New ML Project path, step by step |
| [`jobs.md`](docs/jobs.md) | jobs, the worker, recovery, cancellation, automation |
| [`datasets.md`](docs/datasets.md) | upload, content-addressed versions, validation |
| [`hub.md`](docs/hub.md) | searching and importing from Hugging Face, Kaggle and OpenML |
| [`zoo.md`](docs/zoo.md) | the Assay Zoo: what is in it, refusals, rebuilding |
| [`training.md`](docs/training.md) | training runs, execution model |
| [`automl.md`](docs/automl.md) | profiling, target inference, candidate ranking |
| [`mlops.md`](docs/mlops.md) | registry, gates, retraining |
| [`monitoring.md`](docs/monitoring.md) | metrics, drift taxonomy, SLOs |
| [`deployment.md`](docs/deployment.md) | strategies, container runtime, image tags, security posture (its AWS sections describe the decommissioned deployment) |
| [`architecture.md`](docs/architecture.md) | interfaces, request path, failure handling |
| [`llmops.md`](docs/llmops.md) | prompts, providers, evaluation, safety limits, cost |
| [`troubleshooting.md`](docs/troubleshooting.md) | error codes and what to do |

## Project layout

```
assay/
  api/         FastAPI app, routes, serving, security, console (static/)
  core/        config, logging, database, signature, exceptions, audit
  data/        validation, preprocessing, versioning, data contracts
  training/    train, evaluate, tuning, approval, holdout comparison, decisions
  automl/      profiler, candidate selection, runner
  registry/    registry backends, model context, lineage
  deployment/  providers, strategies, rollback, manager
  jobs/        job store, worker, handlers, automation
  monitoring/  metrics, inference log, drift, alerts
  retraining/  triggers and the retraining pipeline
  llmops/      providers, prompts, evaluation, safety, cost
pipelines/     CLI/CI entrypoints with meaningful exit codes
tests/         unit / integration / pipeline / e2e
docs/          architecture, operations and the roadmap
terraform/     the decommissioned AWS deployment, kept for reference
docker/        api, training, inference images
```

## License

MIT — see [LICENSE](LICENSE).
