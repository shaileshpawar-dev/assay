# Assay Zoo

Ready-to-use models trained on openly licensed datasets, across eight domains:
health, finance, customers, security, software, energy, science and games. The
zoo is Phase 11 of the [roadmap](ROADMAP.md#hub-phases).

A zoo model holds no privilege an ordinary model lacks. Each one is built
through the public API, exactly as a user would build it, and serves only
under a valid production hallmark:

```text
hub import (OpenML) -> optional derived clean-up -> AutoML -> gate -> Staging hallmark
  -> approval (Production hallmark, gate re-run) -> blue/green deployment
```

## What is in it

[`zoo/zoo.yaml`](../zoo/zoo.yaml) lists every model: its name, domain, a
one-line description, the dataset it is trained on and the target column. The
latest build is recorded in [`reports/zoo.json`](../reports/zoo.json): for
each model, the dataset version it trained on, its metrics and hallmark, or
the step and reason it stopped at.

In the console: **Build → Assay Zoo** lists every model by domain, with its
state, ROC AUC and F1. **Try it** opens the prediction form; **Evidence**
opens the model's versions, gate checks and hallmarks.

## Refusals are part of the zoo

Not every entry serves. Where the gate refuses a candidate (for example, F1
below the policy's 0.6 on a hard, imbalanced dataset), the entry stays in the
zoo as *trained, not approved*, and the console links to why. The bar is not
lowered to make the zoo look complete.

Where the validation gate refuses a dataset as imported, an entry can name a
recorded clean-up with `clean`:

| `clean` | What happens |
|---|---|
| `duplicates` | Trains on a derived version without exact duplicate rows. A duplicate that lands in both the training and test splits inflates every held-out metric, which is why validation refuses more than 2% |
| `missing` | Trains on a derived version without rows that have a missing value |

The derived version is a new, content-addressed dataset version whose lineage
names the imported one and whose description records exactly how many rows
were dropped (`POST /api/v1/datasets/{version}/derive`). The import itself is
never changed.

## Rebuilding

```text
python -m scripts.build_zoo --base http://127.0.0.1:8000 --report reports/zoo.json
python -m scripts.build_zoo --only zoo-diabetes zoo-spam
```

With authentication on, set `ASSAY_ZOO_ENGINEER_KEY` and
`ASSAY_ZOO_APPROVER_KEY` to two different people's keys: the author of a
version may not approve it (invariant I5). Without an approver's key the
build stops at approval and says so.

Datasets are reused when the same revision was imported before; every build
trains new model versions.

## Adding a model

Add an entry to `zoo/zoo.yaml` with an OpenML dataset id and its target
column, then build it with `--only`. The dataset must be binary
classification, openly licensed (OpenML datasets are mostly "Public") and
have at least 500 rows after any clean-up.

## Not yet

ONNX text and image models and small GGUF LLMs join the zoo once Assay can
serve them behind a hallmark (Phase 13). Until then they can be imported from
the [hub](hub.md) with their provenance, but not served.
