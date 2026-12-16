# Assay Zoo

Ready-to-use models across nine domains: health, finance, customers, security,
software, energy, science, games and language. Tabular models are trained here
on openly licensed datasets; language models are pretrained ONNX classifiers
from Hugging Face, evaluated here on labelled data they were not trained on.
The zoo is Phases 11 and 13 of the [roadmap](ROADMAP.md#hub-phases).

A zoo model holds no privilege an ordinary model lacks. Each one is built
through the public API, exactly as a user would build it, and serves only
under a valid production hallmark:

```text
tabular:  hub import (OpenML) -> optional derived clean-up -> AutoML -> gate -> Staging hallmark
text:     hub import (model + labelled data) -> evaluation here -> gate -> Staging hallmark
both:     -> approval (Production hallmark, gate re-run) -> blue/green deployment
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

## Pretrained text models

A pretrained model arrives with its author's claims, not evidence.
`POST /api/v1/hub/imports/{id}/evaluate` turns an imported ONNX text model into
a registered version whose metrics were measured here:

- **One file.** The graph, `tokenizer.json`, the model's config and a manifest
  are packed into `model.onnx.zip`. Its SHA-256 is what the artifact record
  holds and the hallmark binds, so a changed tokenizer is as visible as
  changed weights. The manifest holds each member's hash and is checked on
  every load.
- **No code.** ONNX is a graph of operators and `tokenizer.json` is data; the
  package is unpacked by the hub's safe extractor. Models that ship only
  PyTorch or Keras files cannot be evaluated or served.
- **A threshold chosen apart.** The threshold is 0.5 unless `calibration`
  names a number of rows to choose it on (for F1). Those rows never include
  an evaluation row or a copy of one's text. They come from a separate
  dataset version when one is named (a train split, say), else from the
  evaluation dataset's other rows. Choosing it on the evaluation sample
  would grade the model on answers it was fitted to.
- **A stated sample.** A stratified sample (1,000 rows by default, fixed
  seed) of a named dataset version; rows without text or label are left out
  and counted in the version's description.
- **Caveats on show.** A model card rarely lists all its training data, so
  overlap with the evaluation data can seldom be ruled out. Each zoo entry
  says what is known, and the console shows it beside the scores.

The gate then decides as for any model. Its data-validation check, for an
evaluated model, records that the labelled sample was built with both
classes present. The policy's duplicate and missing-value rules are for
training data and are not applied. The latency check uses single texts.

A later version of the same name is compared with production on the
current version's recorded evaluation sample, rebuilt exactly from its seed,
not on a training split it never had.

Text features are monitored as categories for now, so a drift report on them
says little. Phase 14 adds text-aware monitoring.

## Downloading a model

Every version with a verified artifact record can be downloaded as one zip:
`GET /api/v1/models/{name}/versions/{version}/package`, or **Download package**
on the model's page. It holds:

| File | What it is |
|---|---|
| `model/` | the model file, byte for byte what serving loads |
| `MODEL_CARD.md` | origin, data, measured metrics, threshold, input, how to use it |
| `evidence/artifact_record.json` | the artifact record, in the canonical form its digest covers |
| `evidence/hallmark_body.json` | the signed body of the version's hallmark (production first) |
| `evidence/package.json` | the digest, signature, key id and public key |
| `verify.py` | checks the chain offline |

`python verify.py` checks that the file hashes to its artifact record, that
the record produces its digest, that the hallmark names that digest and
version, and that the Ed25519 signature is valid. It then prints the public
key; compare it with your Assay's `/api/v1/hallmarks/keys`, as a key inside
the package proves nothing on its own. A version with no hallmark downloads,
but `verify.py` reports it as not verified.

A scikit-learn model is a joblib file, and loading joblib runs code. Load it
only after `verify.py` passes, and only from an Assay you trust. An ONNX
package loads no code.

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
column, then build it with `--only`. A text entry sets `kind: onnx_text`, the
`model` to import, the dataset's `text_column`, the `model_label` that means
the positive class, and a `caveat`. The dataset must be binary
classification, openly licensed (OpenML datasets are mostly "Public") and
have at least 500 rows after any clean-up.

## Not yet

Image models and small GGUF LLMs (served through Ollama) are the rest of
Phase 13. Until then they can be imported from the [hub](hub.md) with their
provenance, but not served.
