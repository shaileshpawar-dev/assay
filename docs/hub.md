# Hub

The hub finds models and datasets on **Hugging Face**, **Kaggle** and
**OpenML**, and imports them so Assay can train on them, evaluate them and,
behind a hallmark, serve them. It is Phase 10 of the [roadmap](ROADMAP.md#hub-phases).

Assay indexes these sources; it never re-hosts them. Each import downloads
with the server's own credentials, at one exact revision, and keeps only what
the rules below allow.

## What an import guarantees

| Rule | How |
|---|---|
| **Provenance** (H1) | The record holds the source, the exact revision (a Hugging Face commit, a Kaggle version number, an OpenML checksum), the licence, and every kept file's size and SHA-256. A digest covers that list, so the same bytes always give the same digest |
| **No executable weights** (H2) | Only formats that are data are stored: `safetensors`, ONNX, GGUF, JSON, text, CSV, Parquet, images, audio. Pickle-based and code-carrying files (`.bin`, `.pt`, `.pkl`, `.joblib`, `.ckpt`, `.h5`, `.keras`, `.npy`, `.pb`, scripts) are refused and listed. A model that offers its weights only in those formats is refused outright (`no_safe_weights`) |
| **Licence policy** (H3) | Each licence is classed `permissive`, `share_alike`, `restricted_use`, `non_commercial`, `no_derivatives` or `unknown`. `hub.allowed_licence_classes` (default: the first three) says what an engineer may import; anything else is refused (`licence_not_allowed`) until an approver records an exception with a reason |
| **Caps** | `hub.max_import_mb` (default 4096) is checked against declared sizes before downloading and against bytes actually received while downloading. `hub.max_files` caps file count. A failed import leaves nothing on disk |
| **Safe archives** | Kaggle zips are checked before a byte is written: member count, declared size, expansion ratio (a zip bomb is refused), links and any path that would leave the import folder |

## Using it

Console: **Build → Model & Data Hub**. Search, choose **Check & import** to see
what would be kept and refused, optionally narrow it with globs (`*.onnx,
*.json`), and follow the import job. An imported table appears under
**Datasets**, ready for training or AutoML.

API:

```text
GET  /api/v1/hub/sources                         which sources are ready
GET  /api/v1/hub/search?q=churn&kind=dataset     one query, every source
GET  /api/v1/hub/items/{source}/{kind}/{ref}     what an import would keep
POST /api/v1/hub/imports                         {source, kind, ref, include?}  (engineer)
GET  /api/v1/hub/imports[/{id}]                  records, files, digests
POST /api/v1/hub/licence-exceptions              {source, kind, ref, reason}    (approver)
```

Repository ids: Hugging Face `owner/name`, Kaggle `owner/dataset-slug`, OpenML
the numeric dataset id.

A GGUF repository holds one model at many sizes; without include patterns the
import keeps one, Q4_K_M where offered. Importing the same revision with the
same patterns again returns the existing record.

## Credentials

| Source | Needs | Set |
|---|---|---|
| Hugging Face | Nothing for public items. Gated models (Llama, Gemma): accept the terms on Hugging Face, then a token from that account | `HF_TOKEN` |
| Kaggle | The user's own API credentials, for search too | `KAGGLE_USERNAME` and `KAGGLE_KEY`, or `~/.kaggle/kaggle.json` |
| OpenML | Nothing | — |

Credentials are read from the environment only, sent only to their own site
(httpx drops them on a redirect to a storage host), and never logged, stored
or returned by the API.

## Limits

- Kaggle competitions need their rules accepted on Kaggle first.
- OpenML's search reads its full dataset list once a day (slow the first
  time; the server fetches it in the background at startup).
- Imported models are stored with their evidence but are not yet servable:
  serving ONNX and GGUF models behind a hallmark is Phase 13.
