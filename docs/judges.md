# Calibrated judges (Phase 5)

A judge (`assay/golden/judges.py`) is a name, a model and a prompt; its
identity includes the digest of the prompt and scale. Pointwise it grades on the ESCI scale
(0-3); pairwise it is asked in both orders and a flip is recorded, never
scored. Every answer is JSON with a rationale.

Calibration against human labels, per locale: quadratic-weighted kappa with a
bootstrap 95% interval, per-class precision and recall, the confusion matrix,
the human ceiling from relabelled items, and bias probes (position
inconsistency, length bias, self-preference).

**I3.** `JudgeCalibrations.may_gate(judge, locale, min_kappa=...)` returns the
calibration a judge gates under, or raises `judge_not_calibrated` when there is
none, it expired (90 days), it is suspended, the model or prompt changed (B05),
or the kappa's lower bound is under the policy's minimum. Re-scoring the
anchors and finding drift suspends the judge.

## Using one

A judge is an artifact: a prompt template naming `{input}` and `{output}`, a
scale, and the configured endpoint that answers
(`examples/judges/support-quality.yaml`). The model is whatever the endpoint
serves, so pointing it at another model makes it another judge.

    assay artifacts register judge support-quality examples/judges/support-quality.yaml
    assay judges calibrate support-quality labels-en.jsonl --locale en
    assay judges status support-quality
    assay judges check-anchors support-quality anchors.jsonl --locale en

Labels are JSON Lines of `{input, output, human}`, with `human2` where a second
person graded the item; anchors are `{input, output, score}`. A calibration is
recorded only from 30 or more readable answers with at most 5% unreadable. To
grade live calls with it, see [online evaluation](online.md).

## A real judge on real labels

`qwen2.5:3b` through Ollama, on a CPU, graded 319 search results from
[ESCI](https://github.com/amazon-science/esci-data) that people had graded
(Apache-2.0; the test split, the four grades in equal numbers). The full
numbers are in [reports/esci.json](../reports/esci.json).

| Locale | Items | Kappa | 95% interval | May gate (lower bound at least 0.6) |
|---|---|---|---|---|
| English | 159 (1 unreadable) | 0.23 | 0.08 to 0.36 | no |
| Japanese | 160 | 0.27 | 0.11 to 0.40 | no |

**It does not agree with people well enough to gate, in either language**, and
Assay refuses it. It is also a warning about small samples: while its prompt
was being written, two wordings were compared on at most 48 other English
items, and the one this prompt is based on reached 0.60 there. (It was then
shortened a little, and not tried again before this run.)

The same run compared two versions of a grading prompt for `llama3.2:3b` on 320
other items. The version that defines the four grades was right on 30.9% and
the one-line version on 33.1%, where guessing gives 25%: a difference of -2.2
points (-9.1 to +4.4). That shows neither version to be better, and the
hallmark was refused.

To run it again, with the two ESCI files downloaded and Ollama serving both
models (about an hour on a laptop):

    python -m scripts.esci_labels D:/dev/data/esci --out D:/dev/data/esci/samples
    python -m scripts.esci_evidence D:/dev/data/esci/samples --out reports/esci.json

Not yet done: a judge that passes (a larger local model, or an API model as a
baseline); items graded by two people, for the human ceiling; the console's
failure gallery.
