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

Not yet done: calibration reports for real judges (a local model via Ollama and
an API baseline) in English and Japanese need those models and labelled
ESCI items; the console's failure gallery.
