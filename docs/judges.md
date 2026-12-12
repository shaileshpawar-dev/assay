# Calibrated judges (Phase 5)

A judge (`assay/golden/judges.py`) is a name, a model and a prompt; its
identity includes the prompt's digest. Pointwise it grades on the ESCI scale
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

Not yet done: calibration reports for real judges (a local model via Ollama and
an API baseline) in English and Japanese need those models and labelled
ESCI items; the console's failure gallery.
