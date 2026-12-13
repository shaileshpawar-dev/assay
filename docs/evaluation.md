# Paired evaluation (Phase 4)

Candidate and incumbent are scored on the same golden items with a
deterministic scorer (`exact_match`, `token_f1`, `json_valid`, `ndcg@10`); the
evidence is the per-item difference (`assay/golden/paired.py`).

- **Interval.** A seeded paired bootstrap gives a one-sided lower bound at 2.5%
  (the lower end of a two-sided 95% interval).
- **MDE.** Every run reports its minimum detectable effect at 80% power.
- **Rules.** `superiority` promotes when the lower bound clears `min_effect`;
  `non_inferiority` when it clears `-margin`. A run whose MDE exceeds the
  effect asked about is `underpowered` and never called.
- **Leakage and rotation** (`assay/golden/holdout.py`): items whose normalised
  text appears in training data or few-shot examples are flagged; the holdout
  slice is deterministic per epoch and changes each epoch.

Checked by simulation (`tests/unit/test_paired_evaluation.py`): zero-effect
candidates are promoted at most 5% of the time, effects 1.2x the MDE at least
80%, and planted ranking variants promote and refuse as designed. The fixtures
are synthetic; ESCI is used by `scripts/esci_evidence.py` only ([judges](judges.md)), MSLR-WEB10K not yet.

    assay eval paired candidate.jsonl incumbent.jsonl --scorer token_f1 \
        [--rule non_inferiority --margin 0.02] [--min-effect 0.01] [--items]

Exit code: 0 promote, 1 refuse, 3 underpowered.

## In a prompt's hallmark

```yaml
prompts:
  evaluation:              # unset: structural checks only
    scorer: fields_match   # or exact_match, token_f1, json_valid
    rule: non_inferiority  # or superiority, with min_effect
    margin: 0.02
    min_items: 30
```

With this in the policy, a production hallmark for a prompt needs the
`golden_quality` check. First the version is evaluated:

    assay eval prompt support-summary 4 --golden-set support-triage

or `POST /api/v1/artifacts/prompt/{name}/versions/{version}/evaluate`, as a
job. Each eval item is answered by the candidate and by the version the route
serves, through the route's endpoint, and both answers are stored under the
digest of the record. The decision then scores them under the policy's rule and
calls no model.

- No evaluation of this version, against what the route serves now, on this
  golden set and model: `evidence_missing`. An edited record counts as none.
- Fewer than `min_items`, an underpowered result, or eval items quoted in the
  prompt: refused.
- Nothing serves the route yet, or the route serves this version: passes, with
  nothing to beat.
- A policy change re-decides a hallmark on the answers it was issued on. A
  hallmark that recorded none goes stale under a policy that asks for them, so
  evaluate before tightening.

The calls go to the endpoint directly, not through a LiteLLM gateway, and are
not counted in the route's usage or budget.
