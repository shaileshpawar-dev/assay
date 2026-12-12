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
are synthetic; ESCI and MSLR-WEB10K need downloads and are not yet wired in.

    assay eval paired candidate.jsonl incumbent.jsonl --scorer token_f1 \
        [--rule non_inferiority --margin 0.02] [--min-effect 0.01] [--items]

Exit code: 0 promote, 1 refuse, 3 underpowered.
