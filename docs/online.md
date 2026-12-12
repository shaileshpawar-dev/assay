# Online evaluation and LLM drift (Phase 6)

`assay/llmops/online_eval.py`:

- **Sampling**: a stable hash of the request id picks the share scored online.
- **Canary on online deltas**: an unpaired bootstrap of canary minus current;
  nothing is decided under `min_sample` scored calls a side; past it, an upper
  bound below `-tolerance` rolls the canary back.
- **Drift**: PSI on judge score and output length, a two-proportion z test on
  the refusal rate, and the cosine shift of mean hashed-trigram input
  embeddings against the reference's own split-half shifts.
- **Replay** of labelled queries (English and Japanese) with labels hidden and
  the locale mix shifted on demand, and the **hidden-label experiment**: many
  simulated releases decided by a noisy judge and by the hidden labels, with
  the agreement rate and its Wilson 95% interval.

Tested: a planted regression is rolled back at the 50% step, a locale shift
raises input drift, a stable replay raises nothing. The replay queries are
synthetic; ESCI-based replay is not done yet.

## In the canary controller

Set `gateway.slo.online_min_scored` (and optionally `online_tolerance`) in the
policy. At each step the controller reads the `online_score` the sampled online
evaluator wrote into each live trace's metadata, for the canary and the baseline
over the step's window. Once both sides have that many scored calls, a canary
whose 95% upper bound on the delta is below `-online_tolerance` is withdrawn at
once, with the breach `online_quality` in the route history and the audit log.
Fewer scored calls never withdraw it. Unset, nothing is checked.
