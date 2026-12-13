# Online evaluation and LLM drift (Phase 6)

`assay/llmops/online_eval.py`:

- **Sampling**: a stable hash of the request id picks the share scored online.
- **Canary on online deltas**: an unpaired bootstrap of canary minus current;
  nothing is decided under `min_sample` scored calls a side; past it, an upper
  bound below `-tolerance` rolls the canary back.
- **Drift**: PSI on judge score and output length, a two-proportion z test on
  the refusal rate and on the share of Japanese inputs, and the cosine shift of mean hashed-trigram input
  embeddings against the largest of 500 random re-deals of the two windows.
- **Replay** of labelled queries (English and Japanese) with labels hidden and
  the locale mix shifted on demand, and the **hidden-label experiment**: many
  simulated releases decided by a noisy judge and by the hidden labels, with
  the agreement rate and its Wilson 95% interval.

Tested: a planted regression is rolled back at the 50% step, a locale shift
raises drift, a stable replay raises nothing. Those queries are synthetic.

**On real searches** (`scripts/esci_replay.py`): two windows of 600 calls drawn
from ESCI's queries, 30% Japanese in the first, 200 pairs a row. Only the
inputs are real; scores, lengths and refusals are held constant.

| Japanese in the second window | Pairs that raised an alert (95% interval) |
|---|---|
| 30%, nothing changed | 0% (0 to 2%) |
| 35% | 5% (3 to 9%) |
| 40% | 58% (51 to 64%) |
| 50% | 100% (98 to 100%) |
| 70% and 90% | 100% (98 to 100%) |

The first run of this replay failed: the detector missed a move from 30% to 70%
Japanese every time. Its threshold came from halves of the reference, half the
size of the windows compared and so noisier, and the synthetic replay hid it
with only 16 different queries. The threshold is now a permutation test, and
the share of Japanese is tested on its own. Numbers:
[reports/esci_replay.json](../reports/esci_replay.json).

## Live calls

```yaml
gateway:
  online:
    judge: support-quality  # a registered judge; unset: nothing is graded
    sample_rate: 0.1
    min_kappa: 0.6          # the lower bound its calibration must clear
  slo:
    online_min_scored: 100  # unset: canaries are not held to quality
    online_tolerance: 0.0
```

The job runner grades the sampled calls of every prompt route from their
traces, on a thread of its own (`assay/llmops/online_judge.py`), and writes the
grade, scaled to 0-1, and the judge's identity to the trace. `assay online
score` does the same once. A call is graded only where the judge may gate in
its locale: `ja` when the prompt has Japanese script in it, else `en`. An
answer off the scale is recorded and not asked again; an endpoint that is down
leaves the calls for the next round.

**Canaries.** With `online_min_scored` set, each step also needs that many
graded calls of the canary in the step, and of the baseline since a day before
the run (at 100% the baseline serves nothing). Quality is judged once, when the
step's time is up, because testing at every tick would withdraw good canaries
by chance. Shown worse, the canary is withdrawn with the breach
`online_quality`. Too few grades by twice the step's time ends the run as
inconclusive: an ungraded canary never advances. Only grades of one judge are
compared.

**Drift.** Hourly, each route's last day is compared with the six before it,
once each side has 200 calls; a difference raises an alert. `assay online drift
ROUTE` prints the report. Refusals are found by phrase, in English and Japanese.

The console shows the judge, the grades and the drift on the route's page;
`GET /api/v1/routes/{route}/online` returns them.

Limits: a trace keeps 4,000 characters of the prompt and of the answer, and the
judge sees no more. The judge's own calls are not in the cost totals.
