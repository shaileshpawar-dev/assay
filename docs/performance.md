# Performance and cost evidence (Phase 7)

`assay/release/performance.py`: a CPU load harness for any OpenAI-compatible
endpoint, and the I7 gate on at least three repeat runs a side: a candidate
whose p95 latency or cost per call is worse than the baseline beyond tolerance
is refused, and a faster config must also be non-inferior in quality (both
numbers recorded in the decision).

    assay eval performance CANDIDATE BASELINE --prompts prompts.jsonl --runs 3

loads two endpoints of `invoke.endpoints` in alternating runs and prints the
gate's decision (exit 0 promote, 1 refuse). It measures latency only: cost and
quality are passed to `gate()` from Python.

Not done (needs a GPU): vLLM configs as artifacts, the quantization frontier,
concurrency and prefix-caching sweeps, and frontier tables naming hardware.
