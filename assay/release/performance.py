"""Performance and cost evidence (Phase 7).

An endpoint config is released on quality, latency and cost together:

- **Load harness.** Concurrent calls to an OpenAI-compatible endpoint (vLLM,
  llama.cpp, the stub), recording each call's latency.
- **Repeat runs (I7).** One run proves nothing about a machine's noise: a
  config is measured over several runs, and its p95 latency and cost per call
  are compared as intervals across runs.
- **The gate.** A candidate whose p95 latency or cost is worse than the
  baseline's beyond tolerance -- lower bound above the baseline's upper bound
  times (1 + tolerance) -- is refused. A faster config (a quantization) must
  also be non-inferior in quality; both numbers go in the decision.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import numpy as np

from assay.golden.paired import paired_bootstrap


def load_run(
    base_url: str,
    model: str,
    prompts: Sequence[str],
    *,
    concurrency: int = 4,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
    api_key: str | None = None,
) -> list[float]:
    """One run: each prompt sent once, ``concurrency`` at a time; latencies in ms."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(
        base_url=base_url, timeout=timeout, transport=transport, headers=headers
    ) as client:

        def call(prompt: str) -> float:
            started = time.perf_counter()
            client.post(
                "/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": prompt}]},
            ).raise_for_status()
            return (time.perf_counter() - started) * 1000

        with ThreadPoolExecutor(concurrency) as pool:
            return list(pool.map(call, prompts))


def _interval(values: Sequence[float], seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (2000, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


@dataclass(frozen=True)
class PerfDecision:
    outcome: str  # "promote" or "refuse"
    reasons: list[str]
    p95_ms: tuple[float, float, float]  # candidate mean, lower, upper across runs
    baseline_p95_ms: tuple[float, float, float]
    cost: tuple[float, float, float] | None
    quality: dict[str, Any] | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def gate(
    candidate_runs: Sequence[Sequence[float]],
    baseline_runs: Sequence[Sequence[float]],
    *,
    tolerance: float = 0.05,
    candidate_cost: Sequence[float] | None = None,
    baseline_cost: Sequence[float] | None = None,
    quality: tuple[Sequence[float], Sequence[float]] | None = None,
    quality_margin: float = 0.02,
) -> PerfDecision:
    """Runs are lists of per-call latencies; costs are per-run cost per call;
    ``quality`` is (candidate, baseline) per-item scores on the same items."""
    if min(len(candidate_runs), len(baseline_runs)) < 3:
        raise ValueError("the I7 gate needs at least three repeat runs a side")
    p95 = [float(np.percentile(r, 95)) for r in candidate_runs]
    base = [float(np.percentile(r, 95)) for r in baseline_runs]
    cand_i, base_i = _interval(p95), _interval(base)
    reasons = []
    if cand_i[1] > base_i[2] * (1 + tolerance):
        reasons.append(f"p95 latency regressed: {cand_i[0]:.1f} ms vs {base_i[0]:.1f} ms")
    cost_i = None
    if candidate_cost and baseline_cost:
        cost_i, bc = _interval(candidate_cost), _interval(baseline_cost)
        if cost_i[1] > bc[2] * (1 + tolerance):
            reasons.append(f"cost per call regressed: {cost_i[0]:.6f} vs {bc[0]:.6f}")
    quality_view = None
    if quality is not None:
        result = paired_bootstrap(
            quality[0], quality[1], rule="non_inferiority", margin=quality_margin
        )
        quality_view = result.as_dict()
        if result.outcome != "promote":
            reasons.append(f"quality is not non-inferior: {result.reason}")
    return PerfDecision(
        "refuse" if reasons else "promote", reasons, cand_i, base_i, cost_i, quality_view
    )
