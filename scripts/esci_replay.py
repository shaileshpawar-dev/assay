"""Input drift on real shopping searches (Phase 6): how often the detector
alerts when nothing changed, and how large a change of language it notices.

Queries are drawn from ESCI (see ``scripts/esci_labels.py``), without their
labels. Both windows of a pair come from the same queries, 30% Japanese in the
reference; only the share of Japanese in the second window differs.

    python -m scripts.esci_replay D:/dev/data/esci --out reports/esci_replay.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from assay.llmops.online_eval import drift

REFERENCE = 0.3
SHARES = (0.3, 0.35, 0.4, 0.5, 0.7, 0.9)


def _stream(inputs: list[str]) -> dict[str, Any]:
    """The inputs, with everything else about the calls the same."""
    n = len(inputs)
    return {
        "inputs": inputs,
        "scores": [2.0] * n,
        "lengths": [100] * n,
        "refusals": [False] * n,
    }


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% interval of a rate."""
    p = hits / n
    centre = p + z * z / (2 * n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("root", type=Path, help="where ESCI's examples file is")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--calls", type=int, default=600, help="calls in each window")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    table = pq.read_table(
        args.root / "shopping_queries_dataset_examples.parquet",
        columns=["query", "product_locale"],
        filters=[("split", "=", "test"), ("product_locale", "in", ["us", "jp"])],
    ).to_pandas()
    pools = {
        locale: np.array(sorted(set(rows["query"])))
        for locale, rows in table.groupby("product_locale")
    }
    rng = np.random.default_rng(0)

    def window(share: float) -> list[str]:
        japanese = int((rng.random(args.calls) < share).sum())
        return [
            *rng.choice(pools["jp"], japanese, replace=False).tolist(),
            *rng.choice(pools["us"], args.calls - japanese, replace=False).tolist(),
        ]

    report: dict[str, Any] = {
        "data": "ESCI test split queries",
        "queries": {"en": len(pools["us"]), "ja": len(pools["jp"])},
        "calls_per_window": args.calls,
        "trials": args.trials,
        "reference_japanese_share": REFERENCE,
        "alerts": {},
    }
    for share in SHARES:
        fired = dict.fromkeys(("input", "language", "either"), 0)
        for _ in range(args.trials):
            alerts = drift(_stream(window(REFERENCE)), _stream(window(share))).alerts
            for name in ("input", "language"):
                fired[name] += name in alerts
            fired["either"] += bool(alerts)
        report["alerts"][str(share)] = {
            name: dict(
                zip(
                    ("rate", "lower", "upper"),
                    (n / args.trials, *wilson(n, args.trials)),
                    strict=True,
                )
            )
            for name, n in fired.items()
        }
        print(f"{share:.0%} Japanese: {fired} of {args.trials}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
