"""Labelled samples from ESCI, Amazon's Shopping Queries Dataset (Apache-2.0,
https://github.com/amazon-science/esci-data), for calibrating a judge and for
evaluating prompts on real data, in English and Japanese.

The two parquet files are downloaded separately and never committed; nor is
what this writes. People's grades map onto the judge's scale: Exact 3,
Substitute 2, Complement 1, Irrelevant 0.

    python -m scripts.esci_labels D:/dev/data/esci --out D:/dev/data/esci/samples

A sample holds the four grades in equal numbers. ESCI itself is mostly Exact,
and a judge that always answered 3 would look good on a plain draw; so
agreement measured here is not agreement at ESCI's own mix of grades.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

GRADES = {"E": 3, "S": 2, "C": 1, "I": 0}
LOCALES = {"us": "en", "jp": "ja"}


def sample(root: Path, locale: str, per_grade: int, seed: int) -> list[dict[str, Any]]:
    """Items of ESCI's test split, one per query, the products joined on."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    examples = pq.read_table(
        root / "shopping_queries_dataset_examples.parquet",
        columns=["example_id", "query", "query_id", "product_id", "esci_label"],
        filters=[("product_locale", "=", locale), ("split", "=", "test")],
    ).to_pandas()
    drawn = examples.sample(frac=1, random_state=seed).drop_duplicates("query_id")
    drawn = drawn.groupby("esci_label").head(per_grade)
    wanted = set(drawn["product_id"])

    products: dict[str, dict[str, Any]] = {}
    source = pq.ParquetFile(root / "shopping_queries_dataset_products.parquet")
    columns = ["product_id", "product_title", "product_brand", "product_locale"]
    # In batches: the whole file does not fit a small machine's memory.
    for batch in source.iter_batches(batch_size=65_536, columns=columns):
        keep = batch.filter(
            pc.and_(
                pc.equal(batch["product_locale"], locale),
                pc.is_in(batch["product_id"], value_set=_array(wanted)),
            )
        )
        products |= {row["product_id"]: row for row in keep.to_pylist()}

    items = []
    for row in drawn.sort_values("example_id").to_dict("records"):
        product = products.get(row["product_id"])
        if product is None or not product["product_title"]:
            continue
        brand = product["product_brand"]
        items.append(
            {
                "id": f"{LOCALES[locale]}-{row['example_id']}",
                "query": row["query"],
                "product": product["product_title"][:400] + (f" ({brand})" if brand else ""),
                "grade": GRADES[row["esci_label"]],
            }
        )
    return items


def _array(values: set[str]) -> Any:
    import pyarrow as pa

    return pa.array(sorted(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("root", type=Path, help="where the two parquet files are")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-grade", type=int, default=40, help="judge labels per grade")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for locale, language in LOCALES.items():
        # Twice as many, split in two: what calibrates the judge is never what
        # prompts are evaluated on.
        items = sample(args.root, locale, 2 * args.per_grade, args.seed)
        by_grade = {g: [i for i in items if i["grade"] == g] for g in GRADES.values()}
        labels = [i for rows in by_grade.values() for i in rows[::2]]
        evals = [i for rows in by_grade.values() for i in rows[1::2]]
        _write(
            args.out / f"judge-{language}.jsonl",
            [
                {
                    "id": i["id"],
                    "input": i["query"],
                    "output": i["product"],
                    "human": i["grade"],
                }
                for i in labels
            ],
        )
        _write(
            args.out / f"eval-{language}.jsonl",
            [
                {
                    "id": i["id"],
                    "language": language,
                    "input": {"query": i["query"], "product": i["product"]},
                    "expected": {"grade": i["grade"]},
                }
                for i in evals
            ],
        )
        print(f"{language}: {len(labels)} judge labels, {len(evals)} eval items")
    return 0


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    raise SystemExit(main())
